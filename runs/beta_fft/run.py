#!/usr/bin/env python3
"""beta-FFT (CVPR 2025) runner for BUSI/DDTI/TN3K.

Two-stage: pre_train (10k iters, copy-paste mixed GT) then self_train (30k
iters, dual U-Net + EMA teacher, FFT low-frequency swap + cross-pseudo
supervision). 256x256, batch 24 (12 labeled + 12 unlabeled), SGD(lr=.01).

Only the data/evaluation plumbing is adapted (identical to the urpc/admt
runners); the official algorithm is kept verbatim. ACDC's 4-class assumptions
are patched to 2 classes (binary foreground/background).
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

PROJECT = Path(__file__).resolve().parents[2]
CODE = PROJECT / "对比" / "beta-FFT-main" / "train_ACDC"
DATA = PROJECT / "数据集" / "当前"
SPLITS = PROJECT / "semi_supervised_splits"
RESULT = PROJECT / "对比" / "beta-FFT-main" / "result"
sys.path[:0] = [str(PROJECT), str(CODE)]

import numpy as np
import torch

from semi.repro import code_fingerprint, reproducibility_config, set_seed, sha256_file

# --------------------------------------------------------------------------- #
#  tensorboard stub (beta-FFT uses tensorboardX, not torch.utils.tensorboard)
# --------------------------------------------------------------------------- #
import types as _types

if "tensorboardX" not in sys.modules:
    def _mkdir_log(self, log_dir=None, *a, **k):
        import os as _os
        if log_dir:
            _os.makedirs(log_dir, exist_ok=True)

    _tbx = _types.ModuleType("tensorboardX")
    _tbx.SummaryWriter = type("SummaryWriter", (), {
        "__init__": _mkdir_log,
        "add_scalar": lambda self, *a, **k: None,
        "add_image": lambda self, *a, **k: None,
        "add_scalars": lambda self, *a, **k: None,
        "add_histogram": lambda self, *a, **k: None,
        "add_graph": lambda self, *a, **k: None,
        "close": lambda self: None,
        "flush": lambda self: None,
    })
    sys.modules["tensorboardX"] = _tbx

# deterministic CrossEntropyLoss (avoid non-deterministic CUDA kernel)
import torch.nn as _nn
import torch.nn.functional as _F


class _DeterministicCE(_nn.Module):
    def __init__(self, weight=None, reduction="mean", ignore_index=-100, *a, **k):
        super().__init__()
        self.reduction = reduction

    def forward(self, logits, target):
        logp = _F.log_softmax(logits, dim=1)
        nll = -logp.gather(1, target.unsqueeze(1)).squeeze(1)
        if self.reduction == "none":
            return nll
        if self.reduction == "sum":
            return nll.sum()
        return nll.mean()


_nn.CrossEntropyLoss = _DeterministicCE
import torch.nn.modules.loss as _lossmod
_lossmod.CrossEntropyLoss = _DeterministicCE

# --------------------------------------------------------------------------- #
#  Patch the dataloader BEFORE importing beta_fft_label3.
# --------------------------------------------------------------------------- #
from semi.common import PNGBaseDataSets, install_dataset_patch
import dataloaders.dataset as _ds

install_dataset_patch(_ds, dataset_class=PNGBaseDataSets)

# --------------------------------------------------------------------------- #
#  Import the official training module with a neutral argv (it parses args at
#  module scope); we later overwrite its globals.
# --------------------------------------------------------------------------- #
_saved_argv = sys.argv
sys.argv = ["beta_fft_label3.py"]
import beta_fft_label3 as _bf
sys.argv = _saved_argv

# --------------------------------------------------------------------------- #
#  Patch the 4-class ACDC assumptions to 2 classes.
# --------------------------------------------------------------------------- #
from utils.losses import DiceLoss as _DiceLoss

NUM_CLASSES = 2

_bf.dice_loss = _DiceLoss(n_classes=NUM_CLASSES)


def _get_masks_2class(output, nms=0):
    probs = torch.softmax(output, dim=1)
    _, probs = torch.max(probs, dim=1)
    if nms == 1:
        probs = _bf.get_ACDC_2DLargestCC_2class(probs) if hasattr(_bf, "get_ACDC_2DLargestCC_2class") else probs
    return probs


def _largest_cc_2class(segmentation):
    """Binary largest-connected-component keeping only the single biggest
    foreground blob (scipy label). Replaces the 4-class ACDC version."""
    from scipy.ndimage import label as _scipy_label
    batch_list = []
    N = segmentation.shape[0]
    for i in range(N):
        seg = segmentation[i].detach().cpu().numpy()
        fg = (seg > 0).astype(np.int32)
        if fg.sum() == 0:
            batch_list.append(seg)
            continue
        labels, num = _scipy_label(fg)
        if num == 0:
            batch_list.append(seg)
            continue
        largest = labels == (np.bincount(labels.flat)[1:].argmax() + 1)
        batch_list.append(largest.astype(seg.dtype))
    return torch.from_numpy(np.stack(batch_list)).cuda()


_bf.get_ACDC_masks = _get_masks_2class
_bf.get_ACDC_2DLargestCC = _largest_cc_2class
_bf.get_ACDC_2DLargestCC_2class = _largest_cc_2class
_bf.patients_to_slices = lambda dataset, n: n

# --------------------------------------------------------------------------- #
#  Patch val_2D.test_single_volume to a 2D-aware version returning [[dice,hd]].
#  beta-FFT uses medpy; we reuse the project's dice_iou_hd95 for consistency.
# --------------------------------------------------------------------------- #
import val_2D as _val2d
from semi.common import dice_iou_hd95
from PIL import Image as _PILImage


def _test_single_volume_2d(image, label, net, classes, patch_size=[256, 256]):
    img = np.asarray(image, dtype=np.float32)
    gt = np.asarray(label, dtype=np.uint8)
    if img.ndim == 3:
        img = img.squeeze()
    if gt.ndim == 3:
        gt = gt.squeeze()
    gt = (gt >= 128).astype(np.uint8) if gt.max() > 1 else gt.astype(np.uint8)
    img_255 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    img_r = np.array(_PILImage.fromarray(img_255).resize((patch_size[1], patch_size[0]),
                                                         _PILImage.BILINEAR), dtype=np.float32) / 255.0
    x = torch.from_numpy(img_r).unsqueeze(0).unsqueeze(0).cuda()
    net.eval()
    with torch.no_grad():
        out = torch.argmax(torch.softmax(net(x), dim=1), dim=1)[0].cpu().numpy().astype(np.uint8)
    if out.shape != gt.shape:
        out = np.array(_PILImage.fromarray(out).resize((gt.shape[1], gt.shape[0]), _PILImage.NEAREST))
    d, _, hd = dice_iou_hd95(out, gt)
    return [[float(d), float(hd)]]


_val2d.test_single_volume = _test_single_volume_2d
_bf.test_single_volume = _test_single_volume_2d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["BUSI", "DDTI", "TN3K", "BUSI-WHU"], required=True)
    ap.add_argument("--ratio", choices=["10", "20"], required=True)
    ap.add_argument("--pre-iters", type=int, default=10000)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--labeled-bs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--tag", default="seedfix-r1")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.labeled_bs >= args.batch:
        raise ValueError("labeled-bs must be smaller than batch")

    set_seed(args.seed)
    split_dir = SPLITS / args.dataset / f"seed{args.seed}"
    labeled = [x for x in (split_dir / f"labeled_{args.ratio}.txt").read_text(encoding="utf-8").splitlines() if x]
    unlabeled = [x for x in (split_dir / f"unlabeled_{args.ratio}.txt").read_text(encoding="utf-8").splitlines() if x]
    out = RESULT / args.dataset / f"{args.ratio}pct" / f"seed{args.seed}" / args.tag
    out.mkdir(parents=True, exist_ok=True)

    os.environ["SEMI_CFG"] = json.dumps({"root": str(DATA / args.dataset),
                                         "split_dir": str(split_dir),
                                         "ratio_tag": args.ratio,
                                         "dataset": args.dataset})

    # overwrite the module-scope argparse namespace used by pre_train/self_train
    class _A:
        pass

    a = _A()
    a.root_path = str(DATA / args.dataset)
    a.exp = f"betaFFT_{args.dataset}_{args.ratio}"
    a.model = "unet"
    a.pre_iterations = args.pre_iters
    a.max_iterations = args.iters
    a.batch_size = args.batch
    a.labeled_bs = args.labeled_bs
    a.labelnum = len(labeled)
    a.deterministic = 1
    a.base_lr = args.lr
    a.image_size = [256, 256]
    a.seed = args.seed
    a.num_classes = NUM_CLASSES
    a.u_weight = 0.5
    a.gpu = "0"
    a.consistency = 0.1
    a.consistency_rampup = 200.0
    a.magnitude = "6.0"
    a.s_param = 6
    a.patch_size = 64
    a.h_size = 4
    a.w_size = 4
    a.top_num = 4
    _bf.args = a

    config = {
        "method": "beta-FFT", "paper": "CVPR 2025", "dataset": args.dataset,
        "ratio": f"{args.ratio}%", "n_labeled": len(labeled), "n_unlabeled": len(unlabeled),
        "pre_iterations": args.pre_iters, "iterations": args.iters,
        "batch": args.batch, "labeled_bs": args.labeled_bs,
        "input": [256, 256], "optimizer": "SGD", "lr": args.lr, "momentum": 0.9,
        "weight_decay": 1e-4, "architecture": "dual UNet + EMA (FFT swap + cross-pseudo)",
        "seed": args.seed, "split_dir": str(split_dir),
        "selection": "best validation Dice; test never selects",
        "reproducibility": reproducibility_config(args.seed),
        "code_fingerprint": code_fingerprint([
            Path(__file__), CODE / "beta_fft_label3.py",
            CODE / "networks" / "unet.py", CODE / "networks" / "net_factory.py",
            CODE / "utils" / "displacement.py", CODE / "utils" / "losses.py",
            PROJECT / "semi" / "common.py",
        ]),
        "outer_split_manifest_sha256": sha256_file(PROJECT / "SPLIT_MANIFEST.json"),
        "subset_split_info_sha256": sha256_file(split_dir / "split_info.json"),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.dry_run:
        from dataloaders.dataset import BaseDataSets, WeakStrongAugment
        from torchvision import transforms
        db = BaseDataSets(split="train", transform=transforms.Compose([WeakStrongAugment([256, 256])]))
        s = db[0]
        print(json.dumps({"status": "ready", "output": str(out), "train": len(db),
                          "keys": sorted(s.keys()),
                          "img_shape": list(s["image"].shape),
                          "strong_shape": list(s["image_strong"].shape),
                          "label_shape": list(s["label"].shape)}, ensure_ascii=False))
        return

    # two-stage training, mirroring the official __main__
    import shutil
    pre_snapshot = str(out / "pre_model")
    self_snapshot = str(out / "model")
    os.makedirs(pre_snapshot, exist_ok=True)
    os.makedirs(self_snapshot, exist_ok=True)
    shutil.copy(str(CODE / "beta_fft_label3.py"), self_snapshot)

    import logging
    logging.basicConfig(filename=os.path.join(self_snapshot, "log.txt"), level=logging.INFO,
                        format="[%(asctime)s.%(msecs)03d] %(message)s", datefmt="%H:%M:%S")
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(vars(a)))

    _bf.pre_train(a, pre_snapshot)
    _bf.self_train(a, pre_snapshot, self_snapshot)


if __name__ == "__main__":
    main()
