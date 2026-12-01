#!/usr/bin/env python3
"""AD-MT (ECCV 2024) runner for BUSI/DDTI/TN3K.

Reuses the official 2-D method verbatim: one student + two momentum teachers,
Random Periodic Alternate (RPA) updating + Conflict-Combating Module (CCM),
256x256, 30k iterations, SGD(lr=.01), batch 24 (12 labeled + 12 unlabeled).

Only the data/evaluation plumbing is adapted to this project's fixed manifests
(identical to the urpc/mcnet runners): the official ``dataloaders.dataset_2d``
is patched to read PNG manifests instead of ACDC h5 files.
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

PROJECT = Path(__file__).resolve().parents[2]
CODE = PROJECT / "对比" / "AD-MT-main" / "code"
DATA = PROJECT / "数据集" / "当前"
SPLITS = PROJECT / "semi_supervised_splits"
RESULT = PROJECT / "对比" / "AD-MT-main" / "result"
sys.path[:0] = [str(PROJECT), str(CODE)]

import numpy as np
import torch

# --------------------------------------------------------------------------- #
#  AD-MT's train_post_2d_aut imports ``SummaryWriter`` (tensorboard), but this
#  project's runners do not use tensorboard. Provide a no-op stub so the mamba
#  environment stays untouched.
# --------------------------------------------------------------------------- #
import sys as _sys
import types as _types

if "torch.utils.tensorboard" not in _sys.modules:
    def _mkdir_log(self, log_dir=None, *a, **k):
        import os as _os
        if log_dir:
            _os.makedirs(log_dir, exist_ok=True)

    _tb_stub = _types.ModuleType("torch.utils.tensorboard")
    _tb_stub.SummaryWriter = type("SummaryWriter", (), {
        "__init__": _mkdir_log,
        "add_scalar": lambda self, *a, **k: None,
        "add_image": lambda self, *a, **k: None,
        "add_text": lambda self, *a, **k: None,
        "add_scalars": lambda self, *a, **k: None,
        "add_histogram": lambda self, *a, **k: None,
        "add_graph": lambda self, *a, **k: None,
        "close": lambda self: None,
        "flush": lambda self: None,
    })
    _sys.modules["torch.utils.tensorboard"] = _tb_stub
    # also register the submodule path torch.utils.tensorboard.SummaryWriter
    import torch.utils as _tu
    _tu.tensorboard = _tb_stub

from semi.repro import code_fingerprint, reproducibility_config, set_seed, sha256_file

# --------------------------------------------------------------------------- #
#  deterministic CrossEntropyLoss: AD-MT's train() uses ``nn.CrossEntropyLoss``
#  which has no deterministic CUDA kernel. Replace it with a manual log_softmax
#  + NLL implementation (same as the urpc runner's deterministic_cross_entropy).
# --------------------------------------------------------------------------- #
import torch.nn as _nn
import torch.nn.functional as _F


class _DeterministicCE(_nn.Module):
    def __init__(self, *a, **k):
        super().__init__()

    def forward(self, logits, target):
        logp = _F.log_softmax(logits, dim=1)
        return -logp.gather(1, target.unsqueeze(1)).mean()


_nn.CrossEntropyLoss = _DeterministicCE

# --------------------------------------------------------------------------- #
#  Patch AD-MT's dataloader module BEFORE importing train_post_2d_aut.
#  The training module imports ``BaseDataSets`` / ``WeakStrongAugment`` at
#  module scope, so the patch must be in place first.
# --------------------------------------------------------------------------- #
from semi.common import PNGBaseDataSets, install_dataset_patch

import dataloaders.dataset_2d as ds2d_module

# 1) BaseDataSets -> PNG version (reads manifests, gray single-channel, >=128 binarize)
install_dataset_patch(ds2d_module, dataset_class=PNGBaseDataSets)


# 2) WeakStrongAugment -> must emit image_weak / image_strong / label_aug.
#    Reuse the official AD-MT WeakStrongAugment body but operate on the PNG
#    dataset's {image, label} numpy output (0..1 float image, 0/1 uint8 label).
from dataloaders.dataset_2d import WeakStrongAugment as _OfficialWeakStrong
from scipy.ndimage import zoom


class PNGWeakStrongAugment(_OfficialWeakStrong):
    """Same weak/strong augmentation as AD-MT, but resizes via scipy zoom like
    the official class and returns the exact keys train() expects."""

    def __call__(self, sample):
        image_org = sample["image"].copy()
        image, label = sample["image"], sample["label"]

        # geometry (weak)
        if np.random.random() > 0.5:
            image, label = self._rot_flip(image, label)
        elif np.random.random() > 0.5:
            image, label = self._rotate(image, label)

        image_org = self.resize(image_org)
        image = self.resize(image)
        label = self.resize(label)

        # strong = color jitter + blur (official func_strong_augs)
        from dataloaders.dataset_2d import func_strong_augs
        image_strong = func_strong_augs(image, p_color=0.8, p_blur=0.2)

        image_org = torch.from_numpy(image_org.astype(np.float32)).unsqueeze(0)
        image = torch.from_numpy(image.astype(np.float32)).unsqueeze(0)
        label = torch.from_numpy(label.astype(np.uint8))

        return {
            "image": image_org,
            "image_weak": image,
            "image_strong": image_strong,
            "label_aug": label,
        }

    def resize(self, image):
        x, y = image.shape
        return zoom(image, (self.output_size[0] / x, self.output_size[1] / y), order=0)

    @staticmethod
    def _rot_flip(image, label):
        from dataloaders.dataset_2d import random_rot_flip
        return random_rot_flip(image, label)

    @staticmethod
    def _rotate(image, label):
        from dataloaders.dataset_2d import random_rotate
        return random_rotate(image, label)


ds2d_module.WeakStrongAugment = PNGWeakStrongAugment

# 3) patients_to_slices -> for our manifests the labeled count is already the
#    number of slices, so return it verbatim (ACDC mapping is not needed).
import train_post_2d_aut as admt_train

admt_train.patients_to_slices = lambda dataset, n: n

from utils import losses  # noqa: E402  (ensure losses importable after patch)


# --------------------------------------------------------------------------- #
#  Patch val_2D.test_single_volume: the official one assumes 3D volumes (ACDC)
#  and indexes image[ind, :, :]. Our data is 2D single images (numpy HxW), so
#  replace it with a 2D-aware evaluator returning [[dice, hd95]] per class.
# --------------------------------------------------------------------------- #
import val_2D as _val2d
from semi.common import dice_iou_hd95
from PIL import Image as _PILImage


def _test_single_volume_2d(image, label, net, classes, patch_size=[256, 256]):
    img = np.asarray(image, dtype=np.float32)
    gt = np.asarray(label, dtype=np.uint8)
    if img.ndim == 3:  # drop a singleton batch/channel dim if present
        img = img.squeeze()
    if gt.ndim == 3:
        gt = gt.squeeze()
    gt = (gt >= 128).astype(np.uint8) if gt.max() > 1 else gt.astype(np.uint8)
    # resize image to patch size and run the network (avoid PIL mode="F" float path)
    img_255 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    img_r = np.array(_PILImage.fromarray(img_255).resize((patch_size[1], patch_size[0]),
                                                         _PILImage.BILINEAR), dtype=np.float32) / 255.0
    x = torch.from_numpy(img_r).unsqueeze(0).unsqueeze(0).cuda()
    with torch.no_grad():
        out = torch.argmax(torch.softmax(net(x), dim=1), dim=1)[0].cpu().numpy().astype(np.uint8)
    if out.shape != gt.shape:
        out = np.array(_PILImage.fromarray(out).resize((gt.shape[1], gt.shape[0]),
                                                       _PILImage.NEAREST))
    d, _, hd = dice_iou_hd95(out, gt)
    return [[float(d), float(hd)]]


_val2d.test_single_volume = _test_single_volume_2d
# train_post_2d_aut imported it by name, so patch the local binding too.
admt_train.test_single_volume = _test_single_volume_2d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["BUSI", "DDTI", "TN3K", "BUSI-WHU"], required=True)
    ap.add_argument("--ratio", choices=["10", "20"], required=True)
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

    # Build the args dict exactly as AD-MT's train() expects.
    train_args = {
        "root_path": str(DATA / args.dataset),
        "res_path": str(out),  # train() appends exp_labeled_num/model under out/
        "exp": f"ADMT_{args.dataset}_{args.ratio}",
        "model": "unet",
        "num_classes": 2,
        "batch_size": args.batch,
        "labeled_bs": args.labeled_bs,
        "labeled_num": len(labeled),
        "max_iterations": args.iters,
        "base_lr": args.lr,
        "seed": args.seed,
        "patch_size": [256, 256],
        "deterministic": True,
        "poly": True,
        "ema_decay": 0.99,
        "cutmix_prob": 1.0,
        "flag_ulb_loss_type": "dice",
        "conf_threshold": 0.95,
        "consistency": 2.0,
        "consistency_rampup": 50,
        "test_interval_ep": 2,
        "save_interval_epoch": 1000000,
        "gpu_id": 0,
        "flag_pseudo_from_student": False,
        "flag_sampling_based_on_lb": False,
        "alt_flag_epoch_shuffle_teachers": False,
        "alt_flag_conflict_stu_use_more": False,
        "alt_param_ensemble_temp": 1.0,
        "alt_param_threshold_self_training": 0.95,
        "alt_flag_conflict_mode": "pixel_confidence",
        "alt_flag_updating_period_random": True,
        "alt_param_updating_period_iters": 50,
        "alt_param_conflict_weight": 1.0,
    }

    config = {
        "method": "AD-MT", "paper": "ECCV 2024", "dataset": args.dataset,
        "ratio": f"{args.ratio}%", "n_labeled": len(labeled), "n_unlabeled": len(unlabeled),
        "iterations": args.iters, "batch": args.batch, "labeled_bs": args.labeled_bs,
        "input": [256, 256], "optimizer": "SGD", "lr": args.lr, "momentum": 0.9,
        "weight_decay": 1e-4, "lr_schedule": "poly(power=0.9)",
        "architecture": "UNet + 2 momentum teachers (RPA + CCM)", "seed": args.seed,
        "split_dir": str(split_dir), "selection": "best validation Dice; test never selects",
        "reproducibility": reproducibility_config(args.seed),
        "code_fingerprint": code_fingerprint([
            Path(__file__),
            CODE / "train_post_2d_aut.py",
            CODE / "train_utils.py",
            CODE / "networks" / "unet.py",
            CODE / "networks" / "net_factory.py",
            PROJECT / "semi" / "common.py",
        ]),
        "outer_split_manifest_sha256": sha256_file(PROJECT / "SPLIT_MANIFEST.json"),
        "subset_split_info_sha256": sha256_file(split_dir / "split_info.json"),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.dry_run:
        # Quick sanity check of the patched data layer without training.
        from dataloaders.dataset_2d import BaseDataSets, WeakStrongAugment, TwoStreamBatchSampler
        from torchvision import transforms
        db = BaseDataSets(split="train", transform=transforms.Compose([WeakStrongAugment([256, 256])]))
        s = db[0]
        print(json.dumps({"status": "ready", "output": str(out),
                          "train": len(db), "keys": sorted(s.keys()),
                          "weak_shape": list(s["image_weak"].shape),
                          "strong_shape": list(s["image_strong"].shape),
                          "label_shape": list(s["label_aug"].shape)}, ensure_ascii=False))
        return

    # Run the official AD-MT training loop verbatim. (train() recomputes its own
    # snapshot_path from args["res_path"]; the second argument is ignored.)
    admt_train.train(train_args, str(out))


if __name__ == "__main__":
    main()
