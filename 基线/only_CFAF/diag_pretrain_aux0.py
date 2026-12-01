#!/usr/bin/env python3
"""Single-variable pre-train diagnostic for only_CFAF on DDTI 20%:
Identical architecture, seed, split, and pre_train budget (10k iters),
changing ONLY cfaf_mix_loss aux_weight from 0.25 -> 0.0.
Does not modify only_CFAF/code or overwrite any existing results.
"""

import json
import logging
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

SANDBOX_DIR = Path(__file__).resolve().parent
CODE_DIR = SANDBOX_DIR / "code"
PROJECT = SANDBOX_DIR.parents[1]
DATA = PROJECT / "数据集" / "当前"
SPLITS = PROJECT / "semi_supervised_splits"

sys.path.insert(0, str(PROJECT))

import numpy as np
import torch
import torch.backends.cudnn as cudnn

from semi.common import PNGBaseDataSets, build_eval
from semi.repro import code_fingerprint, install_deterministic_dataloader, reproducibility_config


def set_bcp_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


def main():
    dataset = "DDTI"
    ratio = "20"
    seed = 1337
    pre_iters = 10000
    val_interval = 200
    batch = 24
    labeled_bs = 12
    lr = 0.01
    tag = "diag-aux0-pre"

    set_bcp_seed(seed)
    split_dir = SPLITS / dataset / f"seed{seed}"
    labeled_list = [x for x in (split_dir / f"labeled_{ratio}.txt").read_text(encoding="utf-8").splitlines() if x]
    n_labeled = len(labeled_list)

    out_dir = SANDBOX_DIR / "result" / dataset / f"{ratio}pct" / f"seed{seed}" / tag
    pre_dir = out_dir / "pre_train"
    pre_dir.mkdir(parents=True, exist_ok=True)

    os.environ["SEMI_CFG"] = json.dumps({
        "root": str(DATA / dataset),
        "split_dir": str(split_dir),
        "ratio_tag": ratio,
        "dataset": dataset,
    })

    sys.path.insert(0, str(CODE_DIR))
    os.chdir(CODE_DIR)

    import dataloaders.dataset as D
    D.BaseDataSets = PNGBaseDataSets

    sys.argv = [
        "x",
        "--root_path", str(DATA / dataset),
        "--exp", f"only_CFAF_diag_aux0_{dataset}",
        "--model", "unet",
        "--pre_iterations", str(pre_iters),
        "--max_iterations", "30000",
        "--val_interval", str(val_interval),
        "--batch_size", str(batch),
        "--labeled_bs", str(labeled_bs),
        "--base_lr", str(lr),
        "--num_classes", "2",
        "--labelnum", str(n_labeled),
        "--seed", str(seed),
        "--gpu", "0",
    ]
    T = __import__("ACDC_BCP_train")
    install_deterministic_dataloader(T, seed)

    from utils import losses
    T.dice_loss = losses.DiceLoss(n_classes=2)
    T.patients_to_slices = lambda root, n: n_labeled
    T.val_2d.test_single_volume = build_eval((256, 256))

    # Single-variable change: force aux_weight=0.0 in cfaf_mix_loss
    orig_cfaf_mix_loss = T.cfaf_mix_loss

    def cfaf_mix_loss_aux0(outputs, img_l, patch_l, mask, l_weight=1.0, u_weight=0.5, unlab=False, aux_weight=0.0):
        return orig_cfaf_mix_loss(
            outputs, img_l, patch_l, mask,
            l_weight=l_weight, u_weight=u_weight, unlab=unlab, aux_weight=0.0,
        )

    T.cfaf_mix_loss = cfaf_mix_loss_aux0

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(str(out_dir / "train.log"), mode="w", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)

    logging.info("DIAG aux_weight=0.0 dataset=%s ratio=%s%% pre_iters=%d", dataset, ratio, pre_iters)
    (out_dir / "config.json").write_text(json.dumps({
        "diagnostic": "only_CFAF pre_train with aux_weight=0.0",
        "dataset": dataset,
        "ratio": f"{ratio}%",
        "aux_weight": 0.0,
        "pre_iters": pre_iters,
        "seed": seed,
        "reproducibility": reproducibility_config(seed),
        "code_fingerprint": code_fingerprint([Path(__file__).resolve(), CODE_DIR / "ACDC_BCP_train.py", CODE_DIR / "networks" / "modules_cfaf.py"]),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    T.pre_snapshot_path = str(pre_dir)
    T.pre_train(T.args, str(pre_dir))
    elapsed_sec = round(time.time() - t0, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)

    keep_path = (pre_dir / "unet_best_model.pth").resolve()
    pruned = 0
    for p in list(pre_dir.glob("*.pth")):
        if p.resolve() != keep_path:
            p.unlink()
            pruned += 1

    txt = (out_dir / "train.log").read_text(encoding="utf-8", errors="ignore")
    vals = [(int(it), float(v)) for it, v in re.findall(r"iteration\s+(\d+)\s*:\s*mean_dice\s*:\s*([0-9.]+)", txt)]
    best_it, best_val = max(vals, key=lambda x: x[1]) if vals else (None, None)
    last_val = vals[-1][1] if vals else None
    summary = {
        "diagnostic": "only_CFAF_pretrain_aux0",
        "dataset": dataset,
        "ratio": f"{ratio}%",
        "aux_weight": 0.0,
        "pre_best_val_pct": round(best_val * 100, 2) if best_val is not None else None,
        "pre_best_iter": best_it,
        "pre_last_val_pct": round(last_val * 100, 2) if last_val is not None else None,
        "elapsed_sec": elapsed_sec,
        "peak_vram_mb": peak_vram_mb,
        "pruned_ckpts": pruned,
        "curve": [{"iter": it, "val_dice_pct": round(v * 100, 2)} for it, v in vals],
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "pre_diag_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / ".done").write_text("ok\n", encoding="utf-8")
    logging.info("DIAG DONE pre_best_val=%.2f%% @ %s (last=%.2f%%)", summary["pre_best_val_pct"] or 0.0, str(best_it), summary["pre_last_val_pct"] or 0.0)


if __name__ == "__main__":
    main()