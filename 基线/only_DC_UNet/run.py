#!/usr/bin/env python3
"""Standalone launcher for DC_UNet (Truly Complementary Dual-Path Context & Detail UNet on BCP)."""

import argparse
import csv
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
RESULT_ROOT = SANDBOX_DIR / "result"
PROJECT = SANDBOX_DIR.parents[1]
DATA = PROJECT / "数据集" / "当前"
SPLITS = PROJECT / "semi_supervised_splits"

sys.path.insert(0, str(PROJECT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from PIL import Image

from semi.common import PNGBaseDataSets, build_eval, dice_iou_hd95
from semi.repro import (
    code_fingerprint,
    install_deterministic_dataloader,
    reproducibility_config,
    sha256_file,
)


def set_bcp_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


@torch.no_grad()
def evaluate_test_set(model, dataset: str, split_dir: Path, data_root: Path, device: torch.device):
    model.eval()
    test_list = [x for x in (split_dir / "test.txt").read_text(encoding="utf-8").splitlines() if x]
    src_dir = data_root / "test"
    is_buswhu = (dataset == "BUSI-WHU") or (src_dir / "metadata.csv").is_file()
    mask_map = {}
    if is_buswhu:
        with (src_dir / "metadata.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                mask_map[Path(row["image_file_name"]).name] = Path(row["mask_file_name"]).name

    img_dir = src_dir / ("images" if is_buswhu else "img")
    mask_dir = src_dir / ("masks" if is_buswhu else "mask")
    rows = []
    per_sample = []
    for name in test_list:
        img = Image.open(img_dir / name).convert("L")
        mask_name = mask_map.get(name, name) if is_buswhu else name
        mask = Image.open(mask_dir / mask_name).convert("L")
        gt = (np.array(mask) >= 128).astype(np.uint8)

        img_r = np.array(img.resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
        x = torch.from_numpy(img_r).unsqueeze(0).unsqueeze(0).float().to(device)
        out = model(x)
        pred = torch.argmax(torch.softmax(out, dim=1), dim=1)[0].cpu().numpy().astype(np.uint8)
        if pred.shape != gt.shape:
            pred = np.asarray(Image.fromarray(pred).resize((gt.shape[1], gt.shape[0]), Image.NEAREST), dtype=np.uint8)
        d_i, iou_i, hd_i = dice_iou_hd95(pred, gt)
        rows.append((d_i, iou_i, hd_i))
        per_sample.append({
            "name": name,
            "dice": float(d_i),
            "iou": float(iou_i),
            "hd95": float(hd_i),
            "pred_fg_px": int(pred.sum()),
            "gt_fg_px": int(gt.sum()),
        })

    return (
        float(np.mean([r[0] for r in rows])),
        float(np.mean([r[1] for r in rows])),
        float(np.mean([r[2] for r in rows])),
        per_sample,
    )


def export_training_curves(method_name: str, dataset: str, ratio: str, out_dir: Path):
    log_path = out_dir / "train.log"
    lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines() if log_path.is_file() else []
    phase = "pre_train"
    loss_re = re.compile(r"iteration\s+(\d+)\s*:\s*loss\s*:\s*([0-9.eE+-]+)")
    val_re = re.compile(r"iteration\s+(\d+)\s*:\s*mean_dice\s*:\s*([0-9.]+)")

    records = {}
    for line in lines:
        low = line.lower()
        if "start self-training" in low or "start self_training" in low:
            phase = "self_train"
            continue
        m = loss_re.search(line)
        if m:
            k = (phase, int(m.group(1)))
            records.setdefault(k, {"train_loss": None, "val_dice": None})["train_loss"] = float(m.group(2))
            continue
        m = val_re.search(line)
        if m:
            k = (phase, int(m.group(1)))
            records.setdefault(k, {"train_loss": None, "val_dice": None})["val_dice"] = float(m.group(2))

    order = {"pre_train": 0, "self_train": 1}
    rows = [
        (ph, st, vals["train_loss"], vals["val_dice"])
        for (ph, st), vals in sorted(records.items(), key=lambda kv: (order.get(kv[0][0], 0), kv[0][1]))
    ]
    with (out_dir / "training_curve.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["phase", "iter", "train_loss", "val_dice"])
        for ph, st, loss_v, vd in rows:
            w.writerow([ph, st, "" if loss_v is None else f"{loss_v:.6f}", "" if vd is None else f"{vd:.6f}"])

    pre_max = max([st for ph, st, _, _ in rows if ph == "pre_train"], default=0)
    gx = lambda ph, st: (st + pre_max) if ph == "self_train" else st
    loss_pts = [(gx(ph, st), lv) for ph, st, lv, _ in rows if lv is not None]
    self_val_pts = [(st, vd) for ph, st, _, vd in rows if ph == "self_train" and vd is not None]
    all_val_pts = [(gx(ph, st), vd) for ph, st, _, vd in rows if vd is not None]

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    if loss_pts:
        xs, ys = zip(*loss_pts)
        axes[0].plot(xs, ys, linewidth=1.0, alpha=0.85, color="#1f77b4")
    axes[0].set_ylabel("Train Loss")
    axes[0].set_title(f"{method_name} | {dataset} {ratio}% Training Curve")
    axes[0].grid(True, linestyle="--", alpha=0.35)

    best_self_val = None
    if all_val_pts:
        xs, ys = zip(*all_val_pts)
        axes[1].plot(xs, ys, linewidth=1.4, color="#d62728", marker=".", markersize=3)
    if self_val_pts:
        bs, bv = max(self_val_pts, key=lambda t: t[1])
        best_self_val = bv
        axes[1].scatter([bs + pre_max], [bv], color="#2ca02c", zorder=5, s=40)
        axes[1].annotate(f"best={bv:.4f}@{bs}", xy=(bs + pre_max, bv), xytext=(5, -12),
                         textcoords="offset points", fontsize=8, color="#2ca02c")
    if pre_max > 0:
        for ax in axes:
            ax.axvline(pre_max, color="#555555", linestyle="--", linewidth=1.0, alpha=0.7)
    axes[1].set_ylabel("Val Dice")
    axes[1].set_xlabel("Iteration")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "training_curve.png", dpi=140)
    plt.close(fig)
    return best_self_val


def prune_checkpoints(out_dir: Path):
    keep_rel = "self_train/unet_best_model.pth"
    keep_path = (out_dir / keep_rel).resolve()
    if not keep_path.is_file():
        raise FileNotFoundError(f"Expected best checkpoint missing: {keep_path}")
    deleted = 0
    for p in list(out_dir.rglob("*.pth")):
        if p.resolve() != keep_path:
            p.unlink()
            deleted += 1
    return keep_rel, round(keep_path.stat().st_size / (1024 * 1024), 3), deleted


def profile_model(model_cls, device: torch.device, fusion_mode: str, context_dropout: float):
    m = model_cls(in_chns=1, class_num=2, fusion_mode=fusion_mode, context_dropout=context_dropout).to(device)
    m.eval()
    params_m = round(sum(p.numel() for p in m.parameters()) / 1e6, 4)
    x = torch.randn(1, 1, 256, 256, device=device)
    flops_g = None
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            _ = m(x)
        flops_g = round(fc.get_total_flops() / 1e9, 4)
    except Exception:
        flops_g = None

    with torch.no_grad():
        for _ in range(10):
            _ = m(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 50
        for _ in range(iters):
            _ = m(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms_per_img = round((time.perf_counter() - t0) * 1000.0 / iters, 3)

    del m, x
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "params_inference_M": params_m,
        "flops_inference_G": flops_g,
        "inference_ms_per_image": ms_per_img,
        "profile_device": str(device),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["BUSI", "DDTI", "TN3K", "BUSI-WHU"])
    ap.add_argument("--ratio", required=True, choices=["10", "20"])
    ap.add_argument("--pre_iters", type=int, default=10000)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--val_interval", type=int, default=200)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--labeled_bs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--fusion_mode", default="gated", choices=["fixed_avg", "gated"])
    ap.add_argument("--branch_weight", type=float, default=0.0)
    ap.add_argument("--disagree_soft", type=int, default=0, choices=[0, 1])
    ap.add_argument("--soft_temp", type=float, default=1.5)
    ap.add_argument("--context_dropout", type=float, default=0.15)
    ap.add_argument("--tag", default="seedfix-r1")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if args.tag is None:
        if args.fusion_mode == "fixed_avg" and args.disagree_soft == 0:
            args.tag = "fixed_avg-r1"
        elif args.fusion_mode == "gated" and args.disagree_soft == 0:
            args.tag = "gated-r1"
        elif args.fusion_mode == "gated" and args.disagree_soft == 1:
            args.tag = "gated-soft-r1"
        else:
            args.tag = f"{args.fusion_mode}-soft{args.disagree_soft}-r1"

    set_bcp_seed(args.seed)
    split_dir = SPLITS / args.dataset / f"seed{args.seed}"
    labeled_list = [x for x in (split_dir / f"labeled_{args.ratio}.txt").read_text(encoding="utf-8").splitlines() if x]
    unlabeled_list = [x for x in (split_dir / f"unlabeled_{args.ratio}.txt").read_text(encoding="utf-8").splitlines() if x]
    n_labeled = len(labeled_list)

    out_dir = RESULT_ROOT / args.dataset / f"{args.ratio}pct" / f"seed{args.seed}" / args.tag
    if args.dry_run:
        sys.path.insert(0, str(CODE_DIR))
        from networks.unet import UNet_2d
        m = UNet_2d(in_chns=1, class_num=2, fusion_mode=args.fusion_mode, context_dropout=args.context_dropout)
        params_m = round(sum(p.numel() for p in m.parameters()) / 1e6, 4)
        print(json.dumps({
            "status": "ready",
            "method": "only_DC_UNet",
            "dataset": args.dataset,
            "ratio": f"{args.ratio}%",
            "fusion_mode": args.fusion_mode,
            "branch_weight": args.branch_weight,
            "disagree_soft": args.disagree_soft,
            "soft_temp": args.soft_temp,
            "context_dropout": args.context_dropout,
            "n_labeled": n_labeled,
            "n_unlabeled": len(unlabeled_list),
            "params_inference_M": params_m,
            "output": str(out_dir),
        }, ensure_ascii=False))
        return

    pre_dir, self_dir = out_dir / "pre_train", out_dir / "self_train"
    for d in (pre_dir, self_dir):
        d.mkdir(parents=True, exist_ok=True)

    os.environ["SEMI_CFG"] = json.dumps({
        "root": str(DATA / args.dataset),
        "split_dir": str(split_dir),
        "ratio_tag": args.ratio,
        "dataset": args.dataset,
    })

    sys.path.insert(0, str(CODE_DIR))
    os.chdir(CODE_DIR)

    import dataloaders.dataset as D
    D.BaseDataSets = PNGBaseDataSets

    sys.argv = [
        "x",
        "--root_path", str(DATA / args.dataset),
        "--exp", f"DC_UNet_{args.dataset}_{args.tag}",
        "--model", "unet",
        "--pre_iterations", str(args.pre_iters),
        "--max_iterations", str(args.iters),
        "--val_interval", str(args.val_interval),
        "--batch_size", str(args.batch),
        "--labeled_bs", str(args.labeled_bs),
        "--base_lr", str(args.lr),
        "--num_classes", "2",
        "--labelnum", str(n_labeled),
        "--seed", str(args.seed),
        "--fusion_mode", str(args.fusion_mode),
        "--branch_weight", str(args.branch_weight),
        "--disagree_soft", str(args.disagree_soft),
        "--soft_temp", str(args.soft_temp),
        "--context_dropout", str(args.context_dropout),
        "--gpu", "0",
    ]
    T = __import__("ACDC_BCP_train")
    install_deterministic_dataloader(T, args.seed)

    from utils import losses
    from networks.unet import UNet_2d
    T.dice_loss = losses.DiceLoss(n_classes=2)
    T.patients_to_slices = lambda root, n: n_labeled
    T.val_2d.test_single_volume = build_eval((256, 256))

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(str(out_dir / "train.log"), mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)

    logging.info(
        "DC_UNet dataset=%s ratio=%s%% tag=%s fusion=%s branch_w=%.3f disagree_soft=%d temp=%.2f drop=%.2f",
        args.dataset, args.ratio, args.tag, args.fusion_mode, args.branch_weight,
        args.disagree_soft, args.soft_temp, args.context_dropout,
    )

    tracked_files = [
        Path(__file__).resolve(),
        CODE_DIR / "ACDC_BCP_train.py",
        CODE_DIR / "networks" / "unet.py",
        CODE_DIR / "networks" / "modules_dcunet.py",
        PROJECT / "semi" / "common.py",
        PROJECT / "semi" / "repro.py",
    ]
    (out_dir / "config.json").write_text(json.dumps({
        "method": "only_DC_UNet",
        "innovation": "Structurally Asymmetric Detail-Context Dual-Path UNet + Feature-Guided Fusion + Optional Disagreement Soft Supervision",
        "base": "BCP (CVPR 2023)",
        "dataset": args.dataset,
        "ratio": f"{args.ratio}%",
        "tag": args.tag,
        "fusion_mode": args.fusion_mode,
        "branch_weight": args.branch_weight,
        "disagree_soft": args.disagree_soft,
        "soft_temp": args.soft_temp,
        "context_dropout": args.context_dropout,
        "n_labeled": n_labeled,
        "batch": args.batch,
        "labeled_bs": args.labeled_bs,
        "pre_iters": args.pre_iters,
        "self_iters": args.iters,
        "val_interval": args.val_interval,
        "lr": args.lr,
        "seed": args.seed,
        "split_dir": str(split_dir),
        "input": [256, 256],
        "reproducibility": reproducibility_config(args.seed),
        "code_fingerprint": code_fingerprint(tracked_files),
        "outer_split_manifest_sha256": sha256_file(PROJECT / "SPLIT_MANIFEST.json"),
        "subset_split_info_sha256": sha256_file(split_dir / "split_info.json"),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.time()

    T.pre_snapshot_path = str(pre_dir)
    T.pre_train(T.args, str(pre_dir))
    pre_ckpt = pre_dir / "unet_best_model.pth"
    if not pre_ckpt.is_file():
        raise FileNotFoundError(f"Pre-train best checkpoint missing: {pre_ckpt}")
    logging.info("pre-training finished, start self-training")
    T.self_train(T.args, str(pre_dir), str(self_dir))
    logging.info("self-training finished")

    elapsed_sec = time.time() - t0
    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)

    best_ckpt = self_dir / "unet_best_model.pth"
    eval_net = UNet_2d(
        in_chns=1, class_num=2,
        fusion_mode=args.fusion_mode, context_dropout=args.context_dropout,
    ).to(device)
    raw_sd = torch.load(str(best_ckpt), map_location=device, weights_only=False)
    state_dict = raw_sd["net"] if isinstance(raw_sd, dict) and "net" in raw_sd else raw_sd
    eval_net.load_state_dict(state_dict)

    test_dice, test_iou, test_hd95, per_sample = evaluate_test_set(
        eval_net, args.dataset, split_dir, DATA / args.dataset, device
    )
    del eval_net
    torch.cuda.empty_cache()

    best_val_dice = export_training_curves("only_DC_UNet", args.dataset, args.ratio, out_dir)
    keep_rel, ckpt_mb, pruned_cnt = prune_checkpoints(out_dir)
    prof = profile_model(UNet_2d, device, args.fusion_mode, args.context_dropout)

    test_metrics = {
        "method": "only_DC_UNet",
        "dataset": args.dataset,
        "ratio": f"{args.ratio}%",
        "tag": args.tag,
        "fusion_mode": args.fusion_mode,
        "branch_weight": args.branch_weight,
        "disagree_soft": args.disagree_soft,
        "val_dice": best_val_dice,
        "test_dice": test_dice,
        "test_iou": test_iou,
        "test_hd95_raw_px": test_hd95,
        "selection_rule": "checkpoint selected only by self_train validation Dice; test never selects",
        "checkpoint": keep_rel,
        "per_sample": per_sample,
    }
    (out_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    summary = {
        "method": "only_DC_UNet",
        "dataset": args.dataset,
        "ratio": f"{args.ratio}%",
        "tag": args.tag,
        "fusion_mode": args.fusion_mode,
        "branch_weight": args.branch_weight,
        "disagree_soft": args.disagree_soft,
        "training_time_sec": round(elapsed_sec, 2),
        "training_time_hours": round(elapsed_sec / 3600.0, 4),
        "peak_vram_mb": peak_vram_mb,
        **prof,
        "best_checkpoint": keep_rel,
        "best_checkpoint_mb": ckpt_mb,
        "pruned_checkpoints_count": pruned_cnt,
        "val_dice": best_val_dice,
        "test_dice": test_dice,
        "test_iou": test_iou,
        "test_hd95_raw_px": test_hd95,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / ".done").write_text("ok\n", encoding="utf-8")
    logging.info(
        "ALL DONE DC_UNet %s %s%% (%s) -> val_dice=%s test_dice=%.6f iou=%.6f hd95=%.2f params=%.4fM",
        args.dataset, args.ratio, args.tag, str(best_val_dice), test_dice, test_iou, test_hd95, prof["params_inference_M"],
    )


if __name__ == "__main__":
    main()
