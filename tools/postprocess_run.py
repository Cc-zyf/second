#!/usr/bin/env python3
"""Post-process a finished training run:
1) Ensure test_metrics.json exists (calling official evaluator if needed)
2) Export training_curve.csv and training_curve.png from train.log / metrics.jsonl
3) Prune intermediate *.pth checkpoints so only the single best inference weight remains
4) Profile inference params/FLOPs/latency and write run_summary.json
"""

import argparse
import csv
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

PROJECT = Path(__file__).resolve().parent.parent
PY = "/home/zyf/anaconda3/envs/mamba/bin/python"

PKG = {
    "UA-MT": "UA-MT-master",
    "CPS": "CPS_TorchSemiSeg",
    "MeanTeacher": "MeanTeacher_SSL4MIS",
    "MC-Net+": "MC-Net",
    "URPC": "SSL4MIS",
    "BCP": "BCP",
    "ICT": "ICT",
    "ABD": "ABD",
    "UNet-Sup": "UNet_SupOnly",
}

KEEP_BEST_REL = {
    "UA-MT": "best_model.pth",
    "CPS": "best.pth",
    "ICT": "best.pth",
    "URPC": "best.pth",
    "MC-Net+": "best.pth",
    "MeanTeacher": "unet_best_model.pth",
    "BCP": "self_train/unet_best_model.pth",
    "ABD": "self_train/unet_best_model1.pth",
    "UNet-Sup": "best_model.pth",
}


def ensure_test_metrics(method, dataset, ratio, out_dir):
    tm_path = out_dir / "test_metrics.json"
    if tm_path.is_file():
        return json.loads(tm_path.read_text(encoding="utf-8"))

    if method == "UA-MT":
        cmd = [
            PY, str(PROJECT / "runs" / "evaluate_main_methods_v2.py"),
            "--method", "UA-MT", "--dataset", dataset, "--ratio", ratio,
        ]
    elif method in ("MeanTeacher", "BCP", "ABD"):
        cmd = [
            PY, str(PROJECT / "runs" / "evaluate_unet_methods.py"),
            "--method", method, "--dataset", dataset, "--ratio", ratio,
        ]
    else:
        raise FileNotFoundError(f"test_metrics.json missing for {method} {dataset} {ratio}% at {tm_path}")

    rc = subprocess.run(cmd, cwd=PROJECT).returncode
    if rc != 0 or not tm_path.is_file():
        raise RuntimeError(f"Evaluator failed (rc={rc}) for {method} {dataset} {ratio}%")
    return json.loads(tm_path.read_text(encoding="utf-8"))


def parse_training_logs(method, out_dir):
    """Return list of (phase, step, train_loss, val_dice) sorted by stage and step."""
    log_candidates = [out_dir / "train.log", out_dir / "nohup.out"]
    log_lines = []
    for lp in log_candidates:
        if lp.is_file():
            log_lines = lp.read_text(encoding="utf-8", errors="ignore").splitlines()
            if log_lines:
                break

    two_stage = method in ("BCP", "ABD")
    phase = "pre_train" if two_stage else "train"

    loss_re_1 = re.compile(r"iteration\s+(\d+)\s*:\s*loss\s*:\s*([0-9.eE+-]+)")
    loss_re_2 = re.compile(r"\biter=(\d+)\b.*?\bloss=([0-9.eE+-]+)")
    val_re_1 = re.compile(r"iteration\s+(\d+)\s*:\s*(?:model1_)?mean_dice\s*:\s*([0-9.]+)")
    val_re_2 = re.compile(r"validation\s+iter=(\d+)\s+dice=([0-9.]+)")

    records = {}  # (phase, step) -> {"train_loss": ..., "val_dice": ...}

    def put(ph, st, key, val):
        k = (ph, int(st))
        if k not in records:
            records[k] = {"train_loss": None, "val_dice": None}
        records[k][key] = float(val)

    for line in log_lines:
        if two_stage and ("start self-training" in line.lower() or "start self_training" in line.lower()):
            phase = "self_train"
            continue

        m = loss_re_1.search(line) or loss_re_2.search(line)
        if m:
            put(phase, int(m.group(1)), "train_loss", float(m.group(2)))
            continue

        m = val_re_1.search(line) or val_re_2.search(line)
        if m:
            put(phase, int(m.group(1)), "val_dice", float(m.group(2)))

    # Fallback / supplement val_dice from metrics.jsonl if present
    metrics_jsonl = out_dir / "metrics.jsonl"
    if metrics_jsonl.is_file():
        for raw in metrics_jsonl.read_text(encoding="utf-8", errors="ignore").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                obj = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if obj.get("split") == "val" and "step" in obj and "dice" in obj:
                put("train", int(obj["step"]), "val_dice", float(obj["dice"]))
            elif "iteration" in obj and "val_dice" in obj:
                put("train", int(obj["iteration"]), "val_dice", float(obj["val_dice"]))

    phase_order = {"pre_train": 0, "train": 0, "self_train": 1}
    rows = []
    for (ph, st), vals in sorted(records.items(), key=lambda kv: (phase_order.get(kv[0][0], 0), kv[0][1])):
        rows.append((ph, st, vals["train_loss"], vals["val_dice"]))
    return rows


def export_curves(method, dataset, ratio, out_dir):
    rows = parse_training_logs(method, out_dir)
    csv_path = out_dir / "training_curve.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["phase", "iter", "train_loss", "val_dice"])
        for ph, st, loss, vd in rows:
            w.writerow([
                ph, st,
                "" if loss is None else f"{loss:.6f}",
                "" if vd is None else f"{vd:.6f}",
            ])

    pre_max = max([st for ph, st, _, _ in rows if ph == "pre_train"], default=0)

    def gx(ph, st):
        return st + pre_max if ph == "self_train" else st

    loss_pts = [(gx(ph, st), loss) for ph, st, loss, _ in rows if loss is not None]
    val_pts = [(gx(ph, st), vd) for ph, st, _, vd in rows if vd is not None]

    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    if loss_pts:
        xs, ys = zip(*loss_pts)
        axes[0].plot(xs, ys, linewidth=1.0, alpha=0.85, color="#1f77b4")
    axes[0].set_ylabel("Train Loss")
    axes[0].set_title(f"{method} | {dataset} {ratio}% Training Curve")
    axes[0].grid(True, linestyle="--", alpha=0.35)

    best_val_dice = None
    if val_pts:
        xs, ys = zip(*val_pts)
        axes[1].plot(xs, ys, linewidth=1.4, color="#d62728", marker=".", markersize=3)
        bx, by = max(val_pts, key=lambda t: t[1])
        best_val_dice = by
        axes[1].scatter([bx], [by], color="#2ca02c", zorder=5, s=40)
        axes[1].annotate(f"best={by:.4f}@{bx}", xy=(bx, by), xytext=(5, -12),
                         textcoords="offset points", fontsize=8, color="#2ca02c")
    if pre_max > 0 and any(ph == "self_train" for ph, _, _, _ in rows):
        for ax in axes:
            ax.axvline(pre_max, color="#555555", linestyle="--", linewidth=1.0, alpha=0.7)
        axes[0].text(pre_max, axes[0].get_ylim()[1], " self_train", va="top", fontsize=8, color="#555555")

    axes[1].set_ylabel("Val Dice")
    axes[1].set_xlabel("Iteration")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_dir / "training_curve.png", dpi=140)
    plt.close(fig)
    return best_val_dice


def prune_checkpoints(method, out_dir):
    keep_rel = KEEP_BEST_REL[method]
    keep_path = (out_dir / keep_rel).resolve()
    if not keep_path.is_file():
        raise FileNotFoundError(f"Expected best checkpoint missing before prune: {keep_path}")

    deleted = 0
    for p in list(out_dir.rglob("*.pth")):
        if p.resolve() != keep_path:
            p.unlink()
            deleted += 1

    # Remove empty pre_train dir if left behind (for BCP/ABD)
    pre_dir = out_dir / "pre_train"
    if pre_dir.is_dir() and not any(pre_dir.iterdir()):
        pre_dir.rmdir()

    if not keep_path.is_file():
        raise RuntimeError(f"Best checkpoint vanished after prune: {keep_path}")
    return keep_rel, round(keep_path.stat().st_size / (1024 * 1024), 3), deleted


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_inference_model(method):
    """Build single inference network and return (model, in_channels)."""
    if method in ("UA-MT", "MeanTeacher", "ICT", "UNet-Sup"):
        mod = _load_mod(f"prof_{method}_unet", PROJECT / "对比/MeanTeacher_SSL4MIS/code/networks/unet.py")
        return mod.UNet(in_chns=1, class_num=2), 1
    if method in ("BCP", "ABD"):
        pkg_dir = "BCP" if method == "BCP" else "ABD"
        mod = _load_mod(f"prof_{method}_unet", PROJECT / f"对比/{pkg_dir}/code/networks/unet.py")
        return mod.UNet_2d(in_chns=1, class_num=2), 1
    if method == "URPC":
        mod = _load_mod("prof_urpc_unet", PROJECT / "对比/SSL4MIS/code/networks/unet.py")
        return mod.UNet_URPC(in_chns=1, class_num=2), 1
    if method == "MC-Net+":
        mod = _load_mod("prof_mcnet_unet", PROJECT / "对比/MC-Net/code/networks/unet.py")
        return mod.MCNet2d_v2(in_chns=1, class_num=2), 1
    if method == "CPS":
        upstream = PROJECT / "对比" / "CPS_TorchSemiSeg"
        exp = upstream / "exp.voc" / "voc8.res50v3+.CPS"
        furnace = upstream / "furnace"
        old_cwd = Path.cwd()
        old_sys_path = list(sys.path)
        sys.path[:0] = [str(exp), str(furnace)]
        if "easydict" not in sys.modules:
            ed_mod = types.ModuleType("easydict")
            class EasyDict(dict):
                __getattr__ = dict.__getitem__
                __setattr__ = dict.__setitem__
            ed_mod.EasyDict = EasyDict
            sys.modules["easydict"] = ed_mod
        os.chdir(exp)
        try:
            from network import SingleNetwork
            from config import config as cps_cfg
            m = SingleNetwork(2, criterion=None, norm_layer=nn.BatchNorm2d, pretrained_model=None)
            return m, 3
        finally:
            os.chdir(old_cwd)
            sys.path[:] = old_sys_path
    raise ValueError(f"Unsupported method: {method}")


def profile_model(method):
    model, in_ch = build_inference_model(method)
    model.eval()
    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    x = torch.randn(1, in_ch, 256, 256, device=device)

    flops_g = None
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            out = model(x)
            if isinstance(out, (tuple, list)):
                _ = out[0]
        flops_g = round(fc.get_total_flops() / 1e9, 4)
    except Exception:
        flops_g = None

    with torch.no_grad():
        for _ in range(10):
            out = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        iters = 50
        for _ in range(iters):
            out = model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms_per_img = round((time.perf_counter() - t0) * 1000.0 / iters, 3)

    del model, x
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
    ap.add_argument("--method", choices=list(PKG), required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ratio", choices=["10", "20", "100"], required=True)
    ap.add_argument("--tag", default="seedfix-r1")
    ap.add_argument("--elapsed-sec", type=float, default=None)
    ap.add_argument("--peak-vram-mb", type=float, default=None)
    ap.add_argument("--profile-only", action="store_true", help="Smoke test model complexity profiling only")
    args = ap.parse_args()

    if args.profile_only:
        print(json.dumps({"method": args.method, **profile_model(args.method)}, ensure_ascii=False))
        return

    out_dir = PROJECT / "对比" / PKG[args.method] / "result" / args.dataset / f"{args.ratio}pct" / "seed1337" / args.tag
    if not out_dir.is_dir():
        raise FileNotFoundError(f"Result directory not found: {out_dir}")

    tm = ensure_test_metrics(args.method, args.dataset, args.ratio, out_dir)
    best_val_from_log = export_curves(args.method, args.dataset, args.ratio, out_dir)
    best_ckpt_rel, best_ckpt_mb, n_pruned = prune_checkpoints(args.method, out_dir)
    prof = profile_model(args.method)

    # Clean up redundant nohup.out ONLY if train.log exists and is non-empty; otherwise rename nohup.out -> train.log
    nohup_p = out_dir / "nohup.out"
    train_log_p = out_dir / "train.log"
    if nohup_p.is_file():
        if train_log_p.is_file() and train_log_p.stat().st_size > 0:
            nohup_p.unlink()
        else:
            nohup_p.replace(train_log_p)

    summary = {
        "method": args.method,
        "dataset": args.dataset,
        "ratio": f"{args.ratio}%",
        "tag": args.tag,
        "training_time_sec": round(args.elapsed_sec, 2) if args.elapsed_sec is not None else None,
        "training_time_hours": round(args.elapsed_sec / 3600.0, 4) if args.elapsed_sec is not None else None,
        "peak_vram_mb": round(args.peak_vram_mb, 1) if args.peak_vram_mb is not None else None,
        **prof,
        "best_checkpoint": best_ckpt_rel,
        "best_checkpoint_mb": best_ckpt_mb,
        "pruned_checkpoints_count": n_pruned,
        "val_dice": tm.get("val_dice", best_val_from_log),
        "test_dice": tm.get("test_dice", tm.get("dice")),
        "test_iou": tm.get("test_iou", tm.get("iou")),
        "test_hd95_raw_px": tm.get("test_hd95_raw_px", tm.get("test_hd95", tm.get("hd95"))),
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[postprocess] {args.method} {args.dataset} {args.ratio}% OK -> "
          f"test_dice={summary['test_dice']:.4f}, ckpt={best_ckpt_rel} ({best_ckpt_mb}MB), "
          f"pruned={n_pruned}, params={prof['params_inference_M']}M, flops={prof['flops_inference_G']}G")


if __name__ == "__main__":
    main()