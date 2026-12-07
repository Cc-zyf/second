#!/usr/bin/env python3
"""5-minute 3-in-1 Read-Only Diagnostic on existing only_DualStrong student_best checkpoints.

Strictly uses ONLY train/val splits (ZERO test-set access):
  1. CondBN Diagnosis: measure shallow BN running stats vs clean/appearance/structural batch stats,
     then recalibrate BN on clean train_all images (weights & dropout frozen) and re-eval val.
  2. Equiv_Teacher Potential + Threshold Sweep: compare orig vs 0.5*(orig + hflip) under raw BN
     and recalibrated BN, plus global probability threshold sweep (0.30..0.70) on val.
  3. ErrRect_Head Error Forensics: measure real FN/FP pixel ratios, empty-prediction counts,
     under-seg vs over-seg breakdown on BOTH seen labeled_<ratio> and unseen val sets.
"""

import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "基线/only_DualStrong/code"))

from semi.common import dice_iou_hd95  # noqa: E402
from networks.unet import UNet_2d  # noqa: E402
from networks.modules_dual_strong import HeterogeneousDualStrongPerturb  # noqa: E402


def resolve_split_paths(dataset: str, split: str, data_root: Path):
    is_buswhu = (dataset == "BUSI-WHU") or (data_root / "validation").is_dir()
    src = "validation" if (is_buswhu and split == "val") else ("train" if split == "train" else "val")
    base = data_root / src
    img_dir = base / ("images" if is_buswhu else "img")
    mask_dir = base / ("masks" if is_buswhu else "mask")
    mask_map = {}
    meta = base / "metadata.csv"
    if is_buswhu and meta.is_file():
        with meta.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                mask_map[Path(row["image_file_name"]).name] = Path(row["mask_file_name"]).name
    return img_dir, mask_dir, mask_map


def load_image_tensor(img_path: Path, size=(256, 256)) -> torch.Tensor:
    img = Image.open(img_path).convert("L")
    arr = np.array(img.resize(size, Image.BILINEAR), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0).unsqueeze(0)


def load_gt_mask(mask_path: Path) -> np.ndarray:
    arr = np.array(Image.open(mask_path).convert("L"))
    return (arr >= 128).astype(np.uint8)


def pixel_stats(pred: np.ndarray, gt: np.ndarray):
    pred_b = pred.astype(bool)
    gt_b = gt.astype(bool)
    tp = int(np.logical_and(pred_b, gt_b).sum())
    fp = int(np.logical_and(pred_b, ~gt_b).sum())
    fn = int(np.logical_and(~pred_b, gt_b).sum())
    gt_px = int(gt_b.sum())
    pred_px = int(pred_b.sum())
    prec = (1.0 if gt_px == 0 else 0.0) if pred_px == 0 else tp / float(pred_px)
    rec = (1.0 if pred_px == 0 else 0.0) if gt_px == 0 else tp / float(gt_px)
    return tp, fp, fn, gt_px, pred_px, prec, rec


@torch.no_grad()
def eval_split(model, perturb, dataset: str, ratio: str, split_file: str, split_kind: str,
               device: torch.device, hflip: bool = False, thresholds=(0.50,)):
    data_root = PROJECT / "数据集/当前" / dataset
    split_dir = PROJECT / "semi_supervised_splits" / dataset / "seed1337"
    names = [x.strip() for x in (split_dir / split_file).read_text(encoding="utf-8").splitlines() if x.strip()]
    img_dir, mask_dir, mask_map = resolve_split_paths(dataset, split_kind, data_root)

    model.eval()
    by_thr = {thr: [] for thr in thresholds}
    for name in names:
        x = load_image_tensor(img_dir / name).to(device)
        gt = load_gt_mask(mask_dir / mask_map.get(name, name))

        p = F.softmax(model(x), dim=1)[:, 1:2]
        if hflip:
            x_f = torch.flip(x, dims=[-1])
            p_f = torch.flip(F.softmax(model(x_f), dim=1)[:, 1:2], dims=[-1])
            p = 0.5 * (p + p_f)
        p_np = p[0, 0].cpu().numpy()
        if p_np.shape != gt.shape:
            p_res = np.array(Image.fromarray(p_np.astype(np.float32)).resize((gt.shape[1], gt.shape[0]), Image.BILINEAR))
        else:
            p_res = p_np

        for thr in thresholds:
            pred = (p_res >= thr).astype(np.uint8)
            if abs(thr - 0.50) < 1e-6:
                d, iou, hd = dice_iou_hd95(pred, gt)
            else:
                pred_b = pred.astype(bool)
                gt_b = gt.astype(bool)
                s = pred_b.sum() + gt_b.sum()
                inter = np.logical_and(pred_b, gt_b).sum()
                u = np.logical_or(pred_b, gt_b).sum()
                d = 1.0 if s == 0 else (2.0 * inter / s)
                iou = 1.0 if u == 0 else (inter / u)
                hd = 0.0
            tp, fp, fn, gt_px, pred_px, prec, rec = pixel_stats(pred, gt)
            by_thr[thr].append({
                "dice": float(d), "iou": float(iou), "hd95": float(hd),
                "tp": tp, "fp": fp, "fn": fn, "gt_px": gt_px, "pred_px": pred_px,
                "prec": float(prec), "rec": float(rec),
                "empty_pred": int(pred_px == 0 and gt_px > 0),
                "underseg": int(rec < 0.7 and prec >= 0.7),
                "overseg": int(prec < 0.7 and rec >= 0.7),
            })

    summary = {}
    for thr, rows in by_thr.items():
        tot_gt = max(1, sum(r["gt_px"] for r in rows))
        summary[thr] = {
            "n": len(rows),
            "dice_pct": round(float(np.mean([r["dice"] for r in rows])) * 100.0, 2),
            "prec_pct": round(float(np.mean([r["prec"] for r in rows])) * 100.0, 2),
            "rec_pct": round(float(np.mean([r["rec"] for r in rows])) * 100.0, 2),
            "hd95": round(float(np.mean([r["hd95"] for r in rows])), 2),
            "empty_preds": sum(r["empty_pred"] for r in rows),
            "fn_ratio_pct": round(sum(r["fn"] for r in rows) * 100.0 / tot_gt, 2),
            "fp_ratio_pct": round(sum(r["fp"] for r in rows) * 100.0 / tot_gt, 2),
            "n_underseg": sum(r["underseg"] for r in rows),
            "n_overseg": sum(r["overseg"] for r in rows),
            "n_dice_lt_90": sum(1 for r in rows if r["dice"] < 0.90),
            "n_dice_lt_95": sum(1 for r in rows if r["dice"] < 0.95),
        }
    return summary


@torch.no_grad()
def measure_shallow_bn_drift(model, perturb, dataset: str, device: torch.device):
    data_root = PROJECT / "数据集/当前" / dataset
    split_dir = PROJECT / "semi_supervised_splits" / dataset / "seed1337"
    names = [x.strip() for x in (split_dir / "train_all.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    img_dir, _, _ = resolve_split_paths(dataset, "train", data_root)

    first_conv = model.encoder.in_conv.conv_conv[0]
    first_bn = model.encoder.in_conv.conv_conv[1]
    saved_mean = first_bn.running_mean.detach().clone()
    saved_std = torch.sqrt(first_bn.running_var.detach().clamp_min(1e-6))

    batches = []
    for i in range(0, min(len(names), 256), 16):
        batches.append(torch.cat([load_image_tensor(img_dir / nm) for nm in names[i:i + 16]], dim=0).to(device))

    model.eval()
    stats = {}
    for mode in ("clean", "appearance", "structural"):
        s_sum = torch.zeros_like(saved_mean)
        s_sq = torch.zeros_like(saved_mean)
        n_elem = 0
        for b in batches:
            if mode == "clean":
                v = b
            elif mode == "appearance":
                v = perturb.view_appearance(b)
            else:
                v = perturb.view_structural(b)
            feats = first_conv(v)
            s_sum += feats.sum(dim=(0, 2, 3))
            s_sq += (feats * feats).sum(dim=(0, 2, 3))
            n_elem += feats.shape[0] * feats.shape[2] * feats.shape[3]
        b_mean = s_sum / max(1, n_elem)
        b_var = torch.clamp(s_sq / max(1, n_elem) - b_mean * b_mean, min=0.0)
        b_std = torch.sqrt(b_var)
        stats[mode] = {
            "mean_l1_vs_saved": round(float((b_mean - saved_mean).abs().mean().item()), 4),
            "std_l1_vs_saved": round(float((b_std - saved_std).abs().mean().item()), 4),
        }
    return stats


@torch.no_grad()
def recalibrate_bn_clean(model, dataset: str, device: torch.device):
    cal = copy.deepcopy(model).to(device)
    cal.eval()
    for m in cal.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.reset_running_stats()
            m.momentum = None
            m.train()

    data_root = PROJECT / "数据集/当前" / dataset
    split_dir = PROJECT / "semi_supervised_splits" / dataset / "seed1337"
    names = [x.strip() for x in (split_dir / "train_all.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    img_dir, _, _ = resolve_split_paths(dataset, "train", data_root)
    for i in range(0, len(names), 16):
        xb = torch.cat([load_image_tensor(img_dir / nm) for nm in names[i:i + 16]], dim=0).to(device)
        _ = cal(xb)

    cal.eval()
    return cal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default="BUSI:10,DDTI:10,TN3K:10,BUSI:20,DDTI:20")
    ap.add_argument("--method", default="only_DualStrong")
    ap.add_argument("--tag", default="seedfix-r1")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    perturb = HeterogeneousDualStrongPerturb().to(device)
    thrs = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)

    results = []
    md_lines = [
        f"# 5 分钟三合一只读诊断报告（基于 `{args.method}` 已有 `student_best` 权重）",
        "",
        "> 严格零测试集访问：所有评测仅在 `val.txt` 与已见 `labeled_<ratio>.txt` 上进行；BN 重校准仅使用无标签清洗后的 `train_all.txt` 原图。",
        "",
        "| Cell | raw_BN Val (Dice/Prec/Rec/HD95/Empty) | clean_BN Val (ΔDice) | Equiv_hflip raw_BN (ΔDice) | Equiv_hflip clean_BN (ΔDice) | Best_Thr sweep (thr→Dice) | Seen Train FN/FP% | Val FN/FP% (under/over) |",
        "|---|---|---|---|---|---|---|---|",
    ]

    for spec in [s.strip() for s in args.cells.split(",") if s.strip()]:
        ds, ratio = spec.split(":")
        ckpt = PROJECT / "基线" / args.method / "result" / ds / f"{ratio}pct" / "seed1337" / args.tag / "self_train/unet_best_model.pth"
        if not ckpt.is_file():
            drv_ckpt = Path("/content/drive/MyDrive/BCP_second/results_backup/基线") / args.method / "result" / ds / f"{ratio}pct" / "seed1337" / args.tag / "self_train/unet_best_model.pth"
            if drv_ckpt.is_file():
                ckpt = drv_ckpt
        if not ckpt.is_file():
            print(f"[SKIP] Missing checkpoint: {ckpt}")
            continue

        net = UNet_2d(in_chns=1, class_num=2).to(device)
        raw_sd = torch.load(str(ckpt), map_location=device, weights_only=False)
        sd = raw_sd["net"] if isinstance(raw_sd, dict) and "net" in raw_sd else raw_sd
        net.load_state_dict(sd)

        drift = measure_shallow_bn_drift(net, perturb, ds, device)
        val_raw_sweep = eval_split(net, perturb, ds, ratio, "val.txt", "val", device, hflip=False, thresholds=thrs)
        val_raw = val_raw_sweep[0.50]
        best_thr = max(val_raw_sweep.items(), key=lambda kv: kv[1]["dice_pct"])

        val_eq_raw = eval_split(net, perturb, ds, ratio, "val.txt", "val", device, hflip=True, thresholds=(0.50,))[0.50]

        cal_net = recalibrate_bn_clean(net, ds, device)
        val_clean = eval_split(cal_net, perturb, ds, ratio, "val.txt", "val", device, hflip=False, thresholds=(0.50,))[0.50]
        val_eq_clean = eval_split(cal_net, perturb, ds, ratio, "val.txt", "val", device, hflip=True, thresholds=(0.50,))[0.50]

        train_seen = eval_split(net, perturb, ds, ratio, f"labeled_{ratio}.txt", "train", device, hflip=False, thresholds=(0.50,))[0.50]

        d_clean = round(val_clean["dice_pct"] - val_raw["dice_pct"], 2)
        d_eq_raw = round(val_eq_raw["dice_pct"] - val_raw["dice_pct"], 2)
        d_eq_clean = round(val_eq_clean["dice_pct"] - val_raw["dice_pct"], 2)

        rec = {
            "dataset": ds, "ratio": ratio, "ckpt_type": "student_best",
            "shallow_bn_drift": drift,
            "val_raw": val_raw,
            "val_clean_bn": val_clean,
            "val_equiv_raw": val_eq_raw,
            "val_equiv_clean_bn": val_eq_clean,
            "best_thr": {"thr": best_thr[0], **best_thr[1]},
            "thr_sweep": {str(k): v for k, v in val_raw_sweep.items()},
            "seen_train_labeled": train_seen,
        }
        results.append(rec)

        row_str = (
            f"| `{ds} {ratio}%` | "
            f"{val_raw['dice_pct']:.2f} / {val_raw['prec_pct']:.1f} / {val_raw['rec_pct']:.1f} / {val_raw['hd95']:.1f} / {val_raw['empty_preds']} | "
            f"{val_clean['dice_pct']:.2f} ({d_clean:+.2f}%) | "
            f"{val_eq_raw['dice_pct']:.2f} ({d_eq_raw:+.2f}%) | "
            f"{val_eq_clean['dice_pct']:.2f} ({d_eq_clean:+.2f}%) | "
            f"{best_thr[0]:.2f}→{best_thr[1]['dice_pct']:.2f} ({best_thr[1]['dice_pct']-val_raw['dice_pct']:+.2f}%) | "
            f"Dice={train_seen['dice_pct']:.1f}% FN={train_seen['fn_ratio_pct']:.1f}% FP={train_seen['fp_ratio_pct']:.1f}% (<0.9:{train_seen['n_dice_lt_90']}/{train_seen['n']}) | "
            f"FN={val_raw['fn_ratio_pct']:.1f}% FP={val_raw['fp_ratio_pct']:.1f}% ({val_raw['n_underseg']}/{val_raw['n_overseg']}) |"
        )
        md_lines.append(row_str)
        print(f"[DIAG] {ds} {ratio}%: raw={val_raw['dice_pct']:.2f}% | cleanBN={val_clean['dice_pct']:.2f}% ({d_clean:+.2f}%) | eqRaw={val_eq_raw['dice_pct']:.2f}% ({d_eq_raw:+.2f}%) | bestThr={best_thr[0]:.2f}->{best_thr[1]['dice_pct']:.2f}% | drift(clean vs app/str)={drift}", flush=True)

    diag_dir = PROJECT / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    json_str = json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    (diag_dir / "diag_dualstrong_10pct.json").write_text(json_str, encoding="utf-8")
    md_text = "\n".join(md_lines) + "\n"
    (diag_dir / "diag_dualstrong_10pct.md").write_text(md_text, encoding="utf-8")
    drv_diag = Path("/content/drive/MyDrive/BCP_second/diagnostics")
    if Path("/content/drive/MyDrive").is_dir():
        drv_diag.mkdir(parents=True, exist_ok=True)
        (drv_diag / "diag_dualstrong_10pct.json").write_text(json_str, encoding="utf-8")
        (drv_diag / "diag_dualstrong_10pct.md").write_text(md_text, encoding="utf-8")
    print("\n" + md_text)


if __name__ == "__main__":
    main()
