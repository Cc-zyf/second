#!/usr/bin/env python3
"""Validation-only Semantic vs Geometric (SDM) Conflict Forensics."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))


def resolve_val_paths(dataset: str, data_root: Path):
    is_buswhu = (dataset == "BUSI-WHU") or (data_root / "validation").is_dir()
    src = "validation" if is_buswhu else "val"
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


def dice_np(pred_b: np.ndarray, gt_b: np.ndarray) -> float:
    s = pred_b.sum() + gt_b.sum()
    return 1.0 if s == 0 else float(2.0 * np.logical_and(pred_b, gt_b).sum() / s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="combo_SDM_Rect", choices=["combo_SDM_AuxOnly", "combo_SDM_Rect"])
    ap.add_argument("--cells", default="BUSI:10,DDTI:10,TN3K:10")
    ap.add_argument("--beta", type=float, default=0.35)
    ap.add_argument("--steepness", type=float, default=10.0)
    ap.add_argument("--tag", default="seedfix-r1")
    args = ap.parse_args()

    sys.path.insert(0, str(PROJECT / "基线" / args.method / "code"))
    from networks.unet import UNet_2d
    from networks.modules_sdm import rectify_teacher_probs

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = []
    md_lines = [
        f"# SDM 语义-几何冲突诊断报告 (`{args.method}`, Val Split Only)",
        "",
        "| Cell | P_sem Val Dice | P_geo Val Dice | P_rect Val Dice (Δ) | SetA 漏分冲突 (真病灶补回率 TP/N) | SetB 多分冲突 (误分收回准确率 TN/N) |",
        "|---|---:|---:|---:|---|---|",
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
        net.load_state_dict(raw_sd["net"] if isinstance(raw_sd, dict) and "net" in raw_sd else raw_sd)
        net.eval()

        split_dir = PROJECT / "semi_supervised_splits" / ds / "seed1337"
        names = [x.strip() for x in (split_dir / "val.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
        img_dir, mask_dir, mask_map = resolve_val_paths(ds, PROJECT / "数据集/当前" / ds)

        d_sem, d_geo, d_rect = [], [], []
        set_a_tot = set_a_gt_pos = set_a_flip = set_a_flip_tp = 0
        set_b_tot = set_b_gt_neg = set_b_flip = set_b_flip_tn = 0

        with torch.no_grad():
            for nm in names:
                arr = np.array(Image.open(img_dir / nm).convert("L").resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
                x = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
                gt = (np.array(Image.open(mask_dir / mask_map.get(nm, nm)).convert("L")) >= 128)

                logits, sdm = net(x, return_sdm=True)
                p_rect, _ = rectify_teacher_probs(logits, sdm, beta=args.beta, steepness=args.steepness)
                ps = F.softmax(logits, dim=1)[0, 1].cpu().numpy()
                dg = sdm[0, 0].cpu().numpy()
                pr = p_rect[0].cpu().numpy()

                if ps.shape != gt.shape:
                    hw = (gt.shape[1], gt.shape[0])
                    ps = np.array(Image.fromarray(ps).resize(hw, Image.BILINEAR))
                    dg = np.array(Image.fromarray(dg).resize(hw, Image.BILINEAR))
                    pr = np.array(Image.fromarray(pr).resize(hw, Image.BILINEAR))

                hs, hg, hr = ps >= 0.5, dg > 0.0, pr >= 0.5
                d_sem.append(dice_np(hs, gt))
                d_geo.append(dice_np(hg, gt))
                d_rect.append(dice_np(hr, gt))

                set_a = (~hs) & (dg > 0.0)
                set_a_tot += int(set_a.sum())
                set_a_gt_pos += int((set_a & gt).sum())
                flip_a = set_a & hr
                set_a_flip += int(flip_a.sum())
                set_a_flip_tp += int((flip_a & gt).sum())

                set_b = hs & (dg < 0.0)
                set_b_tot += int(set_b.sum())
                set_b_gt_neg += int((set_b & (~gt)).sum())
                flip_b = set_b & (~hr)
                set_b_flip += int(flip_b.sum())
                set_b_flip_tn += int((flip_b & (~gt)).sum())

        ms, mg, mr = np.mean(d_sem) * 100, np.mean(d_geo) * 100, np.mean(d_rect) * 100
        a_prec = set_a_gt_pos * 100.0 / max(1, set_a_tot)
        a_f_prec = set_a_flip_tp * 100.0 / max(1, set_a_flip)
        b_prec = set_b_gt_neg * 100.0 / max(1, set_b_tot)
        b_f_prec = set_b_flip_tn * 100.0 / max(1, set_b_flip)
        results.append({
            "dataset": ds, "ratio": ratio,
            "val_dice_sem": round(ms, 2), "val_dice_geo": round(mg, 2), "val_dice_rect": round(mr, 2),
            "set_a_px": set_a_tot, "set_a_true_fg_pct": round(a_prec, 1), "set_a_flip_px": set_a_flip, "set_a_flip_true_fg_pct": round(a_f_prec, 1),
            "set_b_px": set_b_tot, "set_b_true_bg_pct": round(b_prec, 1), "set_b_flip_px": set_b_flip, "set_b_flip_true_bg_pct": round(b_f_prec, 1),
        })
        md_lines.append(
            f"| `{ds} {ratio}%` | {ms:.2f}% | {mg:.2f}% | {mr:.2f}% ({mr - ms:+.2f}%) | "
            f"冲突{set_a_tot}px (真病灶{a_prec:.1f}%, 翻转{set_a_flip}px/真{a_f_prec:.1f}%) | "
            f"冲突{set_b_tot}px (真背景{b_prec:.1f}%, 翻转{set_b_flip}px/真{b_f_prec:.1f}%) |"
        )

    diag_dir = PROJECT / "diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)
    json_str = json.dumps(results, indent=2, ensure_ascii=False) + "\n"
    md_text = "\n".join(md_lines) + "\n"
    (diag_dir / f"diag_sdm_conflict_{args.method}.json").write_text(json_str, encoding="utf-8")
    (diag_dir / f"diag_sdm_conflict_{args.method}.md").write_text(md_text, encoding="utf-8")
    drv_diag = Path("/content/drive/MyDrive/BCP_second/diagnostics")
    if Path("/content/drive/MyDrive").is_dir():
        drv_diag.mkdir(parents=True, exist_ok=True)
        (drv_diag / f"diag_sdm_conflict_{args.method}.json").write_text(json_str, encoding="utf-8")
        (drv_diag / f"diag_sdm_conflict_{args.method}.md").write_text(md_text, encoding="utf-8")
    print(md_text)


if __name__ == "__main__":
    main()
