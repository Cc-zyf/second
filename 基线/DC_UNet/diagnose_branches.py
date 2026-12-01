#!/usr/bin/env python3
"""Read-only validation complementarity analyzer for DC_UNet checkpoints."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage

SANDBOX_DIR = Path(__file__).resolve().parent
CODE_DIR = SANDBOX_DIR / "code"
PROJECT = SANDBOX_DIR.parents[1]
DATA = PROJECT / "数据集" / "当前"
SPLITS = PROJECT / "semi_supervised_splits"

sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(CODE_DIR))

from networks.unet import UNet_2d
from semi.common import dice_iou_hd95


@torch.no_grad()
def analyze(args):
    device = torch.device(args.device)
    split_dir = SPLITS / args.dataset / f"seed{args.seed}"
    val_list = [x for x in (split_dir / "val.txt").read_text(encoding="utf-8").splitlines() if x]
    src_dir = DATA / args.dataset / "val"
    is_buswhu = (args.dataset == "BUSI-WHU") or (src_dir / "metadata.csv").is_file()
    mask_map = {}
    if is_buswhu:
        with (src_dir / "metadata.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                mask_map[Path(row["image_file_name"]).name] = Path(row["mask_file_name"]).name

    img_dir = src_dir / ("images" if is_buswhu else "img")
    mask_dir = src_dir / ("masks" if is_buswhu else "mask")

    net = UNet_2d(
        in_chns=1, class_num=2,
        fusion_mode=args.fusion_mode, context_dropout=args.context_dropout,
    ).to(device)
    raw_sd = torch.load(str(args.ckpt), map_location=device, weights_only=False)
    sd = raw_sd["net"] if isinstance(raw_sd, dict) and "net" in raw_sd else raw_sd
    net.load_state_dict(sd)
    net.eval()

    dice_d, dice_c, dice_avg, dice_fuse = [], [], [], []
    regions = ("all", "lesion", "boundary_5px", "near_bg_5_25px")
    counts = {
        r: {
            "px": 0, "dis": 0, "d_ok_c_bad": 0, "c_ok_d_bad": 0,
            "avg_ok_on_dis": 0, "fuse_ok_on_dis": 0,
            "both_wrong_on_agree": 0, "agree_px": 0, "fuse_wrong_on_dis": 0,
        }
        for r in regions
    }

    for name in val_list:
        img = Image.open(img_dir / name).convert("L")
        mask_name = mask_map.get(name, name) if is_buswhu else name
        mask = Image.open(mask_dir / mask_name).convert("L")
        gt_256 = (np.array(mask.resize((256, 256), Image.NEAREST)) >= 128)

        img_r = np.array(img.resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
        x = torch.from_numpy(img_r).unsqueeze(0).unsqueeze(0).float().to(device)
        z_fuse, z_d, z_c, _ = net(x, return_aux=True)
        z_avg = 0.5 * (z_d + z_c)

        pred_d = (torch.argmax(z_d, dim=1)[0].cpu().numpy() == 1)
        pred_c = (torch.argmax(z_c, dim=1)[0].cpu().numpy() == 1)
        pred_avg = (torch.argmax(z_avg, dim=1)[0].cpu().numpy() == 1)
        pred_fuse = (torch.argmax(z_fuse, dim=1)[0].cpu().numpy() == 1)

        gt_orig = (np.array(mask) >= 128).astype(np.uint8)

        def _orig_dice(p256):
            p = p256.astype(np.uint8)
            if p.shape != gt_orig.shape:
                p = np.asarray(Image.fromarray(p).resize((gt_orig.shape[1], gt_orig.shape[0]), Image.NEAREST), dtype=np.uint8)
            return dice_iou_hd95(p, gt_orig)[0]

        dice_d.append(_orig_dice(pred_d))
        dice_c.append(_orig_dice(pred_c))
        dice_avg.append(_orig_dice(pred_avg))
        dice_fuse.append(_orig_dice(pred_fuse))

        if gt_256.any():
            dt_out = ndimage.distance_transform_edt(~gt_256)
            dt_in = ndimage.distance_transform_edt(gt_256)
            boundary_5 = (gt_256 & (dt_in <= 5.0)) | ((~gt_256) & (dt_out <= 5.0))
            near_bg = (~gt_256) & (dt_out > 5.0) & (dt_out <= 25.0)
        else:
            boundary_5 = np.zeros_like(gt_256, dtype=bool)
            near_bg = np.zeros_like(gt_256, dtype=bool)

        rmasks = {
            "all": np.ones_like(gt_256, dtype=bool),
            "lesion": gt_256,
            "boundary_5px": boundary_5,
            "near_bg_5_25px": near_bg,
        }

        dis = (pred_d != pred_c)
        d_ok = (pred_d == gt_256)
        c_ok = (pred_c == gt_256)
        avg_ok = (pred_avg == gt_256)
        fuse_ok = (pred_fuse == gt_256)

        for r, rm in rmasks.items():
            px = int(rm.sum())
            if px == 0:
                continue
            rm_dis = rm & dis
            rm_ag = rm & (~dis)
            st = counts[r]
            st["px"] += px
            st["dis"] += int(rm_dis.sum())
            st["d_ok_c_bad"] += int((rm_dis & d_ok & (~c_ok)).sum())
            st["c_ok_d_bad"] += int((rm_dis & c_ok & (~d_ok)).sum())
            st["avg_ok_on_dis"] += int((rm_dis & avg_ok).sum())
            st["fuse_ok_on_dis"] += int((rm_dis & fuse_ok).sum())
            st["fuse_wrong_on_dis"] += int((rm_dis & (~fuse_ok)).sum())
            st["agree_px"] += int(rm_ag.sum())
            st["both_wrong_on_agree"] += int((rm_ag & (~d_ok)).sum())

    region_stats = {}
    for r, st in counts.items():
        dis_n = max(1, st["dis"])
        ag_n = max(1, st["agree_px"])
        px_n = max(1, st["px"])
        region_stats[r] = {
            "pixels": st["px"],
            "disagree_pct": round(st["dis"] * 100.0 / px_n, 3),
            "one_right_d_pct": round(st["d_ok_c_bad"] * 100.0 / dis_n, 2),
            "one_right_c_pct": round(st["c_ok_d_bad"] * 100.0 / dis_n, 2),
            "avg_acc_on_dis_pct": round(st["avg_ok_on_dis"] * 100.0 / dis_n, 2),
            "fuse_acc_on_dis_pct": round(st["fuse_ok_on_dis"] * 100.0 / dis_n, 2),
            "error_rate_on_agree_pct": round(st["both_wrong_on_agree"] * 100.0 / ag_n, 3),
            "error_rate_on_disagree_pct": round(st["fuse_wrong_on_dis"] * 100.0 / dis_n, 2),
        }

    out = {
        "dataset": args.dataset,
        "ckpt": str(args.ckpt),
        "fusion_mode": args.fusion_mode,
        "n_val": len(val_list),
        "val_dice_pct": {
            "path_d": round(float(np.mean(dice_d)) * 100.0, 3),
            "path_c": round(float(np.mean(dice_c)) * 100.0, 3),
            "fixed_avg": round(float(np.mean(dice_avg)) * 100.0, 3),
            "gated_fuse": round(float(np.mean(dice_fuse)) * 100.0, 3),
            "delta_fuse_vs_avg": round((float(np.mean(dice_fuse)) - float(np.mean(dice_avg))) * 100.0, 3),
        },
        "regions": region_stats,
    }
    txt = json.dumps(out, indent=2, ensure_ascii=False)
    print(txt)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(txt + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["BUSI", "DDTI", "TN3K", "BUSI-WHU"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--fusion_mode", default="gated", choices=["fixed_avg", "gated"])
    ap.add_argument("--context_dropout", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--out_json", default=None)
    args = ap.parse_args()
    analyze(args)


if __name__ == "__main__":
    main()
