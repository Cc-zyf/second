#!/usr/bin/env python3
"""为 CSC-PA 与 RA-BUSSeg（DeepLabV3+/ResNet50）补跑 test 集评测。

两个方法均未在训练结束时跑测试集，只有验证集 dice。本脚本加载 ckpt_best.pth
在 test 集上逐图评测，输出与 URPC/MC-Net 一致的 test_metrics.json。

用法:
  python runs/evaluate_deeplab_methods.py --method CSC-PA --dataset BUSI --ratio 10
  python runs/evaluate_deeplab_methods.py --method all
"""

import argparse
import copy
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

from semi.common import dice_iou_hd95


def load_cscpa_model(ckpt_path, cfg_path, device):
    CODE = PROJECT / "对比" / "CSC-PA"
    sys.path.insert(0, str(CODE))
    os.chdir(CODE)
    from csc_pa.models.model_helper import ModelBuilder
    cfg = yaml.load(Path(cfg_path).read_text(encoding="utf-8"), Loader=yaml.Loader)
    cfg["net"]["sync_bn"] = False
    model = ModelBuilder(cfg["net"]).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model_state"]
    if any(k.startswith("module.") for k in state.keys()):
        state = {k[7:]: v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


def load_rabusseg_model(ckpt_path, cfg_path, device):
    CODE = PROJECT / "对比" / "RA-BUSSeg"
    sys.path.insert(0, str(CODE))
    os.chdir(CODE)
    from rabusseg.models.model_helper import ModelBuilder
    cfg = yaml.load(Path(cfg_path).read_text(encoding="utf-8"), Loader=yaml.Loader)
    cfg["net"]["sync_bn"] = False
    model = ModelBuilder(cfg["net"]).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt["model_state"]
    if any(k.startswith("module.") for k in state.keys()):
        state = {k[7:]: v for k, v in state.items()}
    model.load_state_dict(state, strict=False)
    model.eval()
    return model


@torch.no_grad()
def evaluate_cscpa(model, split_dir, root, device):
    test_list = [x for x in (split_dir / "test.txt").read_text(encoding="utf-8").splitlines() if x]
    src = root / "test"
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    rows = []
    for name in test_list:
        img = Image.open(src / "img" / name).convert("RGB")
        mask = Image.open(src / "mask" / name).convert("L")
        gt = (np.array(mask) >= 128).astype(np.uint8)
        h, w = gt.shape
        x = np.array(img.resize((513, 513), Image.BILINEAR), dtype=np.float32).transpose(2, 0, 1) / 255.0
        x = (x - mean) / std
        x = torch.from_numpy(x).unsqueeze(0).float().to(device)
        outs = model(x, torch.tensor([]), torch.tensor([]))
        pred = F.interpolate(outs["pred"], (h, w), mode="bilinear", align_corners=True)
        pred = pred.data.max(1)[1][0].cpu().numpy().astype(np.uint8)
        rows.append(dice_iou_hd95(pred, gt))
    return tuple(float(np.mean([r[i] for r in rows])) for i in range(3))


@torch.no_grad()
def evaluate_rabusseg(model, split_dir, root, device):
    test_list = [x for x in (split_dir / "test.txt").read_text(encoding="utf-8").splitlines() if x]
    src = root / "test"
    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32).reshape(3, 1, 1)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32).reshape(3, 1, 1)
    rows = []
    for name in test_list:
        img = Image.open(src / "img" / name).convert("RGB")
        mask = Image.open(src / "mask" / name).convert("L")
        gt = (np.array(mask) >= 128).astype(np.uint8)
        h, w = gt.shape
        x = np.array(img.resize((512, 512), Image.BILINEAR), dtype=np.float32).transpose(2, 0, 1)
        x = (x - mean) / std
        x = torch.from_numpy(x).unsqueeze(0).float().to(device)
        outs = model(x)
        pred = F.interpolate(outs["pred"], (h, w), mode="bilinear", align_corners=True)
        pred = pred.data.max(1)[1][0].cpu().numpy().astype(np.uint8)
        rows.append(dice_iou_hd95(pred, gt))
    return tuple(float(np.mean([r[i] for r in rows])) for i in range(3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["CSC-PA", "RA-BUSSeg", "all"], required=True)
    parser.add_argument("--dataset", choices=["BUSI", "DDTI", "TN3K"])
    parser.add_argument("--ratio", choices=["10", "20"])
    args = parser.parse_args()

    methods = ["CSC-PA", "RA-BUSSeg"] if args.method == "all" else [args.method]
    datasets = [args.dataset] if args.dataset else ["BUSI", "DDTI", "TN3K"]
    ratios = [args.ratio] if args.ratio else ["10", "20"]

    device = torch.device("cuda")
    DATA = PROJECT / "数据集" / "当前"
    SPLITS = PROJECT / "semi_supervised_splits"

    for method in methods:
        pkg = method
        result_root = PROJECT / "对比" / pkg / "result"
        for ds in datasets:
            for ratio in ratios:
                out_dir = result_root / ds / f"{ratio}pct" / "seed1337" / "seedfix-r1"
                ckpt_path = out_dir / "ckpt_best.pth"
                if not ckpt_path.is_file():
                    print(f"[skip] {method} {ds} {ratio}% 权重不存在")
                    continue
                if (out_dir / "test_metrics.json").is_file():
                    print(f"[skip] {method} {ds} {ratio}% 已有 test_metrics.json")
                    continue
                cfg_path = out_dir / "config.yaml"
                if not cfg_path.is_file():
                    # CSC-PA 的 config.yaml 在 result 目录；RA-BUSSeg 用官方 config
                    if method == "RA-BUSSeg":
                        cfg_path = PROJECT / "对比" / "RA-BUSSeg" / "experiments" / "busi" / "1_2" / "config.yaml"
                    else:
                        cfg_path = PROJECT / "对比" / "CSC-PA" / "experiments" / "BUSI" / "semi_config_aug_1_2.yaml"
                try:
                    if method == "CSC-PA":
                        model = load_cscpa_model(ckpt_path, cfg_path, device)
                        d, iou, hd = evaluate_cscpa(model, SPLITS / ds / "seed1337", DATA / ds, device)
                    else:
                        model = load_rabusseg_model(ckpt_path, cfg_path, device)
                        d, iou, hd = evaluate_rabusseg(model, SPLITS / ds / "seed1337", DATA / ds, device)
                except Exception as e:
                    print(f"[error] {method} {ds} {ratio}%: {e}")
                    continue
                result = {
                    "method": method, "dataset": ds, "ratio": f"{ratio}%",
                    "test_dice": d, "test_iou": iou, "test_hd95_raw_px": hd,
                    "selection_rule": "checkpoint selected only by validation Dice; test never selects",
                    "checkpoint": "ckpt_best.pth",
                }
                (out_dir / "test_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
                print(f"[done] {method} {ds} {ratio}%: dice={d:.6f} iou={iou:.6f} hd95={hd:.2f}")


if __name__ == "__main__":
    main()
