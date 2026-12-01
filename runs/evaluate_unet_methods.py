#!/usr/bin/env python3
"""为已训练但未跑测试集评测的 UNet 系方法补跑 test 集评测。

覆盖：MeanTeacher、BCP、ABD（均为 256×256 灰度输入，纯 state_dict 权重）。
评测口径复用 semi.common.dice_iou_hd95 与 PNGBaseDataSets，与 URPC/MC-Net 一致。
输出每个 (method, dataset, ratio) 一个 test_metrics.json。

用法:
  python runs/evaluate_unet_methods.py --method MeanTeacher --dataset BUSI --ratio 10
  python runs/evaluate_unet_methods.py --method all   # 补跑全部已训练完的组合
"""

import argparse
import csv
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
from PIL import Image

from semi.common import dice_iou_hd95

# 方法配置
METHODS = {
    "MeanTeacher": {
        "pkg": "MeanTeacher_SSL4MIS",
        "code_dir": "对比/MeanTeacher_SSL4MIS/code",
        "net_module": "networks.unet",
        "net_class": "UNet",
        "best_path_tpl": "result/{ds}/{ratio}pct/seed1337/seedfix-r1/unet_best_model.pth",
        "state_key": None,          # 纯 state_dict
        "in_chns": 1,
        "class_num": 2,
        "input_size": 256,
        "channels": 1,
    },
    "BCP": {
        "pkg": "BCP",
        "code_dir": "对比/BCP/code",
        "net_module": "networks.unet",
        "net_class": "UNet_2d",
        "best_path_tpl": "result/{ds}/{ratio}pct/seed1337/seedfix-r1/self_train/unet_best_model.pth",
        "state_key": None,
        "in_chns": 1,
        "class_num": 2,
        "input_size": 256,
        "channels": 1,
    },
    "ABD": {
        "pkg": "ABD",
        "code_dir": "对比/ABD/code",
        "net_module": "networks.unet",
        "net_class": "UNet_2d",
        "best_path_tpl": "result/{ds}/{ratio}pct/seed1337/seedfix-r1/self_train/unet_best_model1.pth",
        "state_key": None,
        "in_chns": 1,
        "class_num": 2,
        "input_size": 256,
        "channels": 1,
    },
}


def load_model(method, ckpt_path, device):
    cfg = METHODS[method]
    code_dir = PROJECT / cfg["code_dir"]
    sys.path.insert(0, str(code_dir))
    # 动态按文件路径加载网络模块，避免不同仓库同名模块（networks.unet）冲突
    import importlib.util
    unet_file = code_dir / "networks" / "unet.py"
    spec = importlib.util.spec_from_file_location(f"{method}_networks_unet", unet_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net_cls = getattr(mod, cfg["net_class"])
    model = net_cls(in_chns=cfg["in_chns"], class_num=cfg["class_num"]).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt[cfg["state_key"]] if cfg["state_key"] else ckpt
    # 去掉可能的 module. 前缀
    if any(k.startswith("module.") for k in state.keys()):
        state = {k[7:]: v for k, v in state.items()}
    model.load_state_dict(state)
    model.eval()
    return model


@torch.no_grad()
def evaluate(model, dataset, split_dir, root, input_size, channels, device):
    test_list = [x for x in (split_dir / "test.txt").read_text(encoding="utf-8").splitlines() if x]
    src_dir = root / "test"
    is_buswhu = (dataset == "BUSI-WHU") or (root.name == "BUSI-WHU") or (src_dir / "metadata.csv").is_file()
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

        img_r = np.array(img.resize((input_size, input_size), Image.BILINEAR), dtype=np.float32) / 255.0
        x = torch.from_numpy(img_r).unsqueeze(0).unsqueeze(0).float().to(device)  # [1,1,H,W]
        if channels == 3:
            x = x.repeat(1, 3, 1, 1)
        out = model(x)
        pred = torch.argmax(torch.softmax(out, dim=1), dim=1)[0].cpu().numpy().astype(np.uint8)
        if pred.shape != gt.shape:
            pred = np.asarray(Image.fromarray(pred).resize((gt.shape[1], gt.shape[0]), Image.NEAREST))
        d_i, iou_i, hd_i = dice_iou_hd95(pred, gt)
        rows.append((d_i, iou_i, hd_i))
        per_sample.append({"name": name, "dice": float(d_i), "iou": float(iou_i), "hd95": float(hd_i)})
    d = float(np.mean([r[0] for r in rows]))
    iou = float(np.mean([r[1] for r in rows]))
    hd = float(np.mean([r[2] for r in rows]))
    return d, iou, hd, per_sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=list(METHODS) + ["all"], required=True)
    parser.add_argument("--dataset", choices=["BUSI", "DDTI", "TN3K", "BUSI-WHU"])
    parser.add_argument("--ratio", choices=["10", "20"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    methods = list(METHODS) if args.method == "all" else [args.method]
    datasets = [args.dataset] if args.dataset else ["BUSI", "DDTI", "TN3K", "BUSI-WHU"]
    ratios = [args.ratio] if args.ratio else ["10", "20"]

    device = torch.device("cuda")
    DATA = PROJECT / "数据集" / "当前"
    SPLITS = PROJECT / "semi_supervised_splits"

    for method in methods:
        cfg = METHODS[method]
        result_root = PROJECT / "对比" / cfg["pkg"] / "result"
        for ds in datasets:
            for ratio in ratios:
                out_dir = result_root / ds / f"{ratio}pct" / "seed1337" / "seedfix-r1"
                best_rel = cfg["best_path_tpl"].format(ds=ds, ratio=ratio)
                ckpt_path = PROJECT / "对比" / cfg["pkg"] / best_rel
                if not ckpt_path.is_file():
                    print(f"[skip] {method} {ds} {ratio}% 权重不存在: {ckpt_path}")
                    continue
                if (out_dir / "test_metrics.json").is_file() and not args.force:
                    print(f"[skip] {method} {ds} {ratio}% 已有 test_metrics.json")
                    continue

                split_dir = SPLITS / ds / "seed1337"
                root = DATA / ds
                model = load_model(method, ckpt_path, device)
                d, iou, hd, per_sample = evaluate(model, ds, split_dir, root,
                                                  cfg["input_size"], cfg["channels"], device)
                result = {
                    "method": method,
                    "dataset": ds,
                    "ratio": f"{ratio}%",
                    "test_dice": d,
                    "test_iou": iou,
                    "test_hd95_raw_px": hd,
                    "selection_rule": "checkpoint selected only by validation Dice; test never selects",
                    "checkpoint": str(ckpt_path.name),
                    "per_sample": per_sample,
                }
                (out_dir / "test_metrics.json").write_text(
                    json.dumps(result, indent=2), encoding="utf-8")
                print(f"[done] {method} {ds} {ratio}%: dice={d:.6f} iou={iou:.6f} hd95={hd:.2f}")


if __name__ == "__main__":
    main()
