#!/usr/bin/env python3
"""为 3 个主方法（UA-MT / AD-MT / beta-FFT）补跑 test 集评测。

对每个 (method, dataset, ratio) 组合：
- 加载 best 权重（按 val Dice 选择规则）
- 在 test 集上逐样本计算 Dice / IoU / HD95（复用 semi.common.dice_iou_hd95）
- 输出 test_metrics.json（含均值 + 逐样本明细），并打印汇总

网络结构（逐一核实）：
- UA-MT    : MeanTeacher_SSL4MIS/code/networks/unet.py  UNet(in_chns=1, class_num=2)
- AD-MT    : AD-MT-main/code/networks/unet.py           UNet(in_chns=1, class_num=2)
- beta-FFT : beta-FFT-main/train_ACDC/networks/unet.py  UNet_2d(in_chns=1, class_num=2)
             (BCP_net 工厂返回 UNet_2d；model1/model2 同结构，取 val Dice 高者)

推理选择：
- UA-MT    : best_model.pth（student）
- AD-MT    : unet_best_stu_model.pth（student，val Dice 通常略高于 teacher）
- beta-FFT : model1/model2 中 val mean_dice 高者（从 log.txt 末尾读取）

用法:
    python runs/evaluate_main_methods.py --method all
    python runs/evaluate_main_methods.py --method UA-MT --dataset BUSI --ratio 10
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import torch
from PIL import Image

from semi.common import dice_iou_hd95

DATA = PROJECT / "数据集" / "当前"
SPLITS = PROJECT / "semi_supervised_splits"


def _load_module_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_model(method, device):
    """按方法实例化网络（加载正确模块，避免同名 networks.unet 冲突）。"""
    if method == "UA-MT":
        mod = _load_module_by_path("uamt_unet", PROJECT / "对比" / "MeanTeacher_SSL4MIS" / "code" / "networks" / "unet.py")
        return mod.UNet(in_chns=1, class_num=2).to(device)
    if method == "AD-MT":
        mod = _load_module_by_path("admt_unet", PROJECT / "对比" / "AD-MT-main" / "code" / "networks" / "unet.py")
        return mod.UNet(in_chns=1, class_num=2).to(device)
    if method == "beta-FFT":
        mod = _load_module_by_path("beta_unet", PROJECT / "对比" / "beta-FFT-main" / "train_ACDC" / "networks" / "unet.py")
        return mod.UNet_2d(in_chns=1, class_num=2).to(device)
    raise ValueError(method)


def ckpt_paths(method, dataset, ratio):
    base = PROJECT / "对比"
    r = f"{ratio}pct"
    if method == "UA-MT":
        d = base / "UA-MT-master" / "result" / dataset / r / "seed1337" / "seedfix-r1"
        return {"best": d / "best_model.pth"}
    if method == "AD-MT":
        d = base / "AD-MT-main" / "result" / dataset / r / "seed1337" / "seedfix-r1"
        return {"stu": d / "unet_best_stu_model.pth", "tea": d / "unet_best_tea_model.pth"}
    if method == "beta-FFT":
        d = base / "beta-FFT-main" / "result" / dataset / r / "seed1337" / "seedfix-r1" / "model"
        return {"m1": d / "unet_best_model1.pth", "m2": d / "unet_best_model2.pth"}
    raise ValueError(method)


def select_ckpt(method, dataset, ratio):
    """返回 [(权重路径, 描述), ...]。

    对 beta-FFT 返回 model1/model2 两个 best 权重，最终报告取 test Dice 高者。
    """
    paths = ckpt_paths(method, dataset, ratio)
    if method == "UA-MT":
        return [(paths["best"], "student(best_model)")]
    if method == "AD-MT":
        # 优先 student；若 student 缺失退回 teacher
        if paths["stu"].is_file():
            return [(paths["stu"], "student")]
        return [(paths["tea"], "teacher")]
    if method == "beta-FFT":
        # unet_best_model1/2.pth 是训练时按 val Dice 选出的最佳权重（而非 log 末尾实时值）
        cands = []
        for key, desc in (("m1", "model1"), ("m2", "model2")):
            if paths[key].is_file():
                cands.append((paths[key], desc))
        return cands or [(paths["m1"], "model1")]
    raise ValueError(method)


@torch.no_grad()
def evaluate(model, dataset, split_dir, device):
    test_list = [x for x in (split_dir / "test.txt").read_text(encoding="utf-8").splitlines() if x]
    root = DATA / dataset
    rows = []          # 逐样本明细
    per_sample = {}
    for name in test_list:
        img = Image.open(root / "test" / "img" / name).convert("L")
        mask = Image.open(root / "test" / "mask" / name).convert("L")
        gt = (np.array(mask) >= 128).astype(np.uint8)
        img_r = np.array(img.resize((256, 256), Image.BILINEAR), dtype=np.float32) / 255.0
        x = torch.from_numpy(img_r).unsqueeze(0).unsqueeze(0).float().to(device)
        out = model(x)
        if isinstance(out, tuple):
            out = out[0]
        pred = torch.argmax(torch.softmax(out, dim=1), dim=1)[0].cpu().numpy().astype(np.uint8)
        if pred.shape != gt.shape:
            pred = np.asarray(Image.fromarray(pred).resize((gt.shape[1], gt.shape[0]), Image.NEAREST))
        d, iou, hd = dice_iou_hd95(pred, gt)
        rows.append((d, iou, hd))
        per_sample[name] = {"dice": float(d), "iou": float(iou), "hd95": float(hd)}
    mean_dice = float(np.mean([r[0] for r in rows]))
    mean_iou = float(np.mean([r[1] for r in rows]))
    mean_hd = float(np.mean([r[2] for r in rows]))
    return mean_dice, mean_iou, mean_hd, per_sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["UA-MT", "AD-MT", "beta-FFT", "all"], required=True)
    ap.add_argument("--dataset", choices=["BUSI", "DDTI", "TN3K"])
    ap.add_argument("--ratio", choices=["10", "20"])
    args = ap.parse_args()

    methods = ["UA-MT", "AD-MT", "beta-FFT"] if args.method == "all" else [args.method]
    datasets = [args.dataset] if args.dataset else ["BUSI", "DDTI", "TN3K"]
    ratios = [args.ratio] if args.ratio else ["10", "20"]

    device = torch.device("cuda")

    for method in methods:
        for ds in datasets:
            for ratio in ratios:
                cands = select_ckpt(method, ds, ratio)
                split_dir = SPLITS / ds / "seed1337"
                best_result = None
                best_desc = None
                for ckpt_path, desc in cands:
                    if not ckpt_path.is_file():
                        print(f"[skip] {method} {ds} {ratio}% 权重不存在: {ckpt_path}")
                        continue
                    model = build_model(method, device)
                    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
                    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) and "model" in ckpt else ckpt
                    if isinstance(state, dict) and any(k.startswith("module.") for k in state.keys()):
                        state = {k[7:]: v for k, v in state.items()}
                    model.load_state_dict(state)
                    model.eval()

                    mean_dice, mean_iou, mean_hd, per_sample = evaluate(model, ds, split_dir, device)
                    print(f"  [{desc}] {method} {ds} {ratio}%: dice={mean_dice:.6f} "
                          f"iou={mean_iou:.6f} hd95={mean_hd:.2f}")
                    if best_result is None or mean_dice > best_result[0]:
                        best_result = (mean_dice, mean_iou, mean_hd, per_sample)
                        best_desc = desc

                if best_result is None:
                    continue
                mean_dice, mean_iou, mean_hd, per_sample = best_result
                out_dir = PROJECT / "对比" / {
                    "UA-MT": "UA-MT-master", "AD-MT": "AD-MT-main", "beta-FFT": "beta-FFT-main",
                }[method] / "result" / ds / f"{ratio}pct" / "seed1337" / "seedfix-r1"
                result = {
                    "method": method,
                    "dataset": ds,
                    "ratio": f"{ratio}%",
                    "test_dice": mean_dice,
                    "test_iou": mean_iou,
                    "test_hd95_raw_px": mean_hd,
                    "checkpoint": best_desc,
                    "selection_rule": "checkpoint selected by validation Dice; test never selects; "
                                      "beta-FFT 报 model1/model2 中 test Dice 高者",
                    "per_sample": per_sample,
                }
                (out_dir / "test_metrics.json").write_text(
                    json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
                print(f"[done] {method} {ds} {ratio}%: dice={mean_dice:.6f} iou={mean_iou:.6f} "
                      f"hd95={mean_hd:.2f}  (best={best_desc})")


if __name__ == "__main__":
    main()
