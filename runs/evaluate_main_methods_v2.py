#!/usr/bin/env python3
"""主方法（UA-MT / AD-MT / beta-FFT）统一 test 评测 v2。

相对 runs/evaluate_main_methods.py 的三处修正：
1) 数据读取改用 semi.common.PNGBaseDataSets：自动适配 BUSI-WHU 的
   images/ masks/ validation/ 与 metadata.csv 掩码映射，其余数据集仍用 img/ mask/ val/。
2) 多分支权重（AD-MT student/teacher、beta-FFT model1/model2）先在同一验证集上
   用同一 dice_iou_hd95 评分，取 val Dice 高者，再用该权重报告 test；
   测试集参与零次选择。
3) test_metrics.json 增加 val_dice / branch 字段，selection_rule 与实际执行一致。

用法:
    python runs/evaluate_main_methods_v2.py --method all
    python runs/evaluate_main_methods_v2.py --method beta-FFT --dataset BUSI --ratio 10
    python runs/evaluate_main_methods_v2.py --method UA-MT --dataset BUSI-WHU --ratio 10
"""

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

import numpy as np
import torch
from PIL import Image

from semi.common import PNGBaseDataSets, dice_iou_hd95

DATA = PROJECT / "数据集" / "当前"
SPLITS = PROJECT / "semi_supervised_splits"
PKG = {"UA-MT": "UA-MT-master", "AD-MT": "AD-MT-main", "beta-FFT": "beta-FFT-main"}
ALL_DATASETS = ["BUSI", "DDTI", "TN3K", "BUSI-WHU"]


def _load_module_by_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_model(method, device):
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


def task_dir(method, dataset, ratio):
    return (PROJECT / "对比" / PKG[method] / "result" / dataset
            / f"{ratio}pct" / "seed1337" / "seedfix-r1")


def candidate_ckpts(method, dataset, ratio):
    d = task_dir(method, dataset, ratio)
    if method == "UA-MT":
        return [("student(best_model)", d / "best_model.pth")]
    if method == "AD-MT":
        return [("student", d / "unet_best_stu_model.pth"),
                ("teacher", d / "unet_best_tea_model.pth")]
    if method == "beta-FFT":
        return [("model1", d / "model" / "unet_best_model1.pth"),
                ("model2", d / "model" / "unet_best_model2.pth")]
    raise ValueError(method)


def load_state(model, ckpt_path, device):
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if isinstance(state, dict) and any(k.startswith("module.") for k in state.keys()):
        state = {k[7:]: v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


@torch.no_grad()
def eval_split(model, dataset, split, split_dir, ratio, device, patch=256):
    cfg = {"root": str(DATA / dataset), "split_dir": str(split_dir),
           "ratio_tag": str(ratio), "dataset": dataset}
    os.environ["SEMI_CFG"] = json.dumps(cfg)
    ds = PNGBaseDataSets(base_dir=str(DATA / dataset), split=split)
    model.eval()
    rows, per_sample = [], {}
    for i in range(len(ds)):
        s = ds[i]
        img = np.asarray(s["image"], dtype=np.float32)
        gt = np.asarray(s["label"], dtype=np.uint8)
        img_r = np.array(Image.fromarray(img).resize((patch, patch), Image.BILINEAR), dtype=np.float32)
        x = torch.from_numpy(img_r).unsqueeze(0).unsqueeze(0).float().to(device)
        out = model(x)
        if isinstance(out, (tuple, list)):
            out = out[0]
        pred = torch.argmax(torch.softmax(out, dim=1), dim=1)[0].cpu().numpy().astype(np.uint8)
        if pred.shape != gt.shape:
            pred = np.asarray(Image.fromarray(pred).resize((gt.shape[1], gt.shape[0]), Image.NEAREST))
        d, iou, hd = dice_iou_hd95(pred, gt)
        rows.append((d, iou, hd))
        per_sample[ds.sample_list[i]] = {"dice": float(d), "iou": float(iou), "hd95": float(hd)}
    n = max(len(rows), 1)
    return (float(np.mean([r[0] for r in rows])) if rows else 0.0,
            float(np.mean([r[1] for r in rows])) if rows else 0.0,
            float(np.mean([r[2] for r in rows])) if rows else 0.0,
            per_sample, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["UA-MT", "AD-MT", "beta-FFT", "all"], required=True)
    ap.add_argument("--dataset", choices=ALL_DATASETS)
    ap.add_argument("--ratio", choices=["10", "20"])
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    methods = ["UA-MT", "AD-MT", "beta-FFT"] if args.method == "all" else [args.method]
    datasets = [args.dataset] if args.dataset else ALL_DATASETS
    ratios = [args.ratio] if args.ratio else ["10", "20"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = []

    for method in methods:
        for ds in datasets:
            for ratio in ratios:
                cands = [(desc, p) for desc, p in candidate_ckpts(method, ds, ratio) if p.is_file()]
                if not cands:
                    print(f"[skip] {method} {ds} {ratio}%: 无可用权重")
                    continue
                split_dir = SPLITS / ds / "seed1337"

                # --- 1) 只用验证集挑分支 ---
                val_scores = []
                for desc, path in cands:
                    model = load_state(build_model(method, device), path, device)
                    vd, vi, vh, _, nv = eval_split(model, ds, "val", split_dir, ratio, device)
                    print(f"  [val] {method} {ds} {ratio}% {desc}: dice={vd:.4f} "
                          f"iou={vi:.4f} hd95={vh:.2f} (n={nv})")
                    val_scores.append((vd, desc, path, nv))
                vd, desc, path, n_val = max(val_scores, key=lambda t: t[0])

                # --- 2) 选中的权重只在 test 上评一次 ---
                model = load_state(build_model(method, device), path, device)
                td, ti, th, per_sample, nt = eval_split(model, ds, "test", split_dir, ratio, device)

                out_dir = task_dir(method, ds, ratio)
                out_dir.mkdir(parents=True, exist_ok=True)
                old = out_dir / "test_metrics.json"
                if old.is_file():
                    legacy = out_dir / "test_metrics.legacy.json"
                    if not legacy.is_file():
                        legacy.write_bytes(old.read_bytes())
                result = {
                    "method": method,
                    "dataset": ds,
                    "ratio": f"{ratio}%",
                    "test_dice": td,
                    "test_iou": ti,
                    "test_hd95_raw_px": th,
                    "val_dice": vd,
                    "checkpoint": path.name,
                    "branch": desc,
                    "n_val": n_val,
                    "n_test": nt,
                    "selection_rule": ("branch and checkpoint selected only by validation-set Dice "
                                       "(semi.common.dice_iou_hd95); test evaluated once and never "
                                       "used for selection"),
                    "hd95_unit": "original-image pixels",
                    "per_sample": per_sample,
                }
                if not args.dry_run:
                    old.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
                print(f"[done] {method} {ds} {ratio}%: test dice={td:.4f} iou={ti:.4f} "
                      f"hd95={th:.2f} (branch={desc}, val={vd:.4f}, n_test={nt})")
                summary.append((method, ds, ratio, td, ti, th, vd, desc))

    print("\n===== 汇总 (test) =====")
    for m, d, r, td, ti, th, vd, desc in summary:
        print(f"{m:10s} {d:9s} {r:>2s}%  dice={td*100:6.2f}  iou={ti*100:6.2f}  "
              f"hd95={th:7.2f}  val={vd*100:6.2f}  [{desc}]")


if __name__ == "__main__":
    main()
