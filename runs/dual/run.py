#!/usr/bin/env python3
"""BCP / ABD 启动器（两阶段：预训练 10k 用有标注数据 → 自训练 30k）。

不改动对比方法仓库的训练逻辑，只做 4 处替换：
1) `dataloaders.dataset.BaseDataSets` → 本项目 PNG 清单版本
2) `patients_to_slices` → 返回清单里的有标注数量（保证 labeled_idxs 精确对应 labeled_*.txt）
3) `dice_loss` → DiceLoss(n_classes=2)（仓库模块级硬编码为 ACDC 的 4 类，二分类会形状不匹配）
4) `test_single_volume` → 2D Dice/HD95（原版按 ACDC 3D 体积评测）
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Must be set before importing torch through semi.common.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from semi.common import PNGBaseDataSets, build_eval  # noqa: E402
from semi.repro import (code_fingerprint, install_deterministic_dataloader,
                        reproducibility_config, set_seed, sha256_file)  # noqa: E402

CODE = {"BCP": PROJECT / "对比" / "BCP" / "code",
        "ABD": PROJECT / "对比" / "ABD" / "code"}
MODULE = {"BCP": "ACDC_BCP_train", "ABD": "train_ACDC_BCP"}
DATA = PROJECT / "数据集" / "当前"
SPLITS = PROJECT / "semi_supervised_splits"
RESULT = {"BCP": PROJECT / "对比" / "BCP" / "result",
          "ABD": PROJECT / "对比" / "ABD" / "result"}


def set_seed(seed):
    """仓库把播种写在 __main__ 里，被启动器绕过；此处显式补齐。"""
    import random
    import numpy as np
    import torch
    import torch.backends.cudnn as cudnn
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.benchmark = False
    cudnn.deterministic = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=["BCP", "ABD"])
    ap.add_argument("--dataset", default="BUSI")
    ap.add_argument("--ratio", default="10", choices=["10", "20"])
    ap.add_argument("--pre_iters", type=int, default=10000, help="论文设置 10k")
    ap.add_argument("--iters", type=int, default=30000, help="论文设置 30k")
    ap.add_argument("--batch", type=int, default=24, help="论文设置 24")
    ap.add_argument("--labeled_bs", type=int, default=12, help="论文设置 12")
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--tag", default="r1")
    ap.add_argument("--disable_abd_consistency_ramp", action="store_true")
    args = ap.parse_args()

    set_seed(args.seed)
    set_seed(args.seed)

    split_dir = SPLITS / args.dataset / f"seed{args.seed}"
    n_labeled = len([x for x in (split_dir / f"labeled_{args.ratio}.txt").read_text(encoding="utf-8").splitlines() if x])

    out_dir = RESULT[args.method] / args.dataset / f"{args.ratio}pct" / f"seed{args.seed}" / args.tag
    pre_dir, self_dir = out_dir / "pre_train", out_dir / "self_train"
    for d in (pre_dir, self_dir):
        d.mkdir(parents=True, exist_ok=True)

    os.environ["SEMI_CFG"] = json.dumps({
        "root": str(DATA / args.dataset),
        "split_dir": str(split_dir),
        "ratio_tag": args.ratio,
        "dataset": args.dataset,
    })

    code_dir = CODE[args.method]
    sys.path.insert(0, str(code_dir))
    os.chdir(code_dir)

    import dataloaders.dataset as D
    D.BaseDataSets = PNGBaseDataSets

    sys.argv = ["x",
                "--root_path", str(DATA / args.dataset),
                "--exp", f"{args.method}_{args.dataset}",
                "--model", "unet",
                "--pre_iterations", str(args.pre_iters),
                "--max_iterations", str(args.iters),
                "--batch_size", str(args.batch),
                "--labeled_bs", str(args.labeled_bs),
                "--base_lr", str(args.lr),
                "--num_classes", "2",
                "--labelnum", str(n_labeled),
                "--seed", str(args.seed),
                "--gpu", "0"]
    if args.method == "ABD":
        sys.argv += ["--use_consistency_ramp", "0" if args.disable_abd_consistency_ramp else "1"]
    T = __import__(MODULE[args.method])

    install_deterministic_dataloader(T, args.seed)

    from utils import losses
    T.dice_loss = losses.DiceLoss(n_classes=2)
    T.patients_to_slices = lambda root, n: n_labeled
    ev = build_eval((256, 256))
    if args.method == "BCP":
        T.val_2d.test_single_volume = ev
    else:
        T.test_single_volume = ev

    logging.basicConfig(filename=str(out_dir / "train.log"), level=logging.INFO,
                        format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(f"{args.method} dataset={args.dataset} ratio={args.ratio} labeled={n_labeled} "
                 f"batch={args.batch} pre={args.pre_iters} self={args.iters}")
    logging.info(str(vars(T.args)))

    launcher_path = Path(__file__).resolve()
    source_path = code_dir / (MODULE[args.method] + ".py")
    (out_dir / "config.json").write_text(json.dumps({
        "method": args.method, "dataset": args.dataset, "ratio": f"{args.ratio}%",
        "n_labeled": n_labeled, "batch": args.batch, "labeled_bs": args.labeled_bs,
        "pre_iters": args.pre_iters, "self_iters": args.iters,
        "lr": args.lr, "seed": args.seed, "split_dir": str(split_dir),
        "input": [256, 256], "arch": "2×UNet_2d (BCP_net, 1ch)",
        "abd_consistency_ramp": (args.method == "ABD" and not args.disable_abd_consistency_ramp),
        "reproducibility": reproducibility_config(args.seed),
        "code_fingerprint": code_fingerprint([launcher_path, source_path, PROJECT / "semi" / "common.py", PROJECT / "semi" / "repro.py"]),
        "outer_split_manifest_sha256": sha256_file(PROJECT / "SPLIT_MANIFEST.json"),
        "subset_split_info_sha256": sha256_file(split_dir / "split_info.json"),
    }, indent=2), encoding="utf-8")

    T.pre_snapshot_path = str(pre_dir)   # 仓库里是 __main__ 的全局变量, pre_train 内部会引用
    T.pre_train(T.args, str(pre_dir))
    ckpt = pre_dir / "unet_best_model.pth"
    if not ckpt.is_file():
        raise FileNotFoundError(f"预训练未保存最优权重（前 {args.pre_iters} 次迭代验证集 Dice 始终为 0）: {ckpt}")
    logging.info("pre-training finished, start self-training")
    T.self_train(T.args, str(pre_dir), str(self_dir))
    logging.info("all finished")


if __name__ == "__main__":
    main()
