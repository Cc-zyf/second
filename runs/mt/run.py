#!/usr/bin/env python3
"""MeanTeacher (SSL4MIS 官方实现) 启动器 —— BUSI / DDTI / TN3K。

只替换三处，不改动原仓库训练循环、损失、EMA、采样器：
1) `dataloaders.dataset.BaseDataSets` → semi.common.PNGBaseDataSets（读本项目清单）
2) `patients_to_slices` → 返回有标注样本数（使 labeled_idxs=range(0,N) 精确等于 labeled_*.txt）
3) `test_single_volume` → semi.common.build_eval 的 2D Dice/HD95
另外把 `networks.net_factory` 换成最小实现（原模块顶部 import 了未安装的 efficientnet_pytorch）。

论文设置：30k iterations, batch 24 (labeled 12 + unlabeled 12), 256×256, SGD lr 0.01,
EMA 0.99, consistency 0.1, rampup 200 iterations。
"""

import argparse
import json
import logging
import os
import sys
import types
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

CODE = PROJECT / "对比" / "MeanTeacher_SSL4MIS" / "code"
DATA = PROJECT / "数据集" / "当前"
SPLITS = PROJECT / "semi_supervised_splits"
RESULT = PROJECT / "对比" / "MeanTeacher_SSL4MIS" / "result"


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


def install_patches():
    sys.path.insert(0, str(CODE))
    os.chdir(CODE)

    import dataloaders.dataset as D
    D.BaseDataSets = PNGBaseDataSets

    from networks.unet import UNet
    stub = types.ModuleType("networks.net_factory")

    def net_factory(net_type="unet", in_chns=1, class_num=2, ema=False, **kw):
        net = UNet(in_chns=in_chns, class_num=class_num).cuda()
        if ema:
            for p in net.parameters():
                p.detach_()
        return net

    stub.net_factory = net_factory
    sys.modules["networks.net_factory"] = stub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="BUSI")
    ap.add_argument("--ratio", default="10", choices=["10", "20"])
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--labeled_bs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--tag", default="r1")
    args = ap.parse_args()

    set_seed(args.seed)
    set_seed(args.seed)

    split_dir = SPLITS / args.dataset / f"seed{args.seed}"
    n_labeled = len([x for x in (split_dir / f"labeled_{args.ratio}.txt").read_text(encoding="utf-8").splitlines() if x])

    out_dir = RESULT / args.dataset / f"{args.ratio}pct" / f"seed{args.seed}" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    os.environ["SEMI_CFG"] = json.dumps({
        "root": str(DATA / args.dataset),
        "split_dir": str(split_dir),
        "ratio_tag": args.ratio,
        "dataset": args.dataset,
    })

    install_patches()
    sys.argv = ["x",
                "--root_path", str(DATA / args.dataset),
                "--exp", f"MT_{args.dataset}_{args.ratio}",
                "--model", "unet",
                "--max_iterations", str(args.iters),
                "--batch_size", str(args.batch),
                "--labeled_bs", str(args.labeled_bs),
                "--base_lr", str(args.lr),
                "--num_classes", "2",
                "--labeled_num", str(n_labeled),
                "--seed", str(args.seed)]
    import train_mean_teacher_2D as T

    install_deterministic_dataloader(T, args.seed)

    T.patients_to_slices = lambda root, n: n_labeled
    T.test_single_volume = build_eval((256, 256))

    logging.basicConfig(filename=str(out_dir / "train.log"), level=logging.INFO,
                        format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(f"MeanTeacher dataset={args.dataset} ratio={args.ratio} labeled={n_labeled} "
                 f"batch={args.batch} iters={args.iters}")
    logging.info(str(vars(T.args)))

    launcher_path = Path(__file__).resolve()
    source_path = CODE / "train_mean_teacher_2D.py"
    (out_dir / "config.json").write_text(json.dumps({
        "method": "MeanTeacher", "dataset": args.dataset, "ratio": f"{args.ratio}%",
        "n_labeled": n_labeled, "batch": args.batch, "labeled_bs": args.labeled_bs,
        "iters": args.iters, "lr": args.lr, "seed": args.seed, "split_dir": str(split_dir),
        "input": [256, 256], "arch": "UNet(in_chns=1, class_num=2)",
        "reproducibility": reproducibility_config(args.seed),
        "code_fingerprint": code_fingerprint([launcher_path, source_path, PROJECT / "semi" / "common.py", PROJECT / "semi" / "repro.py"]),
        "outer_split_manifest_sha256": sha256_file(PROJECT / "SPLIT_MANIFEST.json"),
        "subset_split_info_sha256": sha256_file(split_dir / "split_info.json"),
    }, indent=2), encoding="utf-8")

    T.train(T.args, str(out_dir))
    logging.info("training finished")


if __name__ == "__main__":
    main()
