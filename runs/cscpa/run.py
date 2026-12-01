#!/usr/bin/env python3
"""CSC-PA (CVPR 2025) 启动器 —— 复用本项目的数据清单与评测口径。

官方仓库 `对比/CSC-PA/train.py` 保持原样，只在外围做四处适配：

1) 配置：加载官方 `experiments/BUSI/semi_config_aug_1_2.yaml` 后仅覆盖与本项目
   对齐必需的项目（数据路径、n_total/n_sup、输入尺寸、epochs、输出目录）。
2) 数据：官方 `data/` 下所有 data_list 都是 0 字节空文件，改用
   `tools/prepare_external_splits.py` 生成的软链目录与清单。
3) 有标注数：官方 `build_busi_semi_loader` 把 BUSI 总数 517 硬编码进
   `n_sup = 517 - n_labeled`，在 DDTI(509)/TN3K(2303) 上会截断无标注池。
   此处用 n_total 重算，不改原文件。
4) 验证：官方 validate 固定 resample 到 513×513 并用 micro-average Dice。
   改为「输入 resize 到 patch 尺寸 → 预测放大回原图 → 与原图 GT 算逐图 Dice」，
   与 MeanTeacher/BCP/ABD 的 semi/common.build_eval 完全同口径。

论文设置（CVPR 2025）：SGD lr 0.003, momentum 0.9, wd 5e-4, poly 0.9,
200 epochs（前 10 epoch 仅监督）, 输入 513×513。
单卡 24GB 放不下论文 batch8（多卡设定），实际取 batch 2，lr 保持 0.003。

用法:
    python runs/cscpa/run.py --dataset BUSI --ratio 10 --tag seedfix-r1
"""

import argparse
import copy
import json
import logging
import os
import socket
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

import yaml  # noqa: E402

from semi.repro import code_fingerprint, reproducibility_config, sha256_file  # noqa: E402

METHOD = "CSC-PA"
CODE = PROJECT / "对比" / METHOD
DATA = PROJECT / "数据集" / "当前"
SPLITS = PROJECT / "semi_supervised_splits"
RESULT = CODE / "result"
ADAPTED = CODE / "data" / "adapted"
OFFICIAL_CFG = CODE / "experiments" / "BUSI" / "semi_config_aug_1_2.yaml"

N_TOTAL = {"BUSI": 517, "DDTI": 509, "TN3K": 2303}

# 论文统一 200 epochs。TN3K 训练集是 BUSI 的 4.5 倍，200 epochs 相当于
# 10.4 万次迭代，与其余三种方法的 3 万次预算差 3 倍以上；降到 60 epochs
# 后总迭代约 3.1 万，与其他方法同一量级。
DEFAULT_EPOCHS = {"BUSI": 200, "DDTI": 200, "TN3K": 60}


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def build_config(args, n_labeled, out_dir):
    cfg = yaml.load(OFFICIAL_CFG.read_text(encoding="utf-8"), Loader=yaml.Loader)
    root = str(ADAPTED / args.dataset)

    cfg["dataset"]["train"]["data_root"] = root
    cfg["dataset"]["train"]["data_list"] = str(
        ADAPTED / args.dataset / "lists" / f"{args.ratio}pct" / "labeled.txt")
    cfg["dataset"]["train"]["batch_size"] = args.batch
    cfg["dataset"]["train"]["resize_base_size"] = [args.patch, args.patch]
    cfg["dataset"]["train"]["crop"]["size"] = [args.patch, args.patch]

    cfg["dataset"]["val"]["data_root"] = root
    cfg["dataset"]["val"]["data_list"] = str(
        ADAPTED / args.dataset / "lists" / "val.txt")
    cfg["dataset"]["val"]["batch_size"] = 1
    cfg["dataset"]["val"].pop("resize", None)   # 上游代码只用 crop，保留原尺寸由 validate 缩放

    cfg["dataset"]["n_total"] = N_TOTAL[args.dataset]
    cfg["dataset"]["n_sup"] = n_labeled
    cfg["dataset"]["workers"] = args.workers

    cfg["trainer"]["epochs"] = args.epochs
    cfg["trainer"]["sup_only_epoch"] = args.sup_only_epoch

    cfg["saver"]["snapshot_dir"] = str(out_dir / "checkpoint")
    cfg["saver"]["log_dir"] = str(out_dir)
    cfg["saver"]["pretrain"] = ""
    return cfg


def adapter_list_line(name):
    """官方 busi_dset 解析 data_list: item.split('\\t')[0].split('/')[1]。"""
    return "img/" + name


def install_patches(args, out_dir, split_dir):
    """返回 patch 后的 (train 模块, logger 路径)。"""
    import torch

    sys.path.insert(0, str(CODE))
    os.chdir(CODE)

    import csc_pa.dataset.BUS as BUSMOD
    import csc_pa.dataset.builder as BUILDER
    import csc_pa.dataset.augs_TIBA as AUG

    # --- NumPy 2.x 兼容：上游 `np_h += np.uint8(hue_factor*255)` 在 hue_factor<0
    # 时抛 OverflowError（NumPy 2.0 不再允许 uint8 标量越界）。语义不变地重写为
    # int16 加法后取模回绕。
    def img_aug_hue(img, scale=(0, 0.5)):
        import random as _random

        import numpy as _np
        from PIL import Image as _Image

        lo, hi = min(scale), max(scale)
        mag = float(hi - lo) * _random.random() + lo
        hue_factor = -mag if _np.random.random() < 0.5 else mag
        if img.mode in {"L", "1", "I", "F"}:
            return img
        h, s, val = img.convert("HSV").split()
        arr = _np.array(h, dtype=_np.int16)
        arr = (arr + int(round(hue_factor * 255))) % 256
        return _Image.merge("HSV", (_Image.fromarray(arr.astype(_np.uint8), "L"), s, val)).convert(img.mode)

    AUG.img_aug_hue = img_aug_hue

    # --- 3) n_sup 重算：让官方的 `517 - n_sup` 得到 n_total - n_labeled ---
    _orig_loader = BUSMOD.build_busi_semi_loader

    def build_busi_semi_loader(split, all_cfg, seed=0):
        cfg2 = copy.deepcopy(all_cfg)
        ds = cfg2["dataset"]
        ds["n_sup"] = 517 - (ds["n_total"] - ds["n_sup"])
        return _orig_loader(split, cfg2, seed)

    BUSMOD.build_busi_semi_loader = build_busi_semi_loader
    BUILDER.build_busi_semi_loader = build_busi_semi_loader

    _orig_get_loader = BUILDER.get_loader
    state = {"train_iters": 0}

    def get_loader(cfg, seed=0):
        # main() 在调用前设了 cudnn.benchmark=True，这里拉回确定性
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        out = _orig_get_loader(cfg, seed)
        state["train_iters"] = len(out[0])
        return out

    BUILDER.get_loader = get_loader

    import train as T

    T.get_loader = get_loader

    # --- 日志同时写入 out_dir/train.log ---
    _orig_init_log = T.init_log

    def init_log(name, level=logging.INFO):
        logger = _orig_init_log(name, level)
        if logger is None:      # 上游对重复调用返回 None
            logger = logging.getLogger(name)
        if not any(isinstance(h, logging.FileHandler) for h in logger.handlers):
            fh = logging.FileHandler(out_dir / "train.log", mode="a", encoding="utf-8")
            fh.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S"))
            logger.addHandler(fh)
        return logger

    T.init_log = init_log

    # --- 4) 统一评测口径的 validate ---
    def validate(model, data_loader, epoch, logger):
        import numpy as np
        import torch.nn.functional as F
        from semi.common import dice_iou_hd95

        model.eval()
        data_loader.sampler.set_epoch(epoch)
        dices = []
        iters_per_epoch = state["train_iters"]
        for batch in data_loader:
            _, images, labels = batch
            images = images.cuda()
            gt = labels.cpu().numpy()
            h, w = gt.shape[-2:]
            x = F.interpolate(images, (args.patch, args.patch),
                              mode="bilinear", align_corners=False)
            with torch.no_grad():
                outs = model(x, torch.tensor([]), torch.tensor([]))
            pred = F.interpolate(outs["pred"], (h, w), mode="bilinear", align_corners=True)
            pred = pred.data.max(1)[1].cpu().numpy().astype(np.uint8)
            for p, g in zip(pred, gt):
                d, _, _ = dice_iou_hd95(p, (g > 0).astype(np.uint8))
                dices.append(d)
        dice = float(np.mean(dices)) if dices else 0.0
        iou = 0.0
        logger.info("iteration {} : mean_dice : {:.6f}".format(
            (epoch + 1) * iters_per_epoch, dice))
        return dice, iou

    T.validate = validate
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="BUSI", choices=list(N_TOTAL))
    ap.add_argument("--ratio", default="10", choices=["10", "20"])
    ap.add_argument("--epochs", type=int, default=None,
                    help="默认 BUSI/DDTI=200(论文), TN3K=60(见 DEFAULT_EPOCHS)")
    ap.add_argument("--sup-only-epoch", type=int, default=10)
    # 论文 batch=8 是 8×2gpus 多卡跑出来的；单卡 24GB 在 513 输入下 batch4 即约
    # 17.6GB、batch6 OOM，故降到 batch=2（smoke 已验证可跑通），lr 保持论文 0.003
    # 不按 batch 线性缩放，以便与论文数值直接对照。
    ap.add_argument("--batch", type=int, default=2)
    # 保持论文原尺寸 513（论文原文: "cropping input images to 513×513"）。train.py
    # 中与该尺度绑定的常量（129 = ceil(513/4)、cube_size=57）由 CSC_PA_PATCH 参数化，
    # 513 时行为与上游实现完全一致。
    ap.add_argument("--patch", type=int, default=513)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--tag", default="seedfix-r1")
    args = ap.parse_args()
    if args.epochs is None:
        args.epochs = DEFAULT_EPOCHS[args.dataset]

    split_dir = SPLITS / args.dataset / f"seed{args.seed}"
    n_labeled = len([x for x in (split_dir / f"labeled_{args.ratio}.txt")
                     .read_text(encoding="utf-8").splitlines() if x])

    out_dir = RESULT / args.dataset / f"{args.ratio}pct" / f"seed{args.seed}" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = build_config(args, n_labeled, out_dir)
    if args.lr is not None:
        cfg["trainer"]["optimizer"]["kwargs"]["lr"] = args.lr
    cfg_path = out_dir / "config.yaml"
    cfg_path.write_text(yaml.dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    (out_dir / "config.json").write_text(json.dumps({
        "method": "CSC-PA", "paper": "CVPR 2025",
        "dataset": args.dataset, "ratio": f"{args.ratio}%",
        "n_labeled": n_labeled, "n_total": N_TOTAL[args.dataset],
        "batch": args.batch, "epochs": args.epochs,
        "sup_only_epoch": args.sup_only_epoch,
        "lr": cfg["trainer"]["optimizer"]["kwargs"]["lr"],
        "momentum": cfg["trainer"]["optimizer"]["kwargs"]["momentum"],
        "weight_decay": cfg["trainer"]["optimizer"]["kwargs"]["weight_decay"],
        "lr_scheduler": cfg["trainer"]["lr_scheduler"],
        "drop_percent": cfg["trainer"]["unsupervised"]["drop_percent"],
        "threshold": cfg["trainer"]["unsupervised"].get("threshold"),
        "use_cutmix": cfg["trainer"]["unsupervised"].get("use_cutmix"),
        "input": [args.patch, args.patch],
        "arch": "DeepLabV3+ (ResNet-50) + prototype attention",
        "seed": args.seed, "split_dir": str(split_dir),
        "data_root": str(ADAPTED / args.dataset),
        "notes": [
            "输入保持论文原尺寸 513（论文原文: cropping input images to 513×513）；"
            "train.py 中与 513 绑定的几何常量（label 降采样 129、cutmix cube 57）"
            "由 CSC_PA_PATCH=513 参数化，行为与上游实现完全一致",
            "batch 2 而非论文 8：论文 batch8 为 8×2gpus 多卡；单卡 24GB 在 513 下"
            "batch4 约 17.6GB、batch6 OOM，故取 batch2（smoke 已验证可跑通）",
            "学习率保持论文 0.003（未按 batch 线性缩放），以便与论文数值直接对照",
            "TN3K 用 60 epochs 而非 200：训练集 2303 张，200 epochs 约 10 万次迭代，"
            "远超其余方法 3 万次的预算；60 epochs 后总迭代约 3.1 万",
            "论文为 BUSI/UDIAT 五折交叉验证；此处用本项目 seed1337 固定划分，"
            "并以 DDTI/TN3K 作为额外泛化测试",
            "官方 data/ 下 data_list 为空文件，改用 tools/prepare_external_splits.py 生成的适配层",
            "验证集口径改为逐图 Dice（原图分辨率），与 semi/common.dice_iou_hd95 一致",
            "train.py 的 all_idx 由 int(h*w/cube^2) 改为 (h//cube)*(w//cube)，"
            "修正 cube 不整除边长时的越界（513/57 整除时两者等价）",
            "augs_TIBA.img_aug_hue 重写以兼容 NumPy 2.x 的 uint8 溢出检查",
        ],
        "reproducibility": reproducibility_config(args.seed),
        "code_fingerprint": code_fingerprint([
            Path(__file__).resolve(), CODE / "train.py", PROJECT / "semi" / "common.py"]),
        "artificial_cfg_sha256": sha256_file(cfg_path),
        "subset_split_info_sha256": sha256_file(split_dir / "split_info.json"),
    }, indent=2), encoding="utf-8")

    # 单进程 DDP
    os.environ["CSC_PA_PATCH"] = str(args.patch)
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(free_port())
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "1"
    os.environ["LOCAL_RANK"] = "0"

    T = install_patches(args, out_dir, split_dir)
    sys.argv = ["run.py", "--config", str(cfg_path), "--save_dir", str(out_dir),
                "--seed", str(args.seed), "--local_rank", "0"]

    logger = T.init_log("global", logging.INFO)
    logger.info("CSC-PA dataset={} ratio={} labeled={} batch={} epochs={} patch={}".format(
        args.dataset, args.ratio, n_labeled, args.batch, args.epochs, args.patch))
    T.main()
    logger.info("training finished")


if __name__ == "__main__":
    main()
