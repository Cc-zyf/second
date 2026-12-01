#!/usr/bin/env python3
"""RA-BUSSeg (ICCV 2025) 启动器 —— 三数据集 × 10%/20% 半监督分割。

重要说明：官方仓库 `对比/RA-BUSSeg/` **只发布了模型、数据集与损失模块，
没有 train.py**（README 仅一句话，config 里引用的 trainer/saver/criterion
来自其内部框架）。本文件按论文 Eq.(10) 重建训练循环：

    L = Ls + λu·Lu + λ1·LARP + λ2·LCRA          (λu = λ1 = λ2 = 1)

其中
  Ls   : 有标注 CE（ohem, ignore 255）
  Lu   : EMA teacher 的弱视图伪标签（conf ≥ 0.95）监督学生强视图
  LARP : ARP 模块输出 corr_out 与同一伪标签的 CE（相邻关系传播）
  LCRA : CRA 模块的跨层关系对齐损失（loss_helper.compute_rank_loss_landmark）

除 train.py 缺失外，模型（`ModelBuilder`）、损失（`loss_helper`）、增强
（`augmentation`）与优化器/调度（`lr_helper`）全部直接调用上游实现。

论文设置（ICCV 2025）：SGD lr 0.003, momentum 0.9, wd 5e-4, poly 0.9,
200 epochs（前 10 epoch 仅监督）, batch 2, 512×512, EMA 0.99。
输入 512×512、batch 2、lr 0.003 均保持论文原值。

用法:
    python runs/rabusseg/run.py --dataset BUSI --ratio 10 --tag seedfix-r1
"""

import argparse
import copy
import json
import logging
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

# 上游 augmentation.py 用 collections.Iterable（Python 3.10 起移除），补别名
import collections  # noqa: E402
import collections.abc  # noqa: E402

for _n in ("Iterable", "Mapping", "Sequence", "Callable"):
    if not hasattr(collections, _n):
        setattr(collections, _n, getattr(collections.abc, _n))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

from semi.common import dice_iou_hd95  # noqa: E402
from semi.repro import code_fingerprint, sha256_file  # noqa: E402

METHOD = "RA-BUSSeg"
CODE = PROJECT / "对比" / METHOD
SPLITS = PROJECT / "semi_supervised_splits"
RESULT = CODE / "result"
ADAPTED = CODE / "data" / "adapted"
OFFICIAL_CFG = CODE / "experiments" / "busi" / "1_2" / "config.yaml"

N_TOTAL = {"BUSI": 517, "DDTI": 509, "TN3K": 2303}
# 同 CSC-PA：TN3K 训练集大 4.5 倍，200 epochs 约 10 万次迭代，降到 60 epochs
DEFAULT_EPOCHS = {"BUSI": 200, "DDTI": 200, "TN3K": 60}
CONF_THRESH = 0.95
EMA_DECAY = 0.99


class AdaptedSet(Dataset):
    """读 tools/prepare_external_splits.py 生成的 image/ + label/ 软链目录。"""

    def __init__(self, root, list_path, transform, labeled=True):
        self.root = Path(root)
        self.names = [x.strip() for x in Path(list_path).read_text(encoding="utf-8").splitlines() if x.strip()]
        self.transform = transform
        self.labeled = labeled

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        name = self.names[idx]
        image = np.asarray(Image.open(self.root / "image" / name).convert("RGB"), dtype=np.float32)
        if self.labeled:
            label = np.asarray(Image.open(self.root / "label" / name).convert("L"), dtype=np.int32)
            label[label != 0] = 1
        else:
            label = np.zeros(image.shape[:2], dtype=np.int32)
        image, label = self.transform(image, label)
        return image[0], label[0, 0].long(), name


def build_transform(cfg, train=True):
    from rabusseg.dataset import augmentation as A

    ops = [A.ToTensor(), A.Normalize(mean=cfg["mean"], std=cfg["std"])]
    if train:
        ops.append(A.RandResize(cfg["rand_resize"]))
        if cfg.get("flip", False):
            ops.append(A.RandomHorizontalFlip())
        ops.append(A.Crop(cfg["crop"]["size"], crop_type=cfg["crop"]["type"]))
    else:
        ops.append(A.Resize(cfg["resize"]))
    return A.Compose(ops)


def ema_update(teacher, student, decay):
    with torch.no_grad():
        for t, s in zip(teacher.parameters(), student.parameters()):
            t.mul_(decay).add_(s.detach(), alpha=1 - decay)
        for t, s in zip(teacher.buffers(), student.buffers()):
            t.copy_(s.detach())


def build_loaders(cfg, epoch_batch):
    ds_l = AdaptedSet(ADAPTED / cfg["dataset_name"], cfg["labeled_list"], build_transform(cfg), True)
    ds_u = AdaptedSet(ADAPTED / cfg["dataset_name"], cfg["unlabeled_list"], build_transform(cfg), False)
    # 有标注过采样到与无标注等量（上游 bus.py 的同款做法）
    ratio = max(1, int(np.ceil(len(ds_u) / max(1, len(ds_l)))))
    idx = list(range(len(ds_l))) * ratio
    ds_l.names = [ds_l.names[i] for i in idx]

    loader_l = DataLoader(ds_l, batch_size=epoch_batch, shuffle=True, drop_last=True, num_workers=2)
    loader_u = DataLoader(ds_u, batch_size=epoch_batch, shuffle=True, drop_last=True, num_workers=2)
    return loader_l, loader_u


def evaluate(model, cfg, logger, epoch, iters_per_epoch, patch):
    model.eval()
    ds = AdaptedSet(ADAPTED / cfg["dataset_name"], cfg["val_list"], build_transform(cfg, train=False), True)
    loader = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2)
    dices = []
    for image, label, _ in loader:
        gt = label[0].numpy().astype(np.uint8)
        h, w = gt.shape
        x = F.interpolate(image.cuda(), (patch, patch), mode="bilinear", align_corners=False)
        with torch.no_grad():
            outs = model(x)
        pred = F.interpolate(outs["pred"], (h, w), mode="bilinear", align_corners=True)
        pred = pred.data.max(1)[1][0].cpu().numpy().astype(np.uint8)
        d, _, _ = dice_iou_hd95(pred, gt)
        dices.append(d)
    dice = float(np.mean(dices)) if dices else 0.0
    logger.info("iteration {} : mean_dice : {:.6f}".format((epoch + 1) * iters_per_epoch, dice))
    model.train()
    return dice


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="BUSI", choices=list(N_TOTAL))
    ap.add_argument("--ratio", default="10", choices=["10", "20"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--sup-only-epoch", type=int, default=10)
    # 论文 batch=2（单卡 3090），输入 512×512（论文原文: "unify the image
    # resolution to 512×512"），均保持论文原值。
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--patch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--tag", default="seedfix-r1")
    args = ap.parse_args()
    if args.epochs is None:
        args.epochs = DEFAULT_EPOCHS[args.dataset]

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    sys.path.insert(0, str(CODE))
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("rabusseg")
    logger.setLevel(logging.INFO)

    split_dir = SPLITS / args.dataset / f"seed{args.seed}"
    n_labeled = len([x for x in (split_dir / f"labeled_{args.ratio}.txt")
                     .read_text(encoding="utf-8").splitlines() if x])
    out_dir = RESULT / args.dataset / f"{args.ratio}pct" / f"seed{args.seed}" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    fh = logging.FileHandler(out_dir / "train.log", mode="a", encoding="utf-8")
    fh.setFormatter(logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S"))
    logger.addHandler(fh)
    logger.addHandler(logging.StreamHandler(sys.stdout))

    cfg = yaml.load(OFFICIAL_CFG.read_text(encoding="utf-8"), Loader=yaml.Loader)
    cfg["dataset_name"] = args.dataset
    # get_criterion 需要 cfg["dataset"]["ignore_label"]；其余数据相关键提到顶层
    cfg["dataset"] = {"type": "bus_semi", "ignore_label": 255,
                      "n_total": N_TOTAL[args.dataset], "n_sup": n_labeled}
    cfg["labeled_list"] = str(ADAPTED / args.dataset / "lists" / f"{args.ratio}pct" / "labeled.txt")
    cfg["unlabeled_list"] = str(ADAPTED / args.dataset / "lists" / f"{args.ratio}pct" / "unlabeled.txt")
    cfg["val_list"] = str(ADAPTED / args.dataset / "lists" / "val.txt")
    cfg["test_list"] = str(ADAPTED / args.dataset / "lists" / "test.txt")
    cfg["rand_resize"] = [0.5, 2.0]
    cfg["flip"] = True
    cfg["crop"] = {"type": "rand", "size": [args.patch, args.patch]}
    cfg["resize"] = [args.patch, args.patch]
    cfg["mean"] = [123.675, 116.28, 103.53]
    cfg["std"] = [58.395, 57.12, 57.375]
    cfg["ignore_label"] = 255
    if args.lr is not None:
        cfg["trainer"]["optimizer"]["kwargs"]["lr"] = args.lr
    cfg["trainer"]["epochs"] = args.epochs
    cfg["trainer"]["sup_only_epoch"] = args.sup_only_epoch
    cfg["net"]["sync_bn"] = False          # 单卡不需要 SyncBN

    from rabusseg.models.model_helper import ModelBuilder
    from rabusseg.utils.loss_helper import (compute_rank_loss_landmark, get_criterion)
    from rabusseg.utils.lr_helper import get_optimizer, get_scheduler

    model = ModelBuilder(cfg["net"]).cuda()
    teacher = copy.deepcopy(model).cuda()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # AMP 混合精度（本项目适配：单卡 512 输入下加速训练）
    scaler = torch.cuda.amp.GradScaler()

    criterion = get_criterion(cfg)
    params = [{"params": model.encoder.parameters()}] + \
             [{"params": model.decoder.parameters()}] + \
             ([{"params": model.auxor.parameters()}] if getattr(model, "_use_auxloss", False) else [])
    cfg_optim = cfg["trainer"]["optimizer"]
    base_lr = cfg_optim["kwargs"]["lr"]
    for g in params:
        g["lr"] = base_lr
    optimizer = get_optimizer(params, cfg_optim)

    loader_l, loader_u = build_loaders(cfg, args.batch)
    iters_per_epoch = len(loader_l)
    scheduler = get_scheduler(cfg["trainer"], iters_per_epoch, optimizer)

    logger.info(f"RA-BUSSeg dataset={args.dataset} ratio={args.ratio} labeled={n_labeled} "
                f"batch={args.batch} epochs={args.epochs} patch={args.patch} "
                f"iters/epoch={iters_per_epoch} unlabeled={len(loader_u.dataset)}")

    (out_dir / "config.json").write_text(json.dumps({
        "method": "RA-BUSSeg", "paper": "ICCV 2025",
        "dataset": args.dataset, "ratio": f"{args.ratio}%",
        "n_labeled": n_labeled, "n_total": N_TOTAL[args.dataset],
        "batch": args.batch, "epochs": args.epochs, "sup_only_epoch": args.sup_only_epoch,
        "lr": base_lr, "momentum": cfg_optim["kwargs"]["momentum"],
        "weight_decay": cfg_optim["kwargs"]["weight_decay"],
        "lr_scheduler": cfg["trainer"]["lr_scheduler"],
        "input": [args.patch, args.patch], "ema_decay": EMA_DECAY,
        "pseudo_conf_thresh": CONF_THRESH,
        "loss_weights": {"Ls": 1.0, "Lu": 1.0, "L_ARP": 1.0, "L_CRA": 1.0},
        "arch": "DeepLabV3+ (ResNet-50) + ARP + CRA",
        "seed": args.seed, "split_dir": str(split_dir),
        "notes": [
            "官方仓库未发布 train.py，训练循环按论文 Eq.(10) 与上游模块接口重建",
            "输入保持论文原尺寸 512（论文原文: unify the image resolution to 512×512），"
            "batch 2 亦为论文原值",
            "TN3K 用 60 epochs 而非 200：与其他方法 3 万次迭代预算同量级",
            "论文为 BUSI/UDIAT 五折交叉验证；此处用本项目 seed1337 固定划分，"
            "并额外在 DDTI/TN3K 上评测",
            "验证集口径为逐图 Dice（原图分辨率），与 semi/common.dice_iou_hd95 一致",
        ],
        "code_fingerprint": code_fingerprint([
            Path(__file__).resolve(),
            CODE / "rabusseg" / "models" / "decoder.py",
            CODE / "rabusseg" / "utils" / "loss_helper.py"]),
        "subset_split_info_sha256": sha256_file(split_dir / "split_info.json"),
    }, indent=2), encoding="utf-8")

    best = 0.0
    for epoch in range(args.epochs):
        model.train()
        sup_only = epoch < args.sup_only_epoch
        for step, (batch_l, batch_u) in enumerate(zip(loader_l, loader_u)):
            img_l, mask_l, _ = batch_l
            img_u, _, _ = batch_u
            img_l = img_l.cuda()
            mask_l = mask_l.cuda()
            img_u = img_u.cuda()
            h, w = mask_l.shape[-2:]

            # teacher 伪标签（弱视图，不计算 corr 分支以省显存）
            with torch.no_grad():
                with torch.cuda.amp.autocast():
                    feat_t = teacher.encoder(img_u)
                    outs_t = teacher.decoder(feat_t, use_corr=False)
                prob_t = torch.softmax(outs_t["pred"].float(), dim=1)
                conf_t, pseudo = torch.max(prob_t, dim=1)
                pseudo = pseudo.to(torch.uint8)
                pseudo[conf_t < CONF_THRESH] = 255
                pseudo_full = F.interpolate(pseudo.unsqueeze(1).float(), (h, w),
                                            mode="nearest").squeeze(1).long()

            with torch.cuda.amp.autocast():
                outs = model(img_l) if sup_only else model(torch.cat([img_l, img_u]))
            outs = {k: (v.float() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
                    for k, v in outs.items()}
            pred = outs["pred"]
            num = img_l.shape[0]
            pred_l = pred[:num]
            pred_l = F.interpolate(pred_l, (h, w), mode="bilinear", align_corners=True)
            loss = criterion(pred_l, mask_l)

            if not sup_only:
                pred_u = F.interpolate(pred[num:], (h, w),
                                       mode="bilinear", align_corners=True)
                loss = loss + F.cross_entropy(pred_u, pseudo_full, ignore_index=255)

                # ARP: 相邻关系传播后的预测对齐同一伪标签
                corr_out = F.interpolate(outs["corr_out"][num:], (h, w),
                                         mode="bilinear", align_corners=True)
                loss = loss + F.cross_entropy(corr_out, pseudo_full, ignore_index=255)

                # CRA: 跨层关系对齐
                try:
                    loss = loss + compute_rank_loss_landmark(
                        outs["feat_x1"][num:], outs["feat_x2"][num:], outs["feat_x3"][num:],
                        outs["high_feat"][num:], outs["corr_map"][num:], pseudo_full)
                except Exception as exc:      # KMeans 在样本过少时可能失败
                    logger.info(f"skip CRA at epoch {epoch} step {step}: {exc}")

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema_update(teacher, model, EMA_DECAY)

            if step % 10 == 0:
                logger.info("Iter [{}/{}] loss {:.4f} lr {:.5f}{}".format(
                    epoch * iters_per_epoch + step, args.epochs * iters_per_epoch,
                    float(loss), scheduler.get_lr()[0], " (sup-only)" if sup_only else ""))

        dice = evaluate(model, cfg, logger, epoch, iters_per_epoch, args.patch)
        if dice > best:
            best = dice
            torch.save({"model_state": model.state_dict(), "epoch": epoch + 1, "dice": dice},
                       out_dir / "ckpt_best.pth")
        torch.save({"model_state": model.state_dict(), "epoch": epoch + 1, "dice": dice},
                   out_dir / "ckpt.pth")
        logger.info(f"best val dice so far: {best:.6f}")

    logger.info("training finished")


if __name__ == "__main__":
    main()
