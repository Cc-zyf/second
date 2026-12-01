#!/usr/bin/env python3
"""CPS runner using the official TorchSemiSeg network on fixed medical splits."""

import argparse
import json
import logging
import os
import sys
import types
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

PROJECT = Path(__file__).resolve().parents[2]
UPSTREAM = PROJECT / "对比" / "CPS_TorchSemiSeg"
EXP = UPSTREAM / "exp.voc" / "voc8.res50v3+.CPS"
FURNACE = UPSTREAM / "furnace"
DATA = PROJECT / "数据集" / "当前"
SPLITS = PROJECT / "semi_supervised_splits"
RESULT = UPSTREAM / "result"
DEFAULT_PRETRAINED = UPSTREAM / "pretrained" / "resnet50_v1c-2cccc1ad.pth"
sys.path.insert(0, str(PROJECT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from semi.common import dice_iou_hd95
from semi.manifest_seg import ManifestSegDataset, forever, make_loader, read_manifest
from semi.repro import code_fingerprint, reproducibility_config, set_seed, sha256_file


def deterministic_cross_entropy(logits, target):
    log_probability = F.log_softmax(logits, dim=1)
    return -log_probability.gather(1, target.unsqueeze(1)).mean()


def load_official_network(pretrained_path):
    old_cwd = Path.cwd()
    sys.path[:0] = [str(EXP), str(FURNACE)]
    if "easydict" not in sys.modules:
        easydict_module = types.ModuleType("easydict")

        class EasyDict(dict):
            __getattr__ = dict.__getitem__
            __setattr__ = dict.__setitem__

        easydict_module.EasyDict = EasyDict
        sys.modules["easydict"] = easydict_module
    os.chdir(EXP)
    try:
        from network import Network
        from utils.init_func import group_weight, init_weight
        model = Network(2, criterion=None, norm_layer=nn.BatchNorm2d,
                        pretrained_model=str(pretrained_path))
        init_weight(model.branch1.business_layer, nn.init.kaiming_normal_, nn.BatchNorm2d,
                    1e-5, 0.1, mode="fan_in", nonlinearity="relu")
        init_weight(model.branch2.business_layer, nn.init.kaiming_normal_, nn.BatchNorm2d,
                    1e-5, 0.1, mode="fan_in", nonlinearity="relu")
        return model, group_weight
    finally:
        os.chdir(old_cwd)


def build_optimizer(branch, group_weight, lr):
    groups = group_weight([], branch.backbone, nn.BatchNorm2d, lr)
    for module in branch.business_layer:
        groups = group_weight(groups, module, nn.BatchNorm2d, lr)
    return torch.optim.SGD(groups, lr=lr, momentum=0.9, weight_decay=1e-4)


def set_optimizer_lr(optimizer, lr):
    for group in optimizer.param_groups:
        group["lr"] = lr


@torch.no_grad()
def evaluate(model, loader, device, return_per_sample=False):
    model.eval()
    rows = []
    per_sample = []
    for idx, batch in enumerate(loader):
        image = batch["image"].float().to(device)
        gt = batch["label"][0].cpu().numpy().astype(np.uint8)
        logits = model(image)
        pred = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
        if pred.shape != gt.shape:
            pred = np.asarray(Image.fromarray(pred).resize((gt.shape[1], gt.shape[0]), Image.NEAREST))
        d, iou, hd = dice_iou_hd95(pred, gt)
        rows.append((d, iou, hd))
        name = batch["name"][0] if "name" in batch else str(idx)
        per_sample.append({"name": name, "dice": float(d), "iou": float(iou), "hd95": float(hd)})
    means = tuple(float(np.mean([row[i] for row in rows])) for i in range(3))
    if return_per_sample:
        return (*means, per_sample)
    return means


def append_metric(path, payload):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def configure_logging(path):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    if not any(isinstance(handler, logging.StreamHandler) and
               not isinstance(handler, logging.FileHandler) for handler in logger.handlers):
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["BUSI", "DDTI", "TN3K", "BUSI-WHU"], required=True)
    parser.add_argument("--ratio", choices=["10", "20"], required=True)
    parser.add_argument("--iters", type=int, default=30000)
    parser.add_argument("--batch", type=int, default=8, help="batch size for each labeled/unlabeled stream")
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--cps-weight", type=float, default=1.5)
    parser.add_argument("--val-interval", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--tag", default="seedfix-r1")
    parser.add_argument("--pretrained", type=Path, default=DEFAULT_PRETRAINED)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not args.pretrained.is_file():
        raise FileNotFoundError(f"missing official ResNet50-v1c pretrained weights: {args.pretrained}")

    set_seed(args.seed)
    device = torch.device("cuda")
    split_dir = SPLITS / args.dataset / f"seed{args.seed}"
    labeled = read_manifest(split_dir / f"labeled_{args.ratio}.txt")
    unlabeled = read_manifest(split_dir / f"unlabeled_{args.ratio}.txt")
    validation = read_manifest(split_dir / "val.txt")
    testing = read_manifest(split_dir / "test.txt")
    root = DATA / args.dataset
    out = RESULT / args.dataset / f"{args.ratio}pct" / f"seed{args.seed}" / args.tag
    out.mkdir(parents=True, exist_ok=True)

    labeled_ds = ManifestSegDataset(root, labeled, augment="cps", channels=3,
                                    imagenet_normalize=True, read_mask=True)
    unlabeled_ds = ManifestSegDataset(root, unlabeled, augment="cps", channels=3,
                                      imagenet_normalize=True, read_mask=False)
    val_ds = ManifestSegDataset(root, validation, split="val", channels=3,
                                imagenet_normalize=True, read_mask=True)
    test_ds = ManifestSegDataset(root, testing, split="test", channels=3,
                                 imagenet_normalize=True, read_mask=True)
    labeled_loader = make_loader(labeled_ds, batch_size=args.batch, shuffle=True,
                                 seed=args.seed, drop_last=True)
    unlabeled_loader = make_loader(unlabeled_ds, batch_size=args.batch, shuffle=True,
                                   seed=args.seed + 1, drop_last=True)
    val_loader = make_loader(val_ds, batch_size=1, shuffle=False, seed=args.seed + 2)
    test_loader = make_loader(test_ds, batch_size=1, shuffle=False, seed=args.seed + 3)

    config = {
        "method": "CPS", "paper": "CVPR 2021", "dataset": args.dataset,
        "ratio": f"{args.ratio}%", "n_labeled": len(labeled), "n_unlabeled": len(unlabeled),
        "iterations": args.iters, "stream_batch": args.batch,
        "effective_images_per_step": args.batch * 2, "input": [256, 256],
        "architecture": "official TorchSemiSeg 2x DeepLabV3+ ResNet50-v1c",
        "input_adaptation": "grayscale repeated to RGB; ImageNet normalization",
        "optimizer": "two SGD optimizers", "lr": args.lr, "momentum": 0.9,
        "weight_decay": 1e-4, "lr_schedule": "poly(power=0.9)",
        "cps_weight": args.cps_weight, "supervised_loss": "cross_entropy",
        "pseudo_label": "cross-branch detached argmax on labeled+unlabeled images",
        "inference": "branch1, matching official network.eval() behavior",
        "selection": "best validation Dice from branch1; test never selects",
        "pretrained_path": str(args.pretrained.resolve()),
        "pretrained_sha256": sha256_file(args.pretrained),
        "seed": args.seed, "split_dir": str(split_dir),
        "reproducibility": reproducibility_config(args.seed),
        "code_fingerprint": code_fingerprint([
            Path(__file__), PROJECT / "semi" / "manifest_seg.py", EXP / "network.py",
            FURNACE / "base_model" / "resnet.py", PROJECT / "semi" / "common.py",
        ]),
        "outer_split_manifest_sha256": sha256_file(PROJECT / "SPLIT_MANIFEST.json"),
        "subset_split_info_sha256": sha256_file(split_dir / "split_info.json"),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.dry_run:
        print(json.dumps({"status": "ready", "output": str(out), "labeled": len(labeled),
                          "unlabeled": len(unlabeled), "val": len(validation), "test": len(testing)},
                         ensure_ascii=False))
        return

    model, group_weight = load_official_network(args.pretrained)
    model = model.to(device)
    configure_logging(out / "train.log")
    optimizer1 = build_optimizer(model.branch1, group_weight, args.lr)
    optimizer2 = build_optimizer(model.branch2, group_weight, args.lr)
    labeled_iter = forever(labeled_loader)
    unlabeled_iter = forever(unlabeled_loader)
    metrics_path = out / "metrics.jsonl"
    best = -1.0

    for step in range(1, args.iters + 1):
        model.train()
        labeled_batch = next(labeled_iter)
        unlabeled_batch = next(unlabeled_iter)
        x_l = labeled_batch["image"].float().to(device)
        y_l = labeled_batch["label"].long().to(device)
        x_u = unlabeled_batch["image"].float().to(device)
        x_all = torch.cat([x_l, x_u], dim=0)
        _, logits1 = model(x_all, step=1)
        _, logits2 = model(x_all, step=2)
        loss_sup1 = deterministic_cross_entropy(logits1[:x_l.shape[0]], y_l)
        loss_sup2 = deterministic_cross_entropy(logits2[:x_l.shape[0]], y_l)
        pseudo1 = logits1.detach().argmax(dim=1)
        pseudo2 = logits2.detach().argmax(dim=1)
        loss_cps = (deterministic_cross_entropy(logits1, pseudo2) +
                    deterministic_cross_entropy(logits2, pseudo1))
        loss = loss_sup1 + loss_sup2 + args.cps_weight * loss_cps
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite CPS loss at step {step}")

        optimizer1.zero_grad(set_to_none=True)
        optimizer2.zero_grad(set_to_none=True)
        loss.backward()
        optimizer1.step()
        optimizer2.step()
        lr = args.lr * (1.0 - step / args.iters) ** 0.9
        set_optimizer_lr(optimizer1, lr)
        set_optimizer_lr(optimizer2, lr)

        if step == 1 or step % 20 == 0:
            logging.info("iter=%d lr=%.8f loss=%.6f sup1=%.6f sup2=%.6f cps=%.6f",
                         step, lr, loss.item(), loss_sup1.item(), loss_sup2.item(), loss_cps.item())
        if step % args.val_interval == 0 or step == args.iters:
            dice, iou, hd95 = evaluate(model, val_loader, device)
            row = {"step": step, "split": "val", "dice": dice, "iou": iou,
                   "hd95_raw_px": hd95, "model": "branch1"}
            append_metric(metrics_path, row)
            logging.info("validation iter=%d dice=%.6f iou=%.6f hd95_raw_px=%.6f", step, dice, iou, hd95)
            if dice > best:
                best = dice
                torch.save({"model": model.state_dict(), "step": step, "val_dice": dice}, out / "best.pth")

    torch.save({"model": model.state_dict(), "step": args.iters}, out / "last.pth")
    checkpoint = torch.load(out / "best.pth", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    dice, iou, hd95, per_sample = evaluate(model, test_loader, device, return_per_sample=True)
    test_metrics = {"test_dice": dice, "test_iou": iou, "test_hd95_raw_px": hd95,
                    "checkpoint_step": checkpoint["step"],
                    "selection_rule": "checkpoint selected only by validation Dice; official branch1 evaluated",
                    "per_sample": per_sample}
    (out / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    append_metric(metrics_path, {"step": checkpoint["step"], "split": "test", "dice": dice,
                                 "iou": iou, "hd95_raw_px": hd95, "model": "branch1"})
    logging.info("test dice=%.6f iou=%.6f hd95_raw_px=%.6f", dice, iou, hd95)


if __name__ == "__main__":
    main()
