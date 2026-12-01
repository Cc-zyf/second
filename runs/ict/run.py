#!/usr/bin/env python3
"""ICT adapted to 2-D medical segmentation on the project's fixed manifests.

The upstream ICT release is classification-only. This runner preserves ICT's
input interpolation, EMA pseudo-targets, Beta(1,1), MSE consistency, and
ema_decay=0.999, while using the same UNet/data budget as the existing medical
Mean Teacher baseline so the comparison isolates the ICT objective.
"""

import argparse
import copy
import json
import logging
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

PROJECT = Path(__file__).resolve().parents[2]
UPSTREAM = PROJECT / "对比" / "ICT"
SSL4MIS = PROJECT / "对比" / "MeanTeacher_SSL4MIS" / "code"
DATA = PROJECT / "数据集" / "当前"
SPLITS = PROJECT / "semi_supervised_splits"
RESULT = UPSTREAM / "result"
sys.path[:0] = [str(PROJECT), str(SSL4MIS)]

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from networks.unet import UNet
from semi.common import dice_iou_hd95
from semi.manifest_seg import ManifestSegDataset, forever, make_loader, read_manifest
from semi.repro import code_fingerprint, reproducibility_config, set_seed, sha256_file


def dice_loss(logits, target):
    probability = torch.softmax(logits, dim=1)[:, 1]
    truth = target.float()
    intersection = (probability * truth).sum(dim=(1, 2))
    denominator = probability.sum(dim=(1, 2)) + truth.sum(dim=(1, 2))
    return (1.0 - (2.0 * intersection + 1e-5) / (denominator + 1e-5)).mean()


def deterministic_cross_entropy(logits, target):
    log_probability = F.log_softmax(logits, dim=1)
    return -log_probability.gather(1, target.unsqueeze(1)).mean()


def supervised_loss(logits, target):
    return deterministic_cross_entropy(logits, target) + dice_loss(logits, target)


def sigmoid_rampup(step, ramp_steps):
    if ramp_steps <= 0:
        return 1.0
    phase = 1.0 - min(max(step, 0), ramp_steps) / ramp_steps
    return math.exp(-5.0 * phase * phase)


@torch.no_grad()
def update_ema(student, teacher, decay, step):
    alpha = min(1.0 - 1.0 / float(step + 1), decay)
    for teacher_param, student_param in zip(teacher.parameters(), student.parameters()):
        teacher_param.mul_(alpha).add_(student_param, alpha=1.0 - alpha)
    for teacher_buffer, student_buffer in zip(teacher.buffers(), student.buffers()):
        teacher_buffer.copy_(student_buffer)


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
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--labeled-bs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--ema-decay", type=float, default=0.99)
    parser.add_argument("--mixup-alpha", type=float, default=1.0)
    parser.add_argument("--consistency", type=float, default=0.1)
    parser.add_argument("--consistency-rampup", type=float, default=200.0)
    parser.add_argument("--val-interval", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--tag", default="seedfix-r1")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.labeled_bs <= 0 or args.labeled_bs >= args.batch:
        raise ValueError("labeled-bs must be in (0, batch)")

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

    labeled_ds = ManifestSegDataset(root, labeled, augment="medical", channels=1, read_mask=True)
    unlabeled_ds = ManifestSegDataset(root, unlabeled, augment="medical", channels=1, read_mask=False)
    val_ds = ManifestSegDataset(root, validation, split="val", channels=1, read_mask=True)
    test_ds = ManifestSegDataset(root, testing, split="test", channels=1, read_mask=True)
    unlabeled_bs = args.batch - args.labeled_bs
    labeled_loader = make_loader(labeled_ds, batch_size=args.labeled_bs, shuffle=True,
                                 seed=args.seed, drop_last=True)
    unlabeled_loader = make_loader(unlabeled_ds, batch_size=unlabeled_bs, shuffle=True,
                                   seed=args.seed + 1, drop_last=True)
    val_loader = make_loader(val_ds, batch_size=1, shuffle=False, seed=args.seed + 2)
    test_loader = make_loader(test_ds, batch_size=1, shuffle=False, seed=args.seed + 3)

    config = {
        "method": "ICT-seg", "upstream_method": "Interpolation Consistency Training",
        "adaptation_note": "upstream is classification-only; adapted to medical seg following CV-SSL-MIS ICT (ema 0.99, consistency 0.1, rampup 200), UNet/budget match project MeanTeacher baseline",
        "dataset": args.dataset, "ratio": f"{args.ratio}%", "n_labeled": len(labeled),
        "n_unlabeled": len(unlabeled), "iterations": args.iters, "batch": args.batch,
        "labeled_bs": args.labeled_bs, "input": [256, 256],
        "architecture": "UNet student + EMA UNet teacher (1 channel, 2 classes)",
        "optimizer": "SGD", "lr": args.lr, "momentum": 0.9, "weight_decay": 1e-4,
        "lr_schedule": "poly(power=0.9)", "ema_decay": args.ema_decay,
        "mixup_supervised_alpha": args.mixup_alpha, "mixup_unlabeled_alpha": args.mixup_alpha,
        "consistency_type": "mean pixelwise MSE on softmax probabilities",
        "consistency_max": args.consistency, "consistency_rampup": args.consistency_rampup,
        "selection": "best validation Dice from EMA teacher; test never selects",
        "seed": args.seed, "split_dir": str(split_dir),
        "reproducibility": reproducibility_config(args.seed),
        "code_fingerprint": code_fingerprint([
            Path(__file__), PROJECT / "semi" / "manifest_seg.py", UPSTREAM / "main.py",
            SSL4MIS / "networks" / "unet.py", PROJECT / "semi" / "common.py",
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

    configure_logging(out / "train.log")
    student = UNet(in_chns=1, class_num=2).to(device)
    teacher = copy.deepcopy(student).to(device)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.SGD(student.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    labeled_iter = forever(labeled_loader)
    unlabeled_iter = forever(unlabeled_loader)
    metrics_path = out / "metrics.jsonl"
    best = -1.0
    ramp_steps = args.consistency_rampup

    for step in range(1, args.iters + 1):
        student.train()
        teacher.train()
        labeled_batch = next(labeled_iter)
        unlabeled_batch = next(unlabeled_iter)
        x_l = labeled_batch["image"].float().to(device)
        y_l = labeled_batch["label"].long().to(device)
        x_u = unlabeled_batch["image"].float().to(device)

        lam_l = float(np.random.beta(args.mixup_alpha, args.mixup_alpha))
        perm_l = torch.randperm(x_l.shape[0], device=device)
        mixed_l = lam_l * x_l + (1.0 - lam_l) * x_l[perm_l]
        logits_l = student(mixed_l)
        loss_sup = (lam_l * supervised_loss(logits_l, y_l) +
                    (1.0 - lam_l) * supervised_loss(logits_l, y_l[perm_l]))

        with torch.no_grad():
            teacher_prob = torch.softmax(teacher(x_u), dim=1)
        lam_u = float(np.random.beta(args.mixup_alpha, args.mixup_alpha))
        perm_u = torch.randperm(x_u.shape[0], device=device)
        mixed_u = lam_u * x_u + (1.0 - lam_u) * x_u[perm_u]
        mixed_target = lam_u * teacher_prob + (1.0 - lam_u) * teacher_prob[perm_u]
        student_prob = torch.softmax(student(mixed_u), dim=1)
        raw_consistency = F.mse_loss(student_prob, mixed_target)
        consistency_weight = args.consistency * sigmoid_rampup(step, ramp_steps)
        loss = loss_sup + consistency_weight * raw_consistency
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite ICT loss at step {step}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        update_ema(student, teacher, args.ema_decay, step)
        lr = args.lr * (1.0 - step / args.iters) ** 0.9
        for group in optimizer.param_groups:
            group["lr"] = lr

        if step == 1 or step % 20 == 0:
            logging.info("iter=%d lr=%.8f loss=%.6f sup=%.6f consistency=%.6f weight=%.6f",
                         step, lr, loss.item(), loss_sup.item(), raw_consistency.item(), consistency_weight)
        if step % args.val_interval == 0 or step == args.iters:
            dice, iou, hd95 = evaluate(teacher, val_loader, device)
            row = {"step": step, "split": "val", "dice": dice, "iou": iou,
                   "hd95_raw_px": hd95, "model": "ema_teacher"}
            append_metric(metrics_path, row)
            logging.info("validation iter=%d dice=%.6f iou=%.6f hd95_raw_px=%.6f", step, dice, iou, hd95)
            if dice > best:
                best = dice
                torch.save({"model": teacher.state_dict(), "step": step, "val_dice": dice}, out / "best.pth")

    torch.save({"student": student.state_dict(), "teacher": teacher.state_dict(),
                "step": args.iters}, out / "last.pth")
    checkpoint = torch.load(out / "best.pth", map_location=device, weights_only=True)
    teacher.load_state_dict(checkpoint["model"])
    dice, iou, hd95, per_sample = evaluate(teacher, test_loader, device, return_per_sample=True)
    test_metrics = {"test_dice": dice, "test_iou": iou, "test_hd95_raw_px": hd95,
                    "checkpoint_step": checkpoint["step"],
                    "selection_rule": "checkpoint selected only by validation Dice; EMA teacher evaluated",
                    "per_sample": per_sample}
    (out / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
    append_metric(metrics_path, {"step": checkpoint["step"], "split": "test", "dice": dice,
                                 "iou": iou, "hd95_raw_px": hd95, "model": "ema_teacher"})
    logging.info("test dice=%.6f iou=%.6f hd95_raw_px=%.6f", dice, iou, hd95)


if __name__ == "__main__":
    main()
