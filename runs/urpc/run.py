#!/usr/bin/env python3
"""URPC (MedIA 2022) runner for BUSI/DDTI/TN3K.

Keeps the official 2-D method: UNet-URPC, 256x256, 30k iterations,
SGD(lr=.01, momentum=.9, wd=1e-4), batch 24 (12 labeled + 12 unlabeled),
poly LR, and Gaussian consistency ramp to 0.1. Only data/evaluation/output
plumbing is adapted to this project's fixed manifests.
"""
import argparse
import json
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

PROJECT = Path(__file__).resolve().parents[2]
CODE = PROJECT / "对比" / "SSL4MIS" / "code"
DATA = PROJECT / "数据集" / "当前"
SPLITS = PROJECT / "semi_supervised_splits"
RESULT = PROJECT / "对比" / "SSL4MIS" / "result"
sys.path[:0] = [str(PROJECT), str(CODE)]

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

from semi.common import PNGBaseDataSets, dice_iou_hd95
from semi.repro import code_fingerprint, reproducibility_config, set_seed, sha256_file
from dataloaders.dataset import RandomGenerator, TwoStreamBatchSampler
from networks.unet import UNet_URPC
from utils import losses, ramps


def deterministic_cross_entropy(logits, target):
    """Cross entropy without CUDA NLLLoss's non-deterministic PyTorch 2.6 kernel."""
    logp = F.log_softmax(logits, dim=1)
    return -logp.gather(1, target.unsqueeze(1)).mean()


def make_loader(ds, *, batch_sampler=None, batch_size=1, shuffle=False, seed=1337):
    g = torch.Generator().manual_seed(seed)
    common = dict(num_workers=0, pin_memory=True, generator=g)
    if batch_sampler is not None:
        return DataLoader(ds, batch_sampler=batch_sampler, **common)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, **common)


@torch.no_grad()
def evaluate(model, loader, device, return_per_sample=False):
    model.eval()
    rows = []
    per_sample = []
    sample_list = getattr(loader.dataset, "sample_list", None)
    for i, sample in enumerate(loader):
        image = sample["image"].float().to(device)
        if image.ndim == 3:
            image = image.unsqueeze(1)
        gt = sample["label"][0].cpu().numpy().astype(np.uint8)
        image = F.interpolate(image, size=(256, 256), mode="bilinear", align_corners=False)
        logits = model(image)[0]
        pred = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
        pred = np.asarray(Image.fromarray(pred).resize((gt.shape[1], gt.shape[0]), Image.NEAREST))
        d, iou, hd = dice_iou_hd95(pred, gt)
        rows.append((d, iou, hd))
        idx_val = int(sample["idx"].item()) if "idx" in sample else i
        name = sample_list[idx_val] if sample_list and idx_val < len(sample_list) else str(idx_val)
        per_sample.append({"name": name, "dice": float(d), "iou": float(iou), "hd95": float(hd)})
    means = tuple(float(np.mean([r[i] for r in rows])) for i in range(3))
    if return_per_sample:
        return (*means, per_sample)
    return means


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["BUSI", "DDTI", "TN3K", "BUSI-WHU"], required=True)
    ap.add_argument("--ratio", choices=["10", "20"], required=True)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--labeled-bs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--tag", default="seedfix-r1")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.labeled_bs >= args.batch:
        raise ValueError("labeled-bs must be smaller than batch")

    set_seed(args.seed)
    split_dir = SPLITS / args.dataset / f"seed{args.seed}"
    labeled = [x for x in (split_dir / f"labeled_{args.ratio}.txt").read_text(encoding="utf-8").splitlines() if x]
    unlabeled = [x for x in (split_dir / f"unlabeled_{args.ratio}.txt").read_text(encoding="utf-8").splitlines() if x]
    out = RESULT / args.dataset / f"{args.ratio}pct" / f"seed{args.seed}" / args.tag
    out.mkdir(parents=True, exist_ok=True)

    os.environ["SEMI_CFG"] = json.dumps({"root": str(DATA / args.dataset),
                                           "split_dir": str(split_dir), "ratio_tag": args.ratio,
                                           "dataset": args.dataset})
    train_ds = PNGBaseDataSets(split="train", transform=transforms.Compose([RandomGenerator([256, 256])]))
    val_ds = PNGBaseDataSets(split="val")
    test_ds = PNGBaseDataSets(split="test")
    sampler = TwoStreamBatchSampler(list(range(len(labeled))),
                                    list(range(len(labeled), len(labeled) + len(unlabeled))),
                                    args.batch, args.batch - args.labeled_bs)
    train_loader = make_loader(train_ds, batch_sampler=sampler, seed=args.seed)
    val_loader = make_loader(val_ds, seed=args.seed + 1)
    test_loader = make_loader(test_ds, seed=args.seed + 2)

    config = {
        "method": "URPC", "paper": "MedIA 2022", "dataset": args.dataset,
        "ratio": f"{args.ratio}%", "n_labeled": len(labeled), "n_unlabeled": len(unlabeled),
        "iterations": args.iters, "batch": args.batch, "labeled_bs": args.labeled_bs,
        "input": [256, 256], "optimizer": "SGD", "lr": args.lr, "momentum": 0.9,
        "weight_decay": 1e-4, "lr_schedule": "poly(power=0.9)",
        "consistency": 0.1, "consistency_rampup": 200.0,
        "architecture": "UNet_URPC (four pyramid outputs)", "seed": args.seed,
        "split_dir": str(split_dir), "selection": "best validation Dice; test never selects",
        "reproducibility": reproducibility_config(args.seed),
        "code_fingerprint": code_fingerprint([Path(__file__), CODE / "train_uncertainty_rectified_pyramid_consistency_2D.py",
                                                CODE / "networks" / "unet.py", PROJECT / "semi" / "common.py"]),
        "outer_split_manifest_sha256": sha256_file(PROJECT / "SPLIT_MANIFEST.json"),
        "subset_split_info_sha256": sha256_file(split_dir / "split_info.json"),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
    if args.dry_run:
        print(json.dumps({"status": "ready", "output": str(out), "train": len(train_ds),
                          "val": len(val_ds), "test": len(test_ds),
                          "batches_per_epoch": len(train_loader)}, ensure_ascii=False))
        return

    logging.basicConfig(filename=str(out / "train.log"), level=logging.INFO,
                        format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    device = torch.device("cuda")
    model = UNet_URPC(in_chns=1, class_num=2).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    dice = losses.DiceLoss(2)
    kl = nn.KLDivLoss(reduction="none")
    best = -1.0
    iterator = iter(train_loader)
    metrics_path = out / "metrics.jsonl"
    for step in range(1, args.iters + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        x, y = batch["image"].float().to(device), batch["label"].long().to(device)
        outputs = model(x)
        probs = [torch.softmax(z, dim=1) for z in outputs]
        sup = sum(deterministic_cross_entropy(z[:args.labeled_bs], y[:args.labeled_bs]) +
                  dice(p[:args.labeled_bs], y[:args.labeled_bs].unsqueeze(1))
                  for z, p in zip(outputs, probs)) / 8.0
        avg = sum(probs) / len(probs)
        uns = 0.0
        for p in probs:
            variance = torch.sum(kl(torch.log(p[args.labeled_bs:] + 1e-8),
                                    avg[args.labeled_bs:]), dim=1, keepdim=True)
            weight = torch.exp(-variance)
            dist = (avg[args.labeled_bs:] - p[args.labeled_bs:]) ** 2
            uns = uns + torch.mean(dist * weight) / (torch.mean(weight) + 1e-8) + torch.mean(variance)
        uns = uns / len(probs)
        cons_w = 0.1 * ramps.sigmoid_rampup(step // 150, 200.0)
        loss = sup + cons_w * uns
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        lr = args.lr * (1.0 - step / args.iters) ** 0.9
        for group in optimizer.param_groups:
            group["lr"] = lr
        if step % 20 == 0:
            logging.info("iter=%d loss=%.6f sup=%.6f uns=%.6f cw=%.6f lr=%.8f",
                         step, loss.item(), sup.item(), uns.item(), cons_w, lr)
        if step % 200 == 0 or step == args.iters:
            d, iou, hd = evaluate(model, val_loader, device)
            row = {"iteration": step, "val_dice": d, "val_iou": iou, "val_hd95_raw_px": hd}
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            logging.info("validation iter=%d dice=%.6f iou=%.6f hd95_raw_px=%.6f", step, d, iou, hd)
            torch.save({"model": model.state_dict(), "iteration": step, "config": config}, out / "last.pth")
            if d > best:
                best = d
                torch.save({"model": model.state_dict(), "iteration": step, "val_dice": d,
                            "config": config}, out / "best.pth")
            model.train()
    logging.info("training finished best_val_dice=%.6f", best)
    checkpoint = torch.load(out / "best.pth", map_location=device)
    model.load_state_dict(checkpoint["model"])
    d, iou, hd, per_sample = evaluate(model, test_loader, device, return_per_sample=True)
    test_result = {"checkpoint_iteration": checkpoint["iteration"], "test_dice": d,
                   "test_iou": iou, "test_hd95_raw_px": hd,
                   "selection_rule": "checkpoint selected only by validation Dice",
                   "per_sample": per_sample}
    (out / "test_metrics.json").write_text(json.dumps(test_result, indent=2), encoding="utf-8")
    logging.info("final test dice=%.6f iou=%.6f hd95_raw_px=%.6f", d, iou, hd)


if __name__ == "__main__":
    main()
