#!/usr/bin/env python3
"""Supervised 2D UNet baseline (SupOnly 10%/20% & Full-Sup 100%) on fixed manifests.

Matches the project's 9 UNet semi-supervised methods in backbone (SSL4MIS UNet,
1.8135M params), input size (256x256), augmentation (RandomGenerator), optimizer
(SGD lr=0.01, momentum=0.9, wd=1e-4, poly 0.9), loss (0.5 * (CE + Dice)), and
evaluation protocol (val Dice selection; single-pass test evaluation with
semi.common.dice_iou_hd95).
"""

import argparse
import csv
import json
import logging
import os
import sys
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

PROJECT = Path(__file__).resolve().parents[2]
CODE = PROJECT / "对比" / "MeanTeacher_SSL4MIS" / "code"
DATA = PROJECT / "数据集" / "当前"
SPLITS = PROJECT / "semi_supervised_splits"
RESULT = PROJECT / "对比" / "UNet_SupOnly" / "result"
sys.path[:0] = [str(PROJECT), str(CODE)]

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from dataloaders.dataset import RandomGenerator
from networks.unet import UNet
from semi.common import dice_iou_hd95
from semi.repro import code_fingerprint, reproducibility_config, set_seed, sha256_file
from utils import losses


def deterministic_cross_entropy(logits, target):
    """Cross entropy avoiding PyTorch CUDA NLLLoss non-deterministic kernel."""
    logp = F.log_softmax(logits, dim=1)
    return -logp.gather(1, target.unsqueeze(1)).mean()


class SupPNGDataset(Dataset):
    """Supervised dataset reading only labeled manifest (labeled_10/20 or train_all)."""

    def __init__(self, dataset_name, split_dir, ratio, split="train", transform=None):
        self.dataset_name = dataset_name
        self.root = DATA / dataset_name
        self.split_dir = Path(split_dir)
        self.ratio = str(ratio)
        self.split = split
        self.transform = transform
        self.is_buswhu = dataset_name == "BUSI-WHU"
        self._mask_map = self._load_buswhu_mask_map() if self.is_buswhu else {}

        if split == "train":
            manifest = "train_all.txt" if self.ratio == "100" else f"labeled_{self.ratio}.txt"
            self.sample_list = [
                x for x in (self.split_dir / manifest).read_text(encoding="utf-8").splitlines() if x
            ]
        elif split in ("val", "test"):
            self.sample_list = [
                x for x in (self.split_dir / f"{split}.txt").read_text(encoding="utf-8").splitlines() if x
            ]
        else:
            raise ValueError(f"Unsupported split: {split}")

    def _split_dirname(self):
        if self.split == "val" and self.is_buswhu:
            return "validation"
        return self.split

    def _image_dirname(self):
        return "images" if self.is_buswhu else "img"

    def _mask_dirname(self):
        return "masks" if self.is_buswhu else "mask"

    def _load_buswhu_mask_map(self):
        mapping = {}
        for split_dirname in ("train", "validation", "test"):
            meta = self.root / split_dirname / "metadata.csv"
            if not meta.is_file():
                continue
            with meta.open(encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    img_name = Path(row["image_file_name"]).name
                    mask_name = Path(row["mask_file_name"]).name
                    mapping[img_name] = mask_name
        return mapping

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, idx):
        name = self.sample_list[idx]
        src = self._split_dirname()
        img_path = self.root / src / self._image_dirname() / name
        img = np.array(Image.open(img_path).convert("L"), dtype=np.float32) / 255.0

        mask_name = self._mask_map.get(name, name) if self.is_buswhu else name
        mask_path = self.root / src / self._mask_dirname() / mask_name
        m = np.array(Image.open(mask_path).convert("L"))
        label = (m >= 128).astype(np.uint8)

        sample = {"image": img, "label": label}
        if self.split == "train" and self.transform is not None:
            sample = self.transform(sample)
        sample["name"] = name
        sample["idx"] = idx
        return sample


def make_loader(ds, *, batch_size=1, shuffle=False, drop_last=False, seed=1337):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=0,
        pin_memory=True,
        generator=g,
    )


@torch.no_grad()
def evaluate(model, loader, device, patch_size=(256, 256), return_per_sample=False):
    model.eval()
    rows = []
    per_sample = []
    sample_list = getattr(loader.dataset, "sample_list", None)
    for i, batch in enumerate(loader):
        img = batch["image"][0].cpu().numpy().astype(np.float32)
        if img.ndim == 3:
            img = img.reshape(img.shape[-2], img.shape[-1])
        gt = batch["label"][0].cpu().numpy()
        gt = (gt >= 0.5) if gt.max() <= 1 else (gt >= 128)
        gt = gt.astype(np.uint8)

        img_r = np.array(Image.fromarray(img).resize(tuple(patch_size), Image.BILINEAR), dtype=np.float32)
        x = torch.from_numpy(img_r).unsqueeze(0).unsqueeze(0).to(device)
        logits = model(x)
        pred = logits.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        if pred.shape != gt.shape:
            pred = np.asarray(
                Image.fromarray(pred).resize((gt.shape[1], gt.shape[0]), Image.NEAREST),
                dtype=np.uint8,
            )

        d, iou, hd = dice_iou_hd95(pred, gt)
        rows.append((d, iou, hd))
        if "name" in batch:
            name = batch["name"][0]
        else:
            idx_val = int(batch["idx"].item()) if "idx" in batch else i
            name = sample_list[idx_val] if sample_list and idx_val < len(sample_list) else str(idx_val)
        per_sample.append({
            "name": name,
            "dice": float(d),
            "iou": float(iou),
            "hd95": float(hd),
            "pred_fg_px": int(pred.sum()),
            "gt_fg_px": int(gt.sum()),
        })

    means = tuple(float(np.mean([r[k] for r in rows])) for k in range(3))
    if return_per_sample:
        return (*means, per_sample)
    return means


def append_metric(path, payload):
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def configure_logging(log_path):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    for h in list(logger.handlers):
        logger.removeHandler(h)
    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["BUSI", "DDTI", "TN3K", "BUSI-WHU"], required=True)
    ap.add_argument("--ratio", choices=["10", "20", "100"], required=True)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--train-seed", type=int, default=None, help="Training RNG seed (defaults to --seed; --seed always selects split_dir)")
    ap.add_argument("--val-interval", type=int, default=200)
    ap.add_argument("--tag", default="seedfix-r1")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    train_seed = args.seed if args.train_seed is None else args.train_seed
    set_seed(train_seed)
    split_dir = SPLITS / args.dataset / f"seed{args.seed}"
    train_ds = SupPNGDataset(
        args.dataset, split_dir, args.ratio, split="train",
        transform=transforms.Compose([RandomGenerator([256, 256])]),
    )
    val_ds = SupPNGDataset(args.dataset, split_dir, args.ratio, split="val")
    test_ds = SupPNGDataset(args.dataset, split_dir, args.ratio, split="test")

    out_dir = RESULT / args.dataset / f"{args.ratio}pct" / f"seed{args.seed}" / args.tag
    if args.dry_run:
        s0 = train_ds[0]
        v0 = val_ds[0]
        print(json.dumps({
            "status": "ready",
            "method": "UNet-Sup",
            "dataset": args.dataset,
            "ratio": args.ratio,
            "split_seed": args.seed,
            "train_seed": train_seed,
            "n_train": len(train_ds),
            "n_val": len(val_ds),
            "n_test": len(test_ds),
            "train_img_shape": list(s0["image"].shape),
            "val_img_shape": list(v0["image"].shape),
            "output": str(out_dir),
        }, ensure_ascii=False))
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(out_dir / "train.log")

    train_loader = make_loader(
        train_ds,
        batch_size=min(args.batch, len(train_ds)),
        shuffle=True,
        drop_last=len(train_ds) >= args.batch,
        seed=train_seed,
    )
    val_loader = make_loader(val_ds, batch_size=1, shuffle=False, drop_last=False, seed=train_seed + 1)
    test_loader = make_loader(test_ds, batch_size=1, shuffle=False, drop_last=False, seed=train_seed + 2)

    config = {
        "method": "UNet-Sup",
        "mode": "Full-Sup" if args.ratio == "100" else "SupOnly",
        "dataset": args.dataset,
        "ratio": f"{args.ratio}%",
        "n_labeled": len(train_ds),
        "n_val": len(val_ds),
        "n_test": len(test_ds),
        "iterations": args.iters,
        "batch": args.batch,
        "input": [256, 256],
        "optimizer": "SGD",
        "lr": args.lr,
        "momentum": 0.9,
        "weight_decay": 1e-4,
        "lr_schedule": "poly(power=0.9)",
        "loss": "0.5 * (CE + Dice)",
        "architecture": "UNet(in_chns=1, class_num=2)",
        "seed": args.seed,
        "split_seed": args.seed,
        "train_seed": train_seed,
        "split_dir": str(split_dir),
        "selection": "best validation Dice; test never selects",
        "reproducibility": reproducibility_config(train_seed),
        "code_fingerprint": code_fingerprint([
            Path(__file__),
            CODE / "networks" / "unet.py",
            CODE / "dataloaders" / "dataset.py",
            CODE / "utils" / "losses.py",
            PROJECT / "semi" / "common.py",
            PROJECT / "semi" / "repro.py",
        ]),
        "outer_split_manifest_sha256": sha256_file(PROJECT / "SPLIT_MANIFEST.json"),
        "subset_split_info_sha256": sha256_file(split_dir / "split_info.json"),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")

    logging.info(
        "UNet-Sup dataset=%s ratio=%s%% train=%d val=%d test=%d batch=%d iters=%d",
        args.dataset, args.ratio, len(train_ds), len(val_ds), len(test_ds), args.batch, args.iters,
    )

    device = torch.device("cuda")
    model = UNet(in_chns=1, class_num=2).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
    dice_loss = losses.DiceLoss(2)

    metrics_path = out_dir / "metrics.jsonl"
    best_val = -1.0
    best_step = 0
    iterator = iter(train_loader)

    for step in range(1, args.iters + 1):
        model.train()
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)

        x = batch["image"].float().to(device)
        y = batch["label"].long().to(device)

        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        loss_ce = deterministic_cross_entropy(logits, y)
        loss_dice = dice_loss(probs, y.unsqueeze(1))
        loss = 0.5 * (loss_ce + loss_dice)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at step {step}: {loss.item()}")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        lr = args.lr * (1.0 - step / args.iters) ** 0.9
        for group in optimizer.param_groups:
            group["lr"] = lr

        if step == 1 or step % 20 == 0:
            logging.info(
                "iteration %d : loss : %f, loss_ce: %f, loss_dice: %f",
                step, loss.item(), loss_ce.item(), loss_dice.item(),
            )

        if step % args.val_interval == 0 or step == args.iters:
            val_dice, val_iou, val_hd95 = evaluate(model, val_loader, device)
            append_metric(metrics_path, {
                "iteration": step,
                "split": "val",
                "val_dice": val_dice,
                "val_iou": val_iou,
                "val_hd95_raw_px": val_hd95,
            })
            logging.info("iteration %d : mean_dice : %f mean_hd95 : %f", step, val_dice, val_hd95)
            torch.save({"model": model.state_dict(), "iteration": step, "val_dice": val_dice}, out_dir / "last.pth")
            if val_dice > best_val:
                best_val = val_dice
                best_step = step
                torch.save(model.state_dict(), out_dir / "best_model.pth")

    logging.info("training finished best_val_dice=%.6f at iter=%d", best_val, best_step)
    state_dict = torch.load(out_dir / "best_model.pth", map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    test_dice, test_iou, test_hd95, per_sample = evaluate(model, test_loader, device, return_per_sample=True)
    test_metrics = {
        "method": "UNet-Sup",
        "dataset": args.dataset,
        "ratio": f"{args.ratio}%",
        "test_dice": test_dice,
        "test_iou": test_iou,
        "test_hd95_raw_px": test_hd95,
        "val_dice": best_val,
        "checkpoint_iteration": best_step,
        "selection_rule": "checkpoint selected only by validation Dice",
        "per_sample": per_sample,
    }
    (out_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    append_metric(metrics_path, {
        "iteration": best_step,
        "split": "test",
        "dice": test_dice,
        "iou": test_iou,
        "hd95_raw_px": test_hd95,
    })
    logging.info("final test dice=%.6f iou=%.6f hd95_raw_px=%.6f", test_dice, test_iou, test_hd95)


if __name__ == "__main__":
    main()