#!/usr/bin/env python3
"""UA-MT (MICCAI 2019) runner for BUSI/DDTI/TN3K — 2D adaptation.

UA-MT = MeanTeacher + Monte-Carlo-dropout uncertainty-weighted consistency.
The official repo is a 3D V-Net for the LA dataset; here we re-implement its
core mechanism faithfully in 2D, reusing this project's PNG data layer and the
SSL4MIS UNet (which already carries dropout rates [0.05,0.1,0.2,0.3,0.5] in the
encoder, so MC-dropout sampling is directly available).

Paper setting (2D adaptation): 30k iterations, batch 24 (12 labeled + 12
unlabeled), 256x256, SGD lr 0.01, EMA 0.99, consistency 0.1, rampup 200.
MC-dropout: T=8 teacher samples, uncertainty = predictive entropy, threshold
(0.75+0.25*sigmoid_rampup)*log2 masks low-uncertainty pixels.
"""
import argparse
import json
import logging
import os
import sys
import random
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
os.environ.setdefault("NVIDIA_TF32_OVERRIDE", "0")

PROJECT = Path(__file__).resolve().parents[2]
CODE = PROJECT / "对比" / "MeanTeacher_SSL4MIS" / "code"
DATA = PROJECT / "数据集" / "当前"
SPLITS = PROJECT / "semi_supervised_splits"
RESULT = PROJECT / "对比" / "UA-MT-master" / "result"
sys.path[:0] = [str(PROJECT), str(CODE)]

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader
from tqdm import tqdm

from semi.common import PNGBaseDataSets, build_eval
from semi.repro import (code_fingerprint, install_deterministic_dataloader,
                        reproducibility_config, set_seed, sha256_file)

import types as _types

# tensorboardX stub
if "tensorboardX" not in sys.modules:
    def _mkdir_log(self, log_dir=None, *a, **k):
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)

    _tbx = _types.ModuleType("tensorboardX")
    _tbx.SummaryWriter = type("SummaryWriter", (), {
        "__init__": _mkdir_log,
        "add_scalar": lambda self, *a, **k: None,
        "add_image": lambda self, *a, **k: None,
        "close": lambda self: None,
        "flush": lambda self: None,
    })
    sys.modules["tensorboardX"] = _tbx

from tensorboardX import SummaryWriter


def _install_net_factory():
    from networks.unet import UNet
    stub = _types.ModuleType("networks.net_factory")

    def net_factory(net_type="unet", in_chns=1, class_num=2, ema=False, **kw):
        net = UNet(in_chns=in_chns, class_num=class_num).cuda()
        if ema:
            for p in net.parameters():
                p.detach_()
        return net

    stub.net_factory = net_factory
    sys.modules["networks.net_factory"] = stub


def _deterministic_ce():
    class _CE(nn.Module):
        def forward(self, logits, target):
            logp = F.log_softmax(logits, dim=1)
            return -logp.gather(1, target.unsqueeze(1)).mean()
    return _CE()


# UA-MT's DiceLoss (from official utils.losses, kept identical)
def dice_loss(score, target):
    target = target.float()
    smooth = 1e-5
    intersect = torch.sum(score * target)
    y_sum = torch.sum(target * target)
    z_sum = torch.sum(score * score)
    loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
    return 1 - loss


def sigmoid_rampup(current, rampup_length):
    """Exponential rampup from https://arxiv.org/abs/1610.02242 (matches SSL4MIS utils/ramps.py)."""
    import math
    if rampup_length == 0:
        return 1.0
    current = min(max(float(current), 0.0), float(rampup_length))
    phase = 1.0 - current / float(rampup_length)
    return math.exp(-5.0 * phase * phase)


def get_current_consistency_weight(epoch, consistency, rampup):
    return consistency * sigmoid_rampup(epoch, rampup)


def update_ema_variables(model, ema_model, alpha, global_step):
    alpha = min(1 - 1 / (global_step + 1), alpha)
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_(1 - alpha, param.data)


def train(args):
    set_seed(args.seed)
    _install_net_factory()
    from networks.net_factory import net_factory

    num_classes = 2
    patch_size = (256, 256)

    def create_model(ema=False):
        net = net_factory(net_type="unet", in_chns=1, class_num=num_classes, ema=ema)
        return net

    model = create_model()
    ema_model = create_model(ema=True)

    split_dir = SPLITS / args.dataset / f"seed{args.seed}"
    os.environ["SEMI_CFG"] = json.dumps({
        "root": str(DATA / args.dataset),
        "split_dir": str(split_dir),
        "ratio_tag": args.ratio,
        "dataset": args.dataset,
    })

    def worker_init_fn(worker_id):
        random.seed(args.seed + worker_id)

    from dataloaders.dataset import RandomGenerator
    db_train = PNGBaseDataSets(split="train", transform=transforms.Compose([RandomGenerator(list(patch_size))]))
    db_val = PNGBaseDataSets(split="val")

    n_labeled = len([x for x in (split_dir / f"labeled_{args.ratio}.txt").read_text(encoding="utf-8").splitlines() if x])
    total = len(db_train)
    labeled_idxs = list(range(0, n_labeled))
    unlabeled_idxs = list(range(n_labeled, total))

    from dataloaders.dataset import TwoStreamBatchSampler
    batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, args.batch, args.batch - args.labeled_bs)
    trainloader = DataLoader(db_train, batch_sampler=batch_sampler, num_workers=4,
                             pin_memory=True, worker_init_fn=worker_init_fn)
    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1)

    model.train()
    ema_model.train()  # keep dropout active for MC-dropout sampling

    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=0.0001)
    ce_loss = _deterministic_ce()

    out_dir = args.out_dir
    writer = SummaryWriter(str(out_dir / "log"))
    logging.info(f"{len(trainloader)} iterations per epoch")

    test_single_volume = build_eval(patch_size)

    iter_num = 0
    max_epoch = args.iters // len(trainloader) + 1
    best_performance = 0.0
    T = 8  # MC-dropout samples (official UA-MT)

    # ---- 断点续训：若存在 checkpoint 则恢复 ----
    resume_path = out_dir / "resume_checkpoint.pth"
    if resume_path.exists():
        ckpt = torch.load(str(resume_path), map_location="cuda", weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema_model.load_state_dict(ckpt["ema_model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        iter_num = int(ckpt["iter_num"])
        best_performance = float(ckpt["best_performance"])
        logging.info(f"恢复断点: iter_num={iter_num}, best_dice={best_performance:.4f}")
    resume_epoch = iter_num // len(trainloader)
    resume_iter_in_epoch = iter_num % len(trainloader)

    for epoch_num in tqdm(range(resume_epoch, max_epoch), ncols=70):
        for i, sampled_batch in enumerate(trainloader):
            if epoch_num == resume_epoch and i < resume_iter_in_epoch:
                continue
            volume_batch, label_batch = sampled_batch["image"], sampled_batch["label"]
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()
            unlabeled_volume_batch = volume_batch[args.labeled_bs:]

            noise = torch.clamp(torch.randn_like(unlabeled_volume_batch) * 0.1, -0.2, 0.2)
            ema_inputs = unlabeled_volume_batch + noise

            outputs = model(volume_batch)
            outputs_soft = torch.softmax(outputs, dim=1)

            # ---- MC-dropout uncertainty estimation (UA-MT core) ----
            with torch.no_grad():
                preds = []
                for _ in range(T):
                    ema_inputs_t = unlabeled_volume_batch + torch.clamp(
                        torch.randn_like(unlabeled_volume_batch) * 0.1, -0.2, 0.2)
                    preds.append(torch.softmax(ema_model(ema_inputs_t), dim=1))
                preds = torch.stack(preds, dim=0)  # (T, B, C, H, W)
                preds_mean = torch.mean(preds, dim=0)  # (B, C, H, W)
                ema_output = ema_model(ema_inputs)  # (B, C, H, W) for consistency target
                uncertainty = -1.0 * torch.sum(preds_mean * torch.log(preds_mean + 1e-6),
                                               dim=1, keepdim=True)  # (B,1,H,W)
            # ---- end MC-dropout ----

            loss_seg = ce_loss(outputs[:args.labeled_bs], label_batch[:args.labeled_bs].long())
            loss_seg_dice = dice_loss(outputs_soft[:args.labeled_bs, 1, :, :],
                                      label_batch[:args.labeled_bs] == 1)
            supervised_loss = 0.5 * (loss_seg + loss_seg_dice)

            consistency_weight = get_current_consistency_weight(iter_num // 150, args.consistency, args.rampup)
            consistency_dist = F.softmax(outputs[args.labeled_bs:], dim=1) - F.softmax(ema_output, dim=1)
            consistency_dist = torch.mean(consistency_dist ** 2, dim=1, keepdim=True)  # (B,1,H,W)
            threshold = (0.75 + 0.25 * sigmoid_rampup(iter_num, args.iters)) * np.log(2)
            mask = (uncertainty < threshold).float()
            consistency_dist = torch.sum(mask * consistency_dist) / (2 * torch.sum(mask) + 1e-16)
            consistency_loss = consistency_weight * consistency_dist

            loss = supervised_loss + consistency_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            update_ema_variables(model, ema_model, args.ema_decay, iter_num)

            lr_ = args.lr * (1.0 - iter_num / args.iters) ** 0.9
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr_

            iter_num += 1
            writer.add_scalar("uncertainty/mean", uncertainty[0, 0].mean(), iter_num)
            writer.add_scalar("uncertainty/mask_per", torch.sum(mask) / mask.numel(), iter_num)
            writer.add_scalar("loss/loss", loss, iter_num)
            writer.add_scalar("loss/loss_seg", loss_seg, iter_num)
            writer.add_scalar("train/consistency_loss", consistency_loss, iter_num)

            logging.info("iteration %d : loss : %f cons_dist: %f, weight: %f" %
                         (iter_num, loss.item(), consistency_dist.item(), consistency_weight))

            if iter_num % 1000 == 0:
                torch.save({
                    "model": model.state_dict(),
                    "ema_model": ema_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "iter_num": iter_num,
                    "best_performance": float(best_performance),
                }, str(resume_path))

            if iter_num % 200 == 0:
                model.eval()
                metric_list = 0.0
                for sampled_batch in valloader:
                    metric_i = test_single_volume(sampled_batch["image"], sampled_batch["label"],
                                                  model, classes=num_classes)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_val)
                performance = np.mean(metric_list, axis=0)[0]
                if performance > best_performance:
                    best_performance = performance
                    torch.save(model.state_dict(), str(out_dir / "best_model.pth"))
                logging.info("iteration %d : mean_dice : %f" % (iter_num, performance))
                model.train()

            if iter_num >= args.iters:
                break
        if iter_num >= args.iters:
            break

    writer.close()
    if resume_path.exists():
        resume_path.unlink()  # 训练正常完成，清理续训 checkpoint
    logging.info("training finished")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["BUSI", "DDTI", "TN3K", "BUSI-WHU"], required=True)
    ap.add_argument("--ratio", choices=["10", "20"], required=True)
    ap.add_argument("--iters", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--labeled_bs", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--consistency", type=float, default=0.1)
    ap.add_argument("--rampup", type=float, default=200.0)
    ap.add_argument("--ema_decay", type=float, default=0.99)
    ap.add_argument("--tag", default="seedfix-r1")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    split_dir = SPLITS / args.dataset / f"seed{args.seed}"
    n_labeled = len([x for x in (split_dir / f"labeled_{args.ratio}.txt").read_text(encoding="utf-8").splitlines() if x])
    out_dir = RESULT / args.dataset / f"{args.ratio}pct" / f"seed{args.seed}" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir = out_dir

    if args.dry_run:
        os.environ["SEMI_CFG"] = json.dumps({"root": str(DATA / args.dataset),
                                             "split_dir": str(split_dir),
                                             "ratio_tag": args.ratio,
                                             "dataset": args.dataset})
        db = PNGBaseDataSets(split="train")
        s = db[0]
        print(json.dumps({"status": "ready", "output": str(out_dir), "train": len(db),
                          "n_labeled": n_labeled, "img_shape": list(np.asarray(s["image"]).shape),
                          "label_shape": list(np.asarray(s["label"]).shape)}, ensure_ascii=False))
        return

    logging.basicConfig(filename=str(out_dir / "train.log"), level=logging.INFO,
                        format="[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(f"UA-MT dataset={args.dataset} ratio={args.ratio} labeled={n_labeled} "
                 f"batch={args.batch} iters={args.iters}")

    (out_dir / "config.json").write_text(json.dumps({
        "method": "UA-MT", "paper": "MICCAI 2019", "dataset": args.dataset,
        "ratio": f"{args.ratio}%", "n_labeled": n_labeled,
        "batch": args.batch, "labeled_bs": args.labeled_bs, "iters": args.iters,
        "lr": args.lr, "consistency": args.consistency, "rampup": args.rampup, "ema_decay": args.ema_decay,
        "seed": args.seed, "split_dir": str(split_dir),
        "input": [256, 256], "arch": "UNet(in_chns=1, class_num=2) + EMA teacher",
        "mc_dropout": "T=8, uncertainty=predictive entropy, threshold=(0.75+0.25*rampup)*log2",
        "note": "UA-MT official is 3D V-Net (LA); this is the faithful 2D re-implementation "
                "matching the project's SSL4MIS-based MeanTeacher infrastructure.",
        "reproducibility": reproducibility_config(args.seed),
        "code_fingerprint": code_fingerprint([
            Path(__file__), CODE / "networks" / "unet.py", PROJECT / "semi" / "common.py"]),
        "outer_split_manifest_sha256": sha256_file(PROJECT / "SPLIT_MANIFEST.json"),
        "subset_split_info_sha256": sha256_file(split_dir / "split_info.json"),
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    train(args)


if __name__ == "__main__":
    main()
