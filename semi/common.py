#!/usr/bin/env python3
"""对比方法共用的数据/评测组件（SSL4MIS 系、BCP 系都使用同一套接口）。

通过环境变量 SEMI_CFG 传入配置：
    {"root": ".../数据集/当前/BUSI", "split_dir": ".../seed1337", "ratio_tag": "10"}

数据集行为：
- split="train"：样本顺序 = 有标注样本 + 无标注样本（前 n_labeled 个为有标注）
- 训练时索引 >= n_labeled 的样本返回全零 mask，GT 文件根本不会被打开
"""

import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage
from torch.utils.data import Dataset


def dice_iou_hd95(pred, gt):
    """pred/gt: 二值 numpy。HD95 用欧氏距离变换的 95 分位。"""
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = np.logical_and(pred, gt).sum()
    s = pred.sum() + gt.sum()
    dice = 1.0 if s == 0 else 2.0 * inter / s
    union = np.logical_or(pred, gt).sum()
    iou = 1.0 if union == 0 else inter / union
    if pred.sum() == 0 or gt.sum() == 0:
        hd95 = (0.0 if pred.sum() == gt.sum() else
                float(np.hypot(pred.shape[0], pred.shape[1])))
    else:
        pred_surface = np.logical_xor(pred, ndimage.binary_erosion(pred))
        gt_surface = np.logical_xor(gt, ndimage.binary_erosion(gt))
        dt_pred_surface = ndimage.distance_transform_edt(~pred_surface)
        dt_gt_surface = ndimage.distance_transform_edt(~gt_surface)
        distances = np.hstack([
            dt_gt_surface[pred_surface],
            dt_pred_surface[gt_surface],
        ])
        hd95 = float(np.percentile(distances, 95))
    return dice, iou, hd95


def build_eval(patch_size):
    """返回与原仓库 test_single_volume 兼容的调用签名，结果格式 [[dice, hd95]]。"""

    def test_single_volume(image, label, net, classes=2, patch_size_=None):
        net.eval()
        img = image[0].cpu().numpy() if image.dim() == 4 else image.cpu().numpy()
        gt = label[0].cpu().numpy() if label.dim() == 3 else label.cpu().numpy()
        img = img.reshape(img.shape[-2], img.shape[-1]).astype(np.float32)
        gt = (gt >= 0.5) if gt.max() <= 1 else (gt >= 128)
        gt = gt.astype(np.uint8)

        img_r = np.array(Image.fromarray(img).resize(tuple(patch_size), Image.BILINEAR), dtype=np.float32)
        x = torch.from_numpy(img_r).unsqueeze(0).unsqueeze(0).cuda()
        with torch.no_grad():
            out = net(x)
            pred = torch.argmax(torch.softmax(out, dim=1), dim=1)[0].cpu().numpy().astype(np.uint8)
        if pred.shape != gt.shape:
            pred = ndimage.zoom(pred, (gt.shape[0] / pred.shape[0], gt.shape[1] / pred.shape[1]), order=0)
            pred = (pred >= 0.5).astype(np.uint8)
        d, _, hd = dice_iou_hd95(pred, gt)
        return [[float(d), float(hd)]]

    return test_single_volume


class PNGBaseDataSets(Dataset):
    def __init__(self, base_dir=None, split="train", num=None, transform=None,
                 ops_weak=None, ops_strong=None, **kwargs):
        cfg = json.loads(os.environ["SEMI_CFG"])
        self.root = Path(cfg["root"])
        self.split_dir = Path(cfg["split_dir"])
        self.ratio_tag = cfg["ratio_tag"]
        self.split = split
        self.transform = transform

        # BUSI-WHU uses images/ masks/ validation/ and different image/mask
        # filenames resolved via metadata.csv. Other datasets use img/ mask/ val/
        # with same-name masks.
        self.is_buswhu = cfg.get("dataset", "") == "BUSI-WHU"
        if self.is_buswhu:
            self._mask_map = self._load_buswhu_mask_map()

        if split == "train":
            lab = [x for x in (self.split_dir / f"labeled_{self.ratio_tag}.txt").read_text(encoding="utf-8").splitlines() if x]
            unl = [x for x in (self.split_dir / f"unlabeled_{self.ratio_tag}.txt").read_text(encoding="utf-8").splitlines() if x]
            self.sample_list = lab + unl
            self.n_labeled = len(lab)
        else:
            self.sample_list = [x for x in (self.split_dir / f"{split}.txt").read_text(encoding="utf-8").splitlines() if x]
            self.n_labeled = len(self.sample_list)

        if num is not None and split == "train":
            self.sample_list = self.sample_list[:num]

    def _split_dirname(self):
        """Directory name under root for the current split."""
        if self.split == "train":
            return "train"
        if self.split == "val":
            return "validation" if self.is_buswhu else "val"
        return self.split

    def _image_dirname(self):
        return "images" if self.is_buswhu else "img"

    def _mask_dirname(self):
        return "masks" if self.is_buswhu else "mask"

    def _load_buswhu_mask_map(self):
        """Build image-filename -> mask-filename from the per-split metadata.csv."""
        import csv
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
        # All three upstream methods expect normalized float images. Keeping PNG
        # values at 0..255 made ABD's ColorJitter strong branch saturate to 0..1
        # while the weak branch stayed at 0..255, causing model2 collapse.
        img = (np.array(Image.open(self.root / src / self._image_dirname() / name).convert("L"),
                        dtype=np.float32) / 255.0)

        if self.split == "train" and idx >= self.n_labeled:
            label = np.zeros(img.shape, dtype=np.uint8)     # 无标注：不读 GT
        else:
            mask_name = self._mask_map.get(name, name) if self.is_buswhu else name
            m = np.array(Image.open(self.root / src / self._mask_dirname() / mask_name).convert("L"))
            label = (m >= 128).astype(np.uint8)

        sample = {"image": img, "label": label}
        if self.split == "train" and self.transform is not None:
            sample = self.transform(sample)
        sample["idx"] = idx
        return sample


def install_dataset_patch(module, dataset_class=PNGBaseDataSets):
    """把目标仓库 dataloaders.dataset 的 BaseDataSets 换成 PNG 版本。"""
    module.BaseDataSets = dataset_class
