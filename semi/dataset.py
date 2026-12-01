#!/usr/bin/env python3
"""统一半监督数据层：读 semi_supervised_splits/*/seed*/ 清单，输出训练张量。

三个数据集共用：
- 图像：BUSI 为 RGB，DDTI/TN3K 为灰度，统一按 in_channels 决定转 3 通道或 1 通道
- 掩膜：统一 `>=128` 二值化（TN3K 的 mask 是 JPG，存在 1~254 的压缩噪声）
- 有标注模式返回 (img, mask)；无标注模式返回 img（不构造、不读取 mask 路径）
"""

from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# 灰度超声用固定统计量（与 SSL4MIS 系一致：0.5 / 0.5 的简化版）
GRAY_MEAN = 0.5
GRAY_STD = 0.5


class SemiManifestDataset(Dataset):
    """按清单读取一个 split。

    Args:
        data_root: 数据集根目录，例如 数据集/当前/BUSI
        manifest:  清单文件（纯文件名，一行一个）
        split:     train / val / test
        labeled:   True 返回 (img, mask)；False 只返回 img
        size:      输出尺寸 (H, W)
        in_channels: 1 或 3
        train:     是否启用随机增强
        mean/std:  归一化参数
    """

    def __init__(
        self,
        data_root,
        manifest,
        split="train",
        labeled=True,
        size=(256, 256),
        in_channels=3,
        train=False,
        mean=IMAGENET_MEAN,
        std=IMAGENET_STD,
    ):
        self.root = Path(data_root)
        self.split = split
        self.labeled = labeled
        self.size = size if isinstance(size, (tuple, list)) else (size, size)
        self.in_channels = in_channels
        self.train = train
        self.mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)

        self.ids = [line.strip() for line in Path(manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
        if not self.ids:
            raise ValueError(f"空清单: {manifest}")

        self.img_dir = self.root / split / "img"
        self.mask_dir = self.root / split / "mask"
        missing = [n for n in self.ids if not (self.img_dir / n).is_file()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} 张图像不存在, 例如 {missing[0]}")

    def __len__(self):
        return len(self.ids)

    def _load_image(self, path):
        img = Image.open(path)
        img = img.convert("RGB" if self.in_channels == 3 else "L")
        if img.size != (self.size[1], self.size[0]):
            img = img.resize((self.size[1], self.size[0]), Image.BILINEAR)
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if arr.ndim == 2:
            arr = arr[None]
        else:
            arr = arr.transpose(2, 0, 1)
        return torch.from_numpy(arr)

    def _load_mask(self, path):
        m = Image.open(path).convert("L")
        if m.size != (self.size[1], self.size[0]):
            m = m.resize((self.size[1], self.size[0]), Image.NEAREST)
        arr = np.asarray(m, dtype=np.uint8)
        return torch.from_numpy((arr >= 128).astype(np.int64))

    def __getitem__(self, idx):
        name = self.ids[idx]
        img = self._load_image(self.img_dir / name)
        if self.in_channels == 1:
            mean, std = torch.tensor(GRAY_MEAN), torch.tensor(GRAY_STD)
        else:
            mean, std = self.mean, self.std

        if self.train:
            if torch.rand(1).item() < 0.5:
                img = torch.flip(img, dims=[-1])
                if self.labeled:
                    mask = self._load_mask(self.mask_dir / name)
                    return (img - mean) / std, torch.flip(mask, dims=[-1])
                return (img - mean) / std

        if not self.labeled:
            return (img - mean) / std

        mask = self._load_mask(self.mask_dir / name)
        return (img - mean) / std, mask


def build_loader(data_root, manifest, split="train", labeled=True, size=256, in_channels=3,
                 train=False, batch_size=4, num_workers=4, shuffle=None, drop_last=None):
    ds = SemiManifestDataset(data_root, manifest, split=split, labeled=labeled, size=size,
                             in_channels=in_channels, train=train)
    if shuffle is None:
        shuffle = train
    if drop_last is None:
        drop_last = train
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
        pin_memory=True, drop_last=drop_last,
    )
