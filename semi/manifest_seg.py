"""Manifest-backed 2-D segmentation datasets for adapted comparison methods."""

import csv
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


IMAGENET_MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def read_manifest(path):
    return [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def _resize(image, size, *, mask=False):
    interpolation = Image.NEAREST if mask else Image.BILINEAR
    return image.resize((size, size), interpolation)


def _medical_augment(image, mask, size):
    if random.random() < 0.5:
        image = ImageOps.mirror(image)
        if mask is not None:
            mask = ImageOps.mirror(mask)
    if random.random() < 0.5:
        image = ImageOps.flip(image)
        if mask is not None:
            mask = ImageOps.flip(mask)
    k = random.randrange(4)
    if k:
        image = image.rotate(90 * k)
        if mask is not None:
            mask = mask.rotate(90 * k)
    return _resize(image, size), (_resize(mask, size, mask=True) if mask is not None else None)


def _cps_augment(image, mask, size):
    scale = random.choice((0.5, 0.75, 1.0, 1.5, 1.75, 2.0))
    w, h = image.size
    scaled_w = max(1, int(round(w * scale)))
    scaled_h = max(1, int(round(h * scale)))
    image = image.resize((scaled_w, scaled_h), Image.BILINEAR)
    if mask is not None:
        mask = mask.resize((scaled_w, scaled_h), Image.NEAREST)
    pad_w = max(0, size - scaled_w)
    pad_h = max(0, size - scaled_h)
    if pad_w or pad_h:
        image = ImageOps.expand(image, border=(0, 0, pad_w, pad_h), fill=0)
        if mask is not None:
            mask = ImageOps.expand(mask, border=(0, 0, pad_w, pad_h), fill=0)
    max_x = max(0, image.size[0] - size)
    max_y = max(0, image.size[1] - size)
    x0 = random.randint(0, max_x) if max_x else 0
    y0 = random.randint(0, max_y) if max_y else 0
    box = (x0, y0, x0 + size, y0 + size)
    image = image.crop(box)
    if mask is not None:
        mask = mask.crop(box)
    if random.random() < 0.5:
        image = ImageOps.mirror(image)
        if mask is not None:
            mask = ImageOps.mirror(mask)
    return image, mask


class ManifestSegDataset(Dataset):
    """Read fixed filename manifests without touching masks for unlabeled samples."""

    def __init__(self, root, names, *, split="train", image_size=256,
                 read_mask=True, augment=None, channels=1, imagenet_normalize=False):
        self.root = Path(root)
        self.names = list(names)
        self.split = split
        self.image_size = int(image_size)
        self.read_mask = bool(read_mask)
        self.augment = augment
        self.channels = int(channels)
        self.imagenet_normalize = bool(imagenet_normalize)
        if self.channels not in (1, 3):
            raise ValueError("channels must be 1 or 3")
        self.is_buswhu = (self.root.name == "BUSI-WHU") or (self.root / "train" / "metadata.csv").is_file()
        self._mask_map = self._load_buswhu_mask_map() if self.is_buswhu else {}

    def _load_buswhu_mask_map(self):
        mapping = {}
        for sp in ("train", "validation", "test"):
            meta = self.root / sp / "metadata.csv"
            if not meta.is_file():
                continue
            with meta.open(encoding="utf-8-sig") as f:
                for row in csv.DictReader(f):
                    mapping[Path(row["image_file_name"]).name] = Path(row["mask_file_name"]).name
        return mapping

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        split_dir = "validation" if (self.is_buswhu and self.split == "val") else self.split
        img_dir = "images" if self.is_buswhu else "img"
        mask_dir = "masks" if self.is_buswhu else "mask"
        image_path = self.root / split_dir / img_dir / name
        image = Image.open(image_path).convert("L")
        original_size = (image.height, image.width)
        mask = None
        if self.read_mask:
            mask_name = self._mask_map.get(name, name) if self.is_buswhu else name
            mask_path = self.root / split_dir / mask_dir / mask_name
            mask = Image.open(mask_path).convert("L")

        if self.augment == "medical":
            image, mask = _medical_augment(image, mask, self.image_size)
        elif self.augment == "cps":
            image, mask = _cps_augment(image, mask, self.image_size)
        else:
            image = _resize(image, self.image_size)

        array = np.asarray(image, dtype=np.float32) / 255.0
        if self.channels == 1:
            array = array[None]
        else:
            array = np.repeat(array[None], 3, axis=0)
            if self.imagenet_normalize:
                array = (array - IMAGENET_MEAN) / IMAGENET_STD
        sample = {
            "image": torch.from_numpy(np.ascontiguousarray(array)),
            "name": name,
            "original_size": torch.tensor(original_size, dtype=torch.int64),
        }
        if mask is not None:
            mask_array = (np.asarray(mask, dtype=np.uint8) >= 128).astype(np.int64)
            sample["label"] = torch.from_numpy(np.ascontiguousarray(mask_array))
        return sample


def make_loader(dataset, *, batch_size, shuffle, seed, drop_last=False):
    generator = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True,
        drop_last=drop_last,
        generator=generator,
    )


def forever(loader):
    while True:
        yield from loader
