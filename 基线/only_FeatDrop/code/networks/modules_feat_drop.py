# -*- coding: utf-8 -*-
"""Innovation #6: Bottleneck Dual-Mask Feature Perturbation Stream (FeatDrop-Stream).

Passes both clean encoder features and structured (Channel Dropout + Spatial DropBlock)
perturbed deep features [x3, x4] through the SAME shared decoder during self-training,
with zero extra BN/parameters and zero inference overhead.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualMaskFeaturePerturb(nn.Module):
    def __init__(self, chan_drop: float = 0.25, block_size: int = 3, block_drop: float = 0.15):
        super().__init__()
        self.chan_drop = nn.Dropout2d(p=chan_drop)
        self.block_size = block_size
        self.block_drop = block_drop

    def _dropblock(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.block_drop <= 0.0:
            return x
        b, c, h, w = x.shape
        gamma = self.block_drop / max(1.0, float(self.block_size ** 2))
        seed_mask = (torch.rand((b, 1, h, w), device=x.device) < gamma).float()
        pad = self.block_size // 2
        block_mask = 1.0 - F.max_pool2d(seed_mask, kernel_size=self.block_size, stride=1, padding=pad)
        norm = block_mask.numel() / (block_mask.sum() + 1e-6)
        return x * block_mask * norm

    def forward(self, features: list) -> list:
        if not self.training:
            return features
        x0, x1, x2, x3, x4 = features
        p3 = self._dropblock(self.chan_drop(x3))
        p4 = self._dropblock(self.chan_drop(x4))
        return [x0, x1, x2, p3, p4]
