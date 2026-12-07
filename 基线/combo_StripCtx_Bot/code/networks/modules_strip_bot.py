# -*- coding: utf-8 -*-
"""Zero-Init Multi-Direction Bottleneck Strip Context Block (StripCtx-Bot).

Captures horizontal (1 x k) and vertical (k x 1) long-range directional context at the
16x16 encoder bottleneck using GroupNorm + strictly zero-initialized output residual,
guaranteeing step-0 equivalence to the underlying DualStrong + DACR backbone.
"""

import torch
import torch.nn as nn


class ZeroInitStripContextBlock(nn.Module):
    def __init__(self, channels: int = 256, mid_ch: int = 64, k: int = 7):
        super().__init__()
        pad = k // 2
        self.compress = nn.Sequential(
            nn.Conv2d(channels, mid_ch, kernel_size=1, bias=True),
            nn.GroupNorm(8, mid_ch),
            nn.LeakyReLU(inplace=True),
        )
        self.conv_h = nn.Conv2d(mid_ch, mid_ch, kernel_size=(1, k), padding=(0, pad), groups=mid_ch, bias=True)
        self.conv_v = nn.Conv2d(mid_ch, mid_ch, kernel_size=(k, 1), padding=(pad, 0), groups=mid_ch, bias=True)
        self.fuse_norm = nn.Sequential(
            nn.GroupNorm(8, mid_ch),
            nn.LeakyReLU(inplace=True),
        )
        self.res_proj = nn.Conv2d(mid_ch, channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.res_proj.weight)
        nn.init.zeros_(self.res_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.compress(x)
        h = self.fuse_norm(self.conv_h(h) + self.conv_v(h))
        return x + self.res_proj(h)
