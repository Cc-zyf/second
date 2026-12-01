# -*- coding: utf-8 -*-
"""Innovation 1: Multi-Scale Local-Surrounding Differential Block (MLSD).

Enhances lesion-to-surrounding tissue discriminability in ultrasound decoding by
contrasting a fine-grained local detail stream against a multi-dilation
surrounding context pyramid through dual spatial-channel gating.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1, dilation=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class MLSDBlock(nn.Module):
    """Multi-Scale Local-Surrounding Differential feature enhancement block.

    Inputs:
        x: Decoder feature map of shape (B, C, H, W).
    Outputs:
        f_enh: Contrast-enhanced feature map of shape (B, C, H, W).
    """

    def __init__(self, channels: int, variant: str = "rich"):
        super().__init__()
        assert variant in ("rich", "simple")
        self.channels = channels
        self.variant = variant
        mid = max(channels // 2, 16)

        # 1. Local detail stream (preserves crisp boundary & internal texture)
        self.local_stream = nn.Sequential(
            _ConvBNAct(channels, channels, kernel_size=1, padding=0),
            _ConvBNAct(channels, channels, kernel_size=3, padding=1),
        )

        # 2. Multi-scale surrounding context pyramid
        if variant == "rich":
            self.sur_d2 = _ConvBNAct(channels, mid, kernel_size=3, padding=2, dilation=2)
            self.sur_d4 = _ConvBNAct(channels, mid, kernel_size=3, padding=4, dilation=4)
            self.sur_pool = nn.Sequential(
                nn.AvgPool2d(kernel_size=9, stride=1, padding=4),
                _ConvBNAct(channels, mid, kernel_size=1, padding=0),
            )
            self.sur_fuse = _ConvBNAct(mid * 3, channels, kernel_size=1, padding=0)
        else:
            self.sur_simple = _ConvBNAct(channels, channels, kernel_size=3, padding=3, dilation=3)

        # 3. Differential spatial gate & channel affinity gate
        self.sp_gate = nn.Sequential(
            _ConvBNAct(channels * 2, mid, kernel_size=3, padding=1),
            nn.Conv2d(mid, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        ch_hidden = max(channels // 2, 8)
        self.ch_gate = nn.Sequential(
            nn.Conv2d(channels, ch_hidden, kernel_size=1, bias=True),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(ch_hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f_loc = self.local_stream(x)
        if self.variant == "rich":
            s1 = self.sur_d2(x)
            s2 = self.sur_d4(x)
            s3 = self.sur_pool(x)
            f_sur = self.sur_fuse(torch.cat([s1, s2, s3], dim=1))
        else:
            f_sur = self.sur_simple(x)

        diff = f_loc - f_sur
        g_sp = self.sp_gate(torch.cat([diff, f_loc], dim=1))
        if self.variant == "rich":
            g_ch = self.ch_gate(F.adaptive_avg_pool2d(f_loc + f_sur, 1))
            f_mod = self.out_proj(g_ch * (g_sp * diff + f_loc))
        else:
            f_mod = self.out_proj(g_sp * diff + f_loc)

        return x + self.gamma * f_mod
