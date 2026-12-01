# -*- coding: utf-8 -*-
"""Truly complementary Dual-Path Context & Detail UNet modules (DC-UNet).

Architecture:
  - Path-D (DetailDecoder): standard UNet decoder receiving full skips [x0, x1, x2, x3, x4]
    to recover fine/low-contrast lesion boundaries.
  - Path-C (ContextDecoder): structurally asymmetric decoder that blocks shallow skips x0/x1
    and aggregates deep semantics [x2, x3, x4] through an ASPPContext block + feature dropout
    + bilinear smooth upsampling to suppress surrounding tissue / shadow over-segmentation.
  - Strictly NO cross-feature mixing before independent logits (z_d, z_c) are predicted.
  - DualPathFusionHead: supports "fixed_avg" (ablation Row 2) and feature-guided convex
    routing "gated" (ablation Row 3).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBNLeaky(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3, padding: int = 1, dilation: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, dilation=dilation, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _ContextConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            _ConvBNLeaky(in_ch, out_ch, kernel_size=3, padding=1),
            _ConvBNLeaky(out_ch, out_ch, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class ASPPContext(nn.Module):
    """Lightweight multi-scale dilated context aggregator on coarse decoder features (64x64)."""

    def __init__(self, in_ch: int = 64, out_ch: int = 32, dropout_p: float = 0.15):
        super().__init__()
        b_ch = max(16, out_ch // 2)
        self.b1 = _ConvBNLeaky(in_ch, b_ch, kernel_size=1, padding=0, dilation=1)
        self.b2 = _ConvBNLeaky(in_ch, b_ch, kernel_size=3, padding=2, dilation=2)
        self.b3 = _ConvBNLeaky(in_ch, b_ch, kernel_size=3, padding=4, dilation=4)
        self.pool_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_ch, b_ch, kernel_size=1, bias=True),
            nn.LeakyReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            _ConvBNLeaky(b_ch * 4, out_ch, kernel_size=1, padding=0),
            nn.Dropout2d(dropout_p) if dropout_p > 0.0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        p = F.interpolate(self.pool_proj(x), size=(h, w), mode="bilinear", align_corners=True)
        out = torch.cat([self.b1(x), self.b2(x), self.b3(x), p], dim=1)
        return self.fuse(out)


class ContextDecoder(nn.Module):
    """Structurally asymmetric Context Path (Path-C): blocks shallow skips x0 & x1."""

    def __init__(self, ft_chns, num_classes: int = 2, dropout_p: float = 0.15):
        super().__init__()
        c2, c3, c4 = ft_chns[2], ft_chns[3], ft_chns[4]
        c0 = ft_chns[0]

        self.c_up1_proj = nn.Conv2d(c4, c3, kernel_size=1, bias=True)
        self.c_up1_conv = _ContextConvBlock(c3 * 2, c3)

        self.c_up2_proj = nn.Conv2d(c3, c2, kernel_size=1, bias=True)
        self.c_up2_conv = _ContextConvBlock(c2 * 2, c2)

        self.aspp = ASPPContext(c2, 32, dropout_p=dropout_p)
        self.up_smooth1 = _ConvBNLeaky(32, 24, kernel_size=3, padding=1)
        self.up_smooth2 = _ConvBNLeaky(24, c0, kernel_size=3, padding=1)
        self.head_c = nn.Conv2d(c0, num_classes, kernel_size=3, padding=1, bias=True)

    def forward(self, x2: torch.Tensor, x3: torch.Tensor, x4: torch.Tensor):
        c = F.interpolate(self.c_up1_proj(x4), size=x3.shape[-2:], mode="bilinear", align_corners=True)
        c = self.c_up1_conv(torch.cat([x3, c], dim=1))

        c = F.interpolate(self.c_up2_proj(c), size=x2.shape[-2:], mode="bilinear", align_corners=True)
        c = self.c_up2_conv(torch.cat([x2, c], dim=1))

        c = self.aspp(c)
        c = F.interpolate(c, scale_factor=2, mode="bilinear", align_corners=True)
        c = self.up_smooth1(c)
        c = F.interpolate(c, scale_factor=2, mode="bilinear", align_corners=True)
        f_c = self.up_smooth2(c)
        z_c = self.head_c(f_c)
        return f_c, z_c


class DualPathFusionHead(nn.Module):
    """Combines independent (f_d, z_d) and (f_c, z_c) via fixed_avg or gated convex routing."""

    def __init__(self, feat_ch: int = 16, num_classes: int = 2, fusion_mode: str = "gated"):
        super().__init__()
        assert fusion_mode in ("fixed_avg", "gated"), f"Unsupported fusion_mode: {fusion_mode}"
        self.fusion_mode = fusion_mode
        self.num_classes = num_classes
        if fusion_mode == "gated":
            joint_ch = feat_ch * 2 + 3
            gate_last = nn.Conv2d(feat_ch, 1, kernel_size=1, bias=True)
            nn.init.zeros_(gate_last.bias)
            self.route_gate = nn.Sequential(
                _ConvBNLeaky(joint_ch, feat_ch, kernel_size=3, padding=1),
                gate_last,
                nn.Sigmoid(),
            )
        else:
            self.route_gate = None

    def forward(
        self,
        f_d: torch.Tensor,
        z_d: torch.Tensor,
        f_c: torch.Tensor,
        z_c: torch.Tensor,
        return_aux: bool = False,
    ):
        if self.fusion_mode == "fixed_avg":
            z_fuse = 0.5 * (z_d + z_c)
            if return_aux:
                alpha = torch.full_like(z_d[:, :1], 0.5)
                return z_fuse, z_d, z_c, alpha
            return z_fuse

        p_d = F.softmax(z_d, dim=1)[:, 1:2]
        p_c = F.softmax(z_c, dim=1)[:, 1:2]
        dis = torch.abs(p_d - p_c)
        joint = torch.cat([f_d, f_c, p_d, p_c, dis], dim=1)
        alpha = self.route_gate(joint)
        z_fuse = alpha * z_d + (1.0 - alpha) * z_c
        if return_aux:
            return z_fuse, z_d, z_c, alpha
        return z_fuse
