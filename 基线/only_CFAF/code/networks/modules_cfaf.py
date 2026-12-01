# -*- coding: utf-8 -*-
"""Innovation 2: Cross-Scale Bidirectional Guidance & Feature-Arbitrated Fusion Head (CFAF).

Couples coarse semantic context (d2, 64x64) and fine boundary detail (d4, 256x256)
via bidirectional feature guidance, then arbitrates multi-scale predictions with
decoded features and a disagreement-driven signed residual rectification term.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class CFAFHead(nn.Module):
    """Cross-Scale Bidirectional Guidance & Feature-Arbitrated Fusion Head."""

    def __init__(self, coarse_ch: int = 64, fine_ch: int = 16, mid_ch: int = 16,
                 num_classes: int = 2, variant: str = "rich"):
        super().__init__()
        assert variant in ("rich", "simple")
        self.variant = variant
        self.coarse_proj = _ConvBNAct(coarse_ch, mid_ch, kernel_size=1, padding=0)
        self.fine_proj = _ConvBNAct(fine_ch, mid_ch, kernel_size=1, padding=0)

        if variant == "rich":
            self.c2f_gate = nn.Sequential(
                _ConvBNAct(mid_ch, mid_ch, kernel_size=3, padding=1),
                nn.Conv2d(mid_ch, 1, kernel_size=1, bias=True),
                nn.Sigmoid(),
            )
            self.f2c_comp = _ConvBNAct(mid_ch, mid_ch, kernel_size=3, padding=1)

        self.head_c = nn.Conv2d(mid_ch, num_classes, kernel_size=3, padding=1)
        self.head_f = nn.Conv2d(mid_ch, num_classes, kernel_size=3, padding=1)

        joint_ch = mid_ch * 2 + 3
        self.route_gate = nn.Sequential(
            _ConvBNAct(joint_ch, mid_ch, kernel_size=3, padding=1),
            nn.Conv2d(mid_ch, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.res_head = nn.Sequential(
            _ConvBNAct(joint_ch, mid_ch, kernel_size=3, padding=1),
            nn.Conv2d(mid_ch, num_classes, kernel_size=1, bias=True),
        )
        self.gamma = nn.Parameter(torch.tensor(0.1))

    def forward(self, d_coarse: torch.Tensor, d_fine: torch.Tensor, return_aux: bool = False):
        f_f = self.fine_proj(d_fine)
        f_c = F.interpolate(
            self.coarse_proj(d_coarse),
            size=f_f.shape[-2:],
            mode="bilinear",
            align_corners=True,
        )

        if self.variant == "rich":
            a_c2f = self.c2f_gate(f_c)
            f_f_guided = f_f * (1.0 + a_c2f)
            f_c_guided = f_c + self.f2c_comp(f_f)
        else:
            f_f_guided = f_f
            f_c_guided = f_c

        z_c = self.head_c(f_c_guided)
        z_f = self.head_f(f_f_guided)

        p_c = torch.softmax(z_c, dim=1)[:, 1:2]
        p_f = torch.softmax(z_f, dim=1)[:, 1:2]
        dis = torch.abs(p_c - p_f)

        joint = torch.cat([f_f_guided, f_c_guided, p_c, p_f, dis], dim=1)
        alpha = self.route_gate(joint)
        if self.variant == "rich":
            delta_z = self.res_head(joint) * (0.5 + dis)
            z_fuse = alpha * z_c + (1.0 - alpha) * z_f + self.gamma * delta_z
        else:
            z_fuse = alpha * z_c + (1.0 - alpha) * z_f

        if return_aux:
            return z_fuse, z_c, z_f
        return z_fuse
