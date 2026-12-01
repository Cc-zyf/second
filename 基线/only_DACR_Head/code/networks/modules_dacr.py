# -*- coding: utf-8 -*-
"""Innovation #7: Multi-Scale Dilated Context Zero-Init Range Refinement Head (DACR-Head).

Preserves original UNet coarse logits z_0 = out_conv(d4). Extracts large-receptive-field
context from deep decoder d2 (64x64) via dilated 3x3 branches (d=1, 3, 6) using GroupNorm
(avoiding small-batch BN drift), aligns with local detail d4 and coarse probability p_0,
and predicts a positive/negative logit residual delta_z via a STRICTLY ZERO-INITIALIZED
final 1x1 conv: z_final = z_0 + delta_z. Supervised solely by main BCP loss (aux=0).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _DilatedGNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dilation: int = 1):
        super().__init__()
        groups = 4 if out_ch % 4 == 0 else 1
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=dilation, dilation=dilation, bias=True),
            nn.GroupNorm(groups, out_ch),
            nn.LeakyReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DilatedContextRangeRefiner(nn.Module):
    def __init__(self, coarse_ch: int = 64, fine_ch: int = 16, ctx_ch: int = 16, num_classes: int = 2):
        super().__init__()
        b_ch = 8
        self.d1 = _DilatedGNAct(coarse_ch, b_ch, dilation=1)
        self.d3 = _DilatedGNAct(coarse_ch, b_ch, dilation=3)
        self.d6 = _DilatedGNAct(coarse_ch, b_ch, dilation=6)
        self.ctx_proj = nn.Sequential(
            nn.Conv2d(b_ch * 3, ctx_ch, kernel_size=1, bias=True),
            nn.GroupNorm(4, ctx_ch),
            nn.LeakyReLU(inplace=True),
        )

        joint_ch = fine_ch + ctx_ch + 1
        self.refine_body = _DilatedGNAct(joint_ch, fine_ch, dilation=1)
        self.res_out = nn.Conv2d(fine_ch, num_classes, kernel_size=1, bias=True)
        # Strictly zero-init final layer so step-0 output is 100% identical to vanilla UNet
        nn.init.zeros_(self.res_out.weight)
        nn.init.zeros_(self.res_out.bias)

    def forward(self, d_coarse: torch.Tensor, d_fine: torch.Tensor, z_coarse: torch.Tensor) -> torch.Tensor:
        ctx = torch.cat([self.d1(d_coarse), self.d3(d_coarse), self.d6(d_coarse)], dim=1)
        ctx = self.ctx_proj(ctx)
        ctx_up = F.interpolate(ctx, size=d_fine.shape[-2:], mode="bilinear", align_corners=True)
        p_fg = F.softmax(z_coarse, dim=1)[:, 1:2]
        joint = torch.cat([d_fine, ctx_up, p_fg], dim=1)
        delta_z = self.res_out(self.refine_body(joint))
        return z_coarse + delta_z
