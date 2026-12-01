# -*- coding: utf-8 -*-
"""Paired Control: Spatial-Domain Ultrasound Strong Augmentation.

Matches #4 only_WSP_Dual's exact pipeline position (applied to mixed student views while
EMA teacher sees clean weak views), apply_prob=0.85, gamma/contrast/shift ranges, and
mild speckle/blur directly in pixel space WITHOUT wavelet DWT/IDWT decomposition.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialStrongPerturb(nn.Module):
    def __init__(self, apply_prob: float = 0.85):
        super().__init__()
        self.apply_prob = apply_prob
        k1d = torch.tensor([0.25, 0.5, 0.25], dtype=torch.float32)
        k2d = (k1d[:, None] * k1d[None, :]).unsqueeze(0).unsqueeze(0)
        self.register_buffer("gauss3x3", k2d)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        b = x.shape[0]
        dev = x.device
        apply_mask = (torch.rand((b, 1, 1, 1), device=dev) < self.apply_prob).float()

        x_c = torch.clamp(x, 1e-4, 1.0)
        gamma = torch.empty((b, 1, 1, 1), device=dev).uniform_(0.70, 1.40)
        contrast = torch.empty((b, 1, 1, 1), device=dev).uniform_(0.80, 1.20)
        shift = torch.empty((b, 1, 1, 1), device=dev).uniform_(-0.08, 0.08)
        x_aug = torch.clamp((x_c.pow(gamma) - 0.5) * contrast + 0.5 + shift, 0.0, 1.0)

        speckle = 1.0 + torch.randn_like(x_aug) * 0.06
        x_aug = torch.clamp(x_aug * speckle, 0.0, 1.0)
        blur_gate = (torch.rand((b, 1, 1, 1), device=dev) < 0.30).float()
        x_blur = F.conv2d(F.pad(x_aug, (1, 1, 1, 1), mode="reflect"), self.gauss3x3)
        x_aug = torch.clamp(blur_gate * x_blur + (1.0 - blur_gate) * x_aug, 0.0, 1.0)

        return apply_mask * x_aug + (1.0 - apply_mask) * x
