# -*- coding: utf-8 -*-
"""Innovation #8: Wavelet Frequency-Spatial Decoupled Skip Attention (WFD-Skip).

Decomposes skip features via parameter-free orthogonal 2D Haar DWT into low-frequency
structure LL (gated by large-kernel 5x5 depthwise spatial attention to suppress background
artifacts) and high-frequency details LH/HL/HH (calibrated via channel-wise soft-thresholding
SE gate to suppress ultrasound speckle while preserving sharp boundaries), reconstructed via
IDWT and injected with a strictly zero-initialized residual scalar gamma.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WaveletFreqSpatialSkipBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        k = torch.tensor(
            [
                [[[0.5, 0.5], [0.5, 0.5]]],
                [[[0.5, 0.5], [-0.5, -0.5]]],
                [[[0.5, -0.5], [0.5, -0.5]]],
                [[[0.5, -0.5], [-0.5, 0.5]]],
            ],
            dtype=torch.float32,
        )  # (4, 1, 2, 2)
        self.register_buffer("haar_weight", k.repeat(channels, 1, 1, 1))

        # Low-frequency spatial context gate on LL (channels)
        self.ll_spatial_gate = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=5, padding=2, groups=channels, bias=True),
            nn.Conv2d(channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

        # High-frequency channel & soft-threshold gate on [LH, HL, HH] (3 * channels)
        hi_ch = channels * 3
        mid_ch = max(8, channels // 2)
        self.hi_se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hi_ch, mid_ch, kernel_size=1, bias=True),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(mid_ch, hi_ch, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.hi_thresh = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(hi_ch, mid_ch, kernel_size=1, bias=True),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(mid_ch, hi_ch, kernel_size=1, bias=True),
            nn.Softplus(),
        )
        # Zero-init scalar so step-0 forward is exact identity
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        # Grouped Haar DWT -> (B, 4*C, H/2, W/2), ordered per-channel [LL, LH, HL, HH]
        dwt = F.conv2d(x, self.haar_weight, stride=2, groups=c)
        dwt_view = dwt.view(b, c, 4, h // 2, w // 2)
        ll = dwt_view[:, :, 0]  # (B, C, H/2, W/2)
        hi = dwt_view[:, :, 1:4].reshape(b, c * 3, h // 2, w // 2)

        ll_enh = ll * self.ll_spatial_gate(ll)
        tau = 0.05 * self.hi_thresh(torch.abs(hi))
        hi_denoised = torch.sign(hi) * F.relu(torch.abs(hi) - tau)
        hi_enh = hi_denoised * (2.0 * self.hi_se(hi))

        merged = torch.cat([ll_enh.unsqueeze(2), hi_enh.view(b, c, 3, h // 2, w // 2)], dim=2)
        merged = merged.reshape(b, c * 4, h // 2, w // 2)
        rec = F.conv_transpose2d(merged, self.haar_weight, stride=2, groups=c)
        return x + self.gamma * rec
