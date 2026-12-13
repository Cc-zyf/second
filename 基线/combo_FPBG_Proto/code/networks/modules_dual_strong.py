# -*- coding: utf-8 -*-
"""Innovation #5: Heterogeneous Dual-Strong Views with Mutual Consistency (DualStrong-BCP).

Generates two complementary strong perturbations on the exact same mixed student geometry:
  - Stream 1: Ultrasound intensity/gamma/contrast perturbation
  - Stream 2: Gaussian smoothing + local block intensity dropout
Both streams are guided by the clean weak-view EMA teacher and regularized via symmetric
probability consistency. Zero extra inference parameters.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HeterogeneousDualStrongPerturb(nn.Module):
    def __init__(self):
        super().__init__()
        k1d = torch.tensor([0.25, 0.5, 0.25], dtype=torch.float32)
        k2d = (k1d[:, None] * k1d[None, :]).unsqueeze(0).unsqueeze(0)
        self.register_buffer("gauss3x3", k2d)

    @torch.no_grad()
    def view_appearance(self, x: torch.Tensor) -> torch.Tensor:
        b = x.shape[0]
        dev = x.device
        gamma = torch.empty((b, 1, 1, 1), device=dev).uniform_(0.68, 1.45)
        contrast = torch.empty((b, 1, 1, 1), device=dev).uniform_(0.78, 1.22)
        shift = torch.empty((b, 1, 1, 1), device=dev).uniform_(-0.08, 0.08)
        x_clamped = torch.clamp(x, 1e-4, 1.0)
        return torch.clamp((x_clamped.pow(gamma) - 0.5) * contrast + 0.5 + shift, 0.0, 1.0)

    @torch.no_grad()
    def view_structural(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        dev = x.device
        # Mild Gaussian blur + multiplicative speckle + small cutout
        x_pad = F.pad(x, (1, 1, 1, 1), mode="reflect")
        x_blur = F.conv2d(x_pad, self.gauss3x3)
        mix_blur = (torch.rand((b, 1, 1, 1), device=dev) < 0.7).float()
        out = mix_blur * x_blur + (1.0 - mix_blur) * x
        # Small 24x24 local intensity replacement with local mean
        ch, cw = 24, 24
        for i in range(b):
            if torch.rand(1, device=dev).item() < 0.6:
                rx = int(torch.randint(0, max(1, h - ch), (1,), device=dev).item())
                ry = int(torch.randint(0, max(1, w - cw), (1,), device=dev).item())
                out[i, :, rx:rx + ch, ry:ry + cw] = out[i].mean()
        return torch.clamp(out, 0.0, 1.0)

    def mutual_loss(self, logits1: torch.Tensor, logits2: torch.Tensor) -> torch.Tensor:
        p1 = F.softmax(logits1, dim=1)
        p2 = F.softmax(logits2, dim=1)
        return F.mse_loss(p1, p2.detach()) + F.mse_loss(p2, p1.detach())
