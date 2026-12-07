# -*- coding: utf-8 -*-
"""Single-Stream Phase-Preserving Low-Frequency Amplitude Mix (FreqAmp-Mix).

Interpolates only the centered low-frequency FFT amplitude spectrum from labeled reference
ultrasound images into Student Stream 1 while strictly preserving 100% original phase.
"""

import torch
import torch.nn as nn


class LowFreqAmplitudeMix(nn.Module):
    def __init__(self, beta: float = 0.08, lam_max: float = 0.35, prob: float = 0.7):
        super().__init__()
        self.beta = float(beta)
        self.lam_max = float(lam_max)
        self.prob = float(prob)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if self.prob <= 0.0 or ref.numel() == 0:
            return x
        b, _, h, w = x.shape
        dev = x.device
        idx = torch.randint(0, ref.shape[0], (b,), device=dev)
        ref_sel = ref[idx]

        apply_mask = (torch.rand((b, 1, 1, 1), device=dev) < self.prob).float()
        lam = torch.empty((b, 1, 1, 1), device=dev).uniform_(0.0, self.lam_max) * apply_mask

        fx = torch.fft.fft2(x.float(), norm="ortho")
        fr = torch.fft.fft2(ref_sel.float(), norm="ortho")
        fx_s = torch.fft.fftshift(fx, dim=(-2, -1))
        fr_s = torch.fft.fftshift(fr, dim=(-2, -1))

        amp_x = torch.abs(fx_s)
        amp_r = torch.abs(fr_s)
        pha_x = torch.angle(fx_s)

        bh = max(1, int(round(h * self.beta * 0.5)))
        bw = max(1, int(round(w * self.beta * 0.5)))
        cy, cx = h // 2, w // 2
        amp_mix = amp_x.clone()
        amp_mix[:, :, cy - bh:cy + bh, cx - bw:cx + bw] = (
            (1.0 - lam) * amp_x[:, :, cy - bh:cy + bh, cx - bw:cx + bw]
            + lam * amp_r[:, :, cy - bh:cy + bh, cx - bw:cx + bw]
        )

        f_mix = torch.polar(amp_mix, pha_x)
        x_rec = torch.fft.ifft2(torch.fft.ifftshift(f_mix, dim=(-2, -1)), norm="ortho").real
        return torch.clamp(x_rec, 0.0, 1.0).to(dtype=x.dtype)
