# -*- coding: utf-8 -*-
"""Innovation #3: Target-Scale Adaptive Multi-Granularity Pyramid Switch (UMS-BCP).

Preserves ~44.4% (4/9) total exchanged area while routing between Coarse (1x170x170),
Medium (4x85x85), and Fine (9x56x56) block layouts according to lesion scale.
"""

import numpy as np
import torch
import torch.nn as nn


class MultiScalePyramidMixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.counts = {"coarse": 0, "medium": 0, "fine": 0}

    def _make_single_grid_mask(self, h: int, w: int, n_splits: int, device) -> torch.Tensor:
        mask = torch.ones((h, w), dtype=torch.long, device=device)
        cell_h, cell_w = h // n_splits, w // n_splits
        ph, pw = int(h * 2.0 / (3.0 * n_splits)), int(w * 2.0 / (3.0 * n_splits))
        for i in range(n_splits):
            for j in range(n_splits):
                rx = np.random.randint(i * cell_h, max(i * cell_h + 1, (i + 1) * cell_h - ph))
                ry = np.random.randint(j * cell_w, max(j * cell_w + 1, (j + 1) * cell_w - pw))
                mask[rx:rx + ph, ry:ry + pw] = 0
        return mask

    @torch.no_grad()
    def forward(self, ref_fg_mask: torch.Tensor):
        b, h, w = ref_fg_mask.shape
        loss_mask = torch.ones((b, h, w), dtype=torch.long, device=ref_fg_mask.device)
        fg_ratios = (ref_fg_mask > 0).float().view(b, -1).mean(dim=1).cpu().numpy()
        for i in range(b):
            r = float(fg_ratios[i])
            if r > 0.12:
                n_sp, key = 1, "coarse"
            elif r >= 0.03:
                n_sp, key = 2, "medium"
            else:
                n_sp, key = 3, "fine"
            self.counts[key] += 1
            loss_mask[i] = self._make_single_grid_mask(h, w, n_sp, ref_fg_mask.device)
        return loss_mask.unsqueeze(1), loss_mask

    def summary_stats(self):
        tot = max(1, sum(self.counts.values()))
        return {f"{k}_pct": round(v * 100.0 / tot, 2) for k, v in self.counts.items()}
