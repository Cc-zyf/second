# -*- coding: utf-8 -*-
"""Innovation #2: Coarse-Grid Foreground-Integrity Protected Bidirectional Copy-Paste (HIP-BCP).

Matches original BCP's exact 2/3 x 2/3 (4/9 area) window size, placing the window
with random interior jitter around reliable foreground so lesion cores are not cut
in half while avoiding fixed contour-aligned seams. Tracks core_cut_rate & fallback_rate.
"""

import numpy as np
import torch
import torch.nn as nn


class LesionIntegrityGridMixer(nn.Module):
    def __init__(self, patch_ratio: float = 2.0 / 3.0, guided_prob: float = 0.75):
        super().__init__()
        self.patch_ratio = patch_ratio
        self.guided_prob = guided_prob
        self.total_samples = 0
        self.guided_samples = 0
        self.fallback_samples = 0
        self.fg_samples = 0
        self.core_cut_samples = 0

    @torch.no_grad()
    def forward(self, ref_fg_mask: torch.Tensor):
        """ref_fg_mask: (B, H, W) binary/reliable foreground mask (e.g. lab or p_t >= 0.7).
        Returns:
          img_mask_4d: (B, 1, H, W) long (0 inside pasted hole, 1 outside)
          loss_mask:   (B, H, W) long
        """
        b, h, w = ref_fg_mask.shape
        px, py = int(h * self.patch_ratio), int(w * self.patch_ratio)
        loss_mask = torch.ones((b, h, w), dtype=torch.long, device=ref_fg_mask.device)

        fg_cpu = (ref_fg_mask.detach() > 0).cpu().numpy()
        for i in range(b):
            self.total_samples += 1
            ys, xs = np.where(fg_cpu[i])
            has_fg = len(ys) >= 16
            if has_fg:
                self.fg_samples += 1

            if has_fg and (np.random.rand() < self.guided_prob):
                y0_fg, y1_fg = int(ys.min()), int(ys.max())
                x0_fg, x1_fg = int(xs.min()), int(xs.max())
                fh, fw = y1_fg - y0_fg + 1, x1_fg - x0_fg + 1

                # Snap to coarse 16px grid jitter so seam never hugs lesion contour
                if fh <= px - 16 and fw <= py - 16:
                    low_x = max(0, y1_fg - px + 8)
                    high_x = min(h - px, max(0, y0_fg - 8))
                    low_y = max(0, x1_fg - py + 8)
                    high_y = min(w - py, max(0, x0_fg - 8))
                else:
                    # Lesion larger than 2/3 window: center around lesion centroid with +-20px jitter
                    cy, cx = int(ys.mean()), int(xs.mean())
                    low_x = max(0, min(h - px, cy - px // 2 - 20))
                    high_x = max(0, min(h - px, cy - px // 2 + 20))
                    low_y = max(0, min(w - py, cx - py // 2 - 20))
                    high_y = max(0, min(w - py, cx - py // 2 + 20))

                rx = np.random.randint(min(low_x, high_x), max(low_x, high_x) + 1)
                ry = np.random.randint(min(low_y, high_y), max(low_y, high_y) + 1)
                self.guided_samples += 1
            else:
                rx = np.random.randint(0, h - px)
                ry = np.random.randint(0, w - py)
                self.fallback_samples += 1

            loss_mask[i, rx:rx + px, ry:ry + py] = 0
            if has_fg:
                inside = fg_cpu[i, rx:rx + px, ry:ry + py].sum()
                total_fg = fg_cpu[i].sum()
                # Count as "core cut" if window splits foreground between 15% and 85%
                ratio_in = inside / max(1, total_fg)
                if 0.15 < ratio_in < 0.85:
                    self.core_cut_samples += 1

        return loss_mask.unsqueeze(1), loss_mask

    def summary_stats(self):
        tot = max(1, self.total_samples)
        fgt = max(1, self.fg_samples)
        return {
            "guided_rate_pct": round(self.guided_samples * 100.0 / tot, 2),
            "fallback_rate_pct": round(self.fallback_samples * 100.0 / tot, 2),
            "core_cut_rate_on_fg_pct": round(self.core_cut_samples * 100.0 / fgt, 2),
            "patch_area_ratio": round((int(256 * self.patch_ratio) ** 2) / (256.0 * 256.0), 4),
        }
