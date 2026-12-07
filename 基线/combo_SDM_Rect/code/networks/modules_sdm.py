# -*- coding: utf-8 -*-
"""Signed Distance Map (SDM) Geometric Branch & Semantic-Geometric Conflict Rectification."""

from contextlib import contextmanager
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt as distance


@torch.no_grad()
def compute_sdf_batch(mask_bhw: torch.Tensor) -> torch.Tensor:
    """Compute per-image normalized signed distance map D in [-1, +1]."""
    if mask_bhw.dim() == 4:
        mask_bhw = mask_bhw[:, 0]
    arr = mask_bhw.detach().cpu().numpy()
    b, h, w = arr.shape
    out = np.zeros((b, 1, h, w), dtype=np.float32)
    for i in range(b):
        posmask = arr[i] > 0.5
        if not posmask.any():
            out[i, 0] = -1.0
            continue
        negmask = ~posmask
        if not negmask.any():
            out[i, 0] = 1.0
            continue
        dis_in = distance(posmask).astype(np.float32)
        dis_out = distance(negmask).astype(np.float32)
        max_in = float(dis_in.max())
        max_out = float(dis_out.max())
        sdf = np.zeros((h, w), dtype=np.float32)
        sdf[posmask] = dis_in[posmask] / max(1e-6, max_in)
        sdf[negmask] = -dis_out[negmask] / max(1e-6, max_out)
        out[i, 0] = sdf
    return torch.from_numpy(out).to(device=mask_bhw.device, dtype=torch.float32)


class SDMHead(nn.Module):
    """Lightweight GroupNorm signed-distance head predicting D in [-1, +1] from (d2, d4)."""

    def __init__(self, coarse_ch: int = 64, fine_ch: int = 16):
        super().__init__()
        self.coarse_proj = nn.Sequential(
            nn.Conv2d(coarse_ch, 8, kernel_size=3, padding=1, bias=True),
            nn.GroupNorm(4, 8),
            nn.LeakyReLU(inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(fine_ch + 8, fine_ch, kernel_size=3, padding=1, bias=True),
            nn.GroupNorm(4, fine_ch),
            nn.LeakyReLU(inplace=True),
        )
        self.out_conv = nn.Conv2d(fine_ch, 1, kernel_size=1, bias=True)

    def forward(self, d_coarse: torch.Tensor, d_fine: torch.Tensor) -> torch.Tensor:
        c = F.interpolate(self.coarse_proj(d_coarse), size=d_fine.shape[-2:], mode="bilinear", align_corners=True)
        h = self.fuse(torch.cat([d_fine, c], dim=1))
        return torch.tanh(self.out_conv(h))


@contextmanager
def preserve_bn_running_stats(model: nn.Module):
    """Keep BatchNorm2d running_mean/var/num_batches_tracked intact around clean-view auxiliary passes."""
    saved = []
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            saved.append((m, m.track_running_stats))
            m.track_running_stats = False
    try:
        yield
    finally:
        for m, prev in saved:
            m.track_running_stats = prev


def sdm_supervised_loss(sdm_pred: torch.Tensor, mask_bhw: torch.Tensor) -> torch.Tensor:
    target_sdf = compute_sdf_batch(mask_bhw)
    return F.smooth_l1_loss(sdm_pred, target_sdf, beta=0.1)


@torch.no_grad()
def rectify_teacher_probs(seg_logits: torch.Tensor, sdm_pred: torch.Tensor, beta: float, steepness: float = 10.0):
    """Fuse teacher semantic probability P_sem and geometric probability P_geo=sigmoid(k*D) only on conflicts."""
    p_sem = F.softmax(seg_logits, dim=1)[:, 1]
    d_geo = sdm_pred[:, 0]
    p_geo = torch.sigmoid(steepness * d_geo)

    w_conf = torch.clamp(2.0 * torch.abs(p_sem - p_geo), min=0.0, max=1.0)
    alpha = torch.clamp(beta * w_conf, min=0.0, max=0.95)
    p_rect = (1.0 - alpha) * p_sem + alpha * p_geo

    hard_sem = p_sem >= 0.5
    hard_rect = p_rect >= 0.5
    conflict = ((~hard_sem) & (d_geo > 0.0)) | (hard_sem & (d_geo < 0.0))
    stats = {
        "total_px": int(p_sem.numel()),
        "conflict_px": int(conflict.sum().item()),
        "bg_to_fg": int(((~hard_sem) & hard_rect).sum().item()),
        "fg_to_bg": int((hard_sem & (~hard_rect)).sum().item()),
    }
    return p_rect, stats
