# -*- coding: utf-8 -*-
"""Symmetric Signed Distance Map (SDM) & Normal-Guided Boundary Feature Sampling (SDNS)."""

from contextlib import contextmanager
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt as distance


@torch.no_grad()
def compute_sdf_batch(mask_bhw: torch.Tensor, radius_px: float = 24.0) -> torch.Tensor:
    """Compute per-image symmetric clipped signed distance map D in [-1, +1] on 256x256 grid."""
    if mask_bhw.dim() == 4:
        mask_bhw = mask_bhw[:, 0]
    arr = mask_bhw.detach().cpu().numpy()
    b, h, w = arr.shape
    out = np.zeros((b, 1, h, w), dtype=np.float32)
    r = max(1e-6, float(radius_px))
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
        sdf = np.zeros((h, w), dtype=np.float32)
        sdf[posmask] = np.clip(dis_in[posmask] / r, 0.0, 1.0)
        sdf[negmask] = -np.clip(dis_out[negmask] / r, 0.0, 1.0)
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


def _det_bilinear_sample(feat: torch.Tensor, px: torch.Tensor, py: torch.Tensor) -> torch.Tensor:
    """Deterministic CUDA-safe continuous bilinear sampling via torch.gather (avoids grid_sample backward error).

    Args:
        feat: (B, C, H, W) feature map
        px: (B, H, W) x coordinates in [0, W - 1]
        py: (B, H, W) y coordinates in [0, H - 1]
    """
    b, c, h, w = feat.shape
    px = px.clamp(0.0, float(w - 1))
    py = py.clamp(0.0, float(h - 1))

    x0 = torch.floor(px).long()
    y0 = torch.floor(py).long()
    x1 = (x0 + 1).clamp(max=w - 1)
    y1 = (y0 + 1).clamp(max=h - 1)

    wx = (px - x0.to(px.dtype)).unsqueeze(1)
    wy = (py - y0.to(py.dtype)).unsqueeze(1)

    feat_flat = feat.view(b, c, h * w)
    idx00 = (y0 * w + x0).view(b, 1, h * w).expand(-1, c, -1)
    idx10 = (y0 * w + x1).view(b, 1, h * w).expand(-1, c, -1)
    idx01 = (y1 * w + x0).view(b, 1, h * w).expand(-1, c, -1)
    idx11 = (y1 * w + x1).view(b, 1, h * w).expand(-1, c, -1)

    v00 = torch.gather(feat_flat, 2, idx00).view(b, c, h, w)
    v10 = torch.gather(feat_flat, 2, idx10).view(b, c, h, w)
    v01 = torch.gather(feat_flat, 2, idx01).view(b, c, h, w)
    v11 = torch.gather(feat_flat, 2, idx11).view(b, c, h, w)

    w00 = (1.0 - wy) * (1.0 - wx)
    w10 = (1.0 - wy) * wx
    w01 = wy * (1.0 - wx)
    w11 = wy * wx
    return w00 * v00 + w10 * v10 + w01 * v01 + w11 * v11


class SDMNormalBoundarySampler(nn.Module):
    """Sample interior and exterior features along predicted SDM normals near boundary zero-level set."""

    def __init__(self, feat_ch: int = 16, offset_px: float = 4.0, band_tau: float = 0.35):
        super().__init__()
        self.offset_px = float(offset_px)
        self.band_tau = float(band_tau)

        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 8.0
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32) / 8.0
        self.register_buffer("sobel_x", kx.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", ky.view(1, 1, 3, 3))

        self.fuse = nn.Sequential(
            nn.Conv2d(feat_ch * 3, feat_ch, kernel_size=3, padding=1, bias=True),
            nn.GroupNorm(4, feat_ch),
            nn.LeakyReLU(inplace=True),
        )
        self.out_proj = nn.Conv2d(feat_ch, feat_ch, kernel_size=1, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, feat: torch.Tensor, sdm: torch.Tensor) -> torch.Tensor:
        b, _, h, w = feat.shape
        sdm_pad = F.pad(sdm, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(sdm_pad, self.sobel_x)[:, 0]
        gy = F.conv2d(sdm_pad, self.sobel_y)[:, 0]
        gnorm = torch.sqrt(gx * gx + gy * gy + 1e-8)

        # Detached unit inward normal (from exterior D<0 toward interior D>0)
        nx = (gx / gnorm).detach()
        ny = (gy / gnorm).detach()

        # Restrict correction to predicted boundary band with reliable normal gradient
        band_w = torch.exp(-((sdm[:, 0].detach()) / self.band_tau) ** 2)
        norm_conf = (gnorm / (gnorm + 0.02)).detach()
        gate = (band_w * norm_conf).unsqueeze(1)

        base_y = torch.arange(h, device=feat.device, dtype=feat.dtype).view(1, h, 1).expand(b, h, w)
        base_x = torch.arange(w, device=feat.device, dtype=feat.dtype).view(1, 1, w).expand(b, h, w)

        f_in = _det_bilinear_sample(feat, base_x + self.offset_px * nx, base_y + self.offset_px * ny)
        f_out = _det_bilinear_sample(feat, base_x - self.offset_px * nx, base_y - self.offset_px * ny)

        cat = torch.cat([feat, f_in - feat, f_out - feat], dim=1)
        res = self.out_proj(self.fuse(cat))
        return feat + gate * res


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


def sdm_supervised_loss(sdm_pred: torch.Tensor, mask_bhw: torch.Tensor, radius_px: float = 24.0) -> torch.Tensor:
    target_sdf = compute_sdf_batch(mask_bhw, radius_px=radius_px)
    return F.smooth_l1_loss(sdm_pred, target_sdf, beta=0.1)


@torch.no_grad()
def rectify_teacher_probs(seg_logits: torch.Tensor, sdm_pred: torch.Tensor, beta: float, steepness: float = 10.0):
    """Retained for backward compatibility; unused when use_sdm_rect=0."""
    p_sem = F.softmax(seg_logits, dim=1)[:, 1]
    d_geo = sdm_pred[:, 0]
    p_geo = torch.sigmoid(steepness * d_geo)
    w_conf = torch.clamp(2.0 * torch.abs(p_sem - p_geo), min=0.0, max=1.0)
    alpha = torch.clamp(beta * w_conf, min=0.0, max=0.95)
    p_rect = (1.0 - alpha) * p_sem + alpha * p_geo
    return p_rect, {"total_px": int(p_sem.numel()), "conflict_px": 0, "bg_to_fg": 0, "fg_to_bg": 0}



class SDMNormalBoundarySamplerSemGate(nn.Module):
    """Normal-guided boundary sampler with semantic-gated boundary positioning."""

    def __init__(self, coarse_ch: int = 64, feat_ch: int = 16, offset_px: float = 4.0, band_tau: float = 0.35):
        super().__init__()
        self.offset_px = float(offset_px)
        self.band_tau = float(band_tau)

        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32) / 8.0
        ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], dtype=torch.float32) / 8.0
        self.register_buffer("sobel_x", kx.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", ky.view(1, 1, 3, 3))

        self.sem_coarse_proj = nn.Sequential(
            nn.Conv2d(coarse_ch, 8, kernel_size=3, padding=1, bias=True),
            nn.GroupNorm(4, 8),
            nn.LeakyReLU(inplace=True),
        )
        self.gate_fuse = nn.Sequential(
            nn.Conv2d(feat_ch + 8 + 1, feat_ch, kernel_size=3, padding=1, bias=True),
            nn.GroupNorm(4, feat_ch),
            nn.LeakyReLU(inplace=True),
        )
        self.gate_delta = nn.Conv2d(feat_ch, 1, kernel_size=1, bias=True)
        nn.init.zeros_(self.gate_delta.weight)
        nn.init.zeros_(self.gate_delta.bias)

        self.fuse = nn.Sequential(
            nn.Conv2d(feat_ch * 3, feat_ch, kernel_size=3, padding=1, bias=True),
            nn.GroupNorm(4, feat_ch),
            nn.LeakyReLU(inplace=True),
        )
        self.out_proj = nn.Conv2d(feat_ch, feat_ch, kernel_size=1, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _compute_gate_logits(self, feat: torch.Tensor, sdm: torch.Tensor, d_coarse: torch.Tensor) -> torch.Tensor:
        band_w = torch.exp(-((sdm[:, 0].detach()) / self.band_tau) ** 2).unsqueeze(1)
        base_logit = torch.logit(band_w.clamp(1e-4, 1.0 - 1e-4))
        up_sem = F.interpolate(self.sem_coarse_proj(d_coarse), size=feat.shape[-2:], mode="bilinear", align_corners=True)
        delta_logit = self.gate_delta(self.gate_fuse(torch.cat([feat, up_sem, sdm.detach()], dim=1)))
        return base_logit + delta_logit

    def forward(self, feat: torch.Tensor, sdm: torch.Tensor, d_coarse: torch.Tensor, gate_only: bool = False):
        gate_logits = self._compute_gate_logits(feat, sdm, d_coarse)
        if gate_only:
            return gate_logits

        b, _, h, w = feat.shape
        sdm_pad = F.pad(sdm, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(sdm_pad, self.sobel_x)[:, 0]
        gy = F.conv2d(sdm_pad, self.sobel_y)[:, 0]
        gnorm = torch.sqrt(gx * gx + gy * gy + 1e-8)

        nx = (gx / gnorm).detach()
        ny = (gy / gnorm).detach()
        norm_conf = (gnorm / (gnorm + 0.02)).detach().unsqueeze(1)
        gate = torch.sigmoid(gate_logits) * norm_conf

        base_y = torch.arange(h, device=feat.device, dtype=feat.dtype).view(1, h, 1).expand(b, h, w)
        base_x = torch.arange(w, device=feat.device, dtype=feat.dtype).view(1, 1, w).expand(b, h, w)

        f_in = _det_bilinear_sample(feat, base_x + self.offset_px * nx, base_y + self.offset_px * ny)
        f_out = _det_bilinear_sample(feat, base_x - self.offset_px * nx, base_y - self.offset_px * ny)

        cat = torch.cat([feat, f_in - feat, f_out - feat], dim=1)
        res = self.out_proj(self.fuse(cat))
        return feat + gate * res


def boundary_gate_supervised_loss_from_sdf(
    gate_logits: torch.Tensor,
    target_sdf: torch.Tensor,
    radius_px: float = 24.0,
    band_px: float = 4.0,
) -> torch.Tensor:
    """Supervise semantic boundary gate against narrow GT boundary band (|SDF| <= band_px / radius_px)."""
    thr = float(band_px) / max(1e-6, float(radius_px))
    gt_band = (target_sdf.abs() <= thr).to(dtype=gate_logits.dtype)
    bce = F.binary_cross_entropy_with_logits(gate_logits, gt_band)
    probs = torch.sigmoid(gate_logits)
    inter = (probs * gt_band).sum()
    denom = probs.sum() + gt_band.sum() + 1.0
    soft_dice = 1.0 - (2.0 * inter + 1.0) / denom
    return 0.5 * bce + 0.5 * soft_dice
