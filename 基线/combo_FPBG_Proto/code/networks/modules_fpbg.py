# -*- coding: utf-8 -*-
"""Foreground and Perilesional-Ring Background Multi-Prototype Guidance (FPBG)."""

from contextlib import contextmanager
import torch
import torch.nn as nn
import torch.nn.functional as F


@contextmanager
def preserve_bn_running_stats(model: nn.Module):
    """Keep BatchNorm2d running stats intact around clean-view auxiliary passes."""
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


class FPBGPrototypeGuide(nn.Module):
    """Multi-prototype guidance separating lesion interior from perilesional confusable background ring."""

    def __init__(
        self,
        coarse_ch: int = 64,
        fine_ch: int = 16,
        proto_dim: int = 32,
        num_protos: int = 4,
        ring_inner: int = 4,
        ring_outer: int = 16,
        momentum: float = 0.99,
    ):
        super().__init__()
        self.proto_dim = int(proto_dim)
        self.num_protos = int(num_protos)
        self.ring_inner = int(ring_inner)
        self.ring_outer = int(ring_outer)
        self.momentum = float(momentum)

        self.coarse_proj = nn.Sequential(
            nn.Conv2d(coarse_ch, fine_ch, kernel_size=3, padding=1, bias=True),
            nn.GroupNorm(4, fine_ch),
            nn.LeakyReLU(inplace=True),
        )
        self.embed_proj = nn.Sequential(
            nn.Conv2d(fine_ch * 2, self.proto_dim, kernel_size=3, padding=1, bias=True),
            nn.GroupNorm(4, self.proto_dim),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(self.proto_dim, self.proto_dim, kernel_size=1, bias=True),
        )

        self.register_buffer("fg_protos", torch.zeros(self.num_protos, self.proto_dim))
        self.register_buffer("bg_protos", torch.zeros(self.num_protos, self.proto_dim))
        self.register_buffer("fg_inited", torch.zeros(self.num_protos, dtype=torch.bool))
        self.register_buffer("bg_inited", torch.zeros(self.num_protos, dtype=torch.bool))
        self.register_buffer("update_steps", torch.zeros(1, dtype=torch.long))

        self.fuse = nn.Sequential(
            nn.Conv2d(fine_ch + 3, fine_ch, kernel_size=3, padding=1, bias=True),
            nn.GroupNorm(4, fine_ch),
            nn.LeakyReLU(inplace=True),
        )
        self.out_proj = nn.Conv2d(fine_ch, fine_ch, kernel_size=1, bias=True)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def _compute_embed(self, d_coarse: torch.Tensor, d_fine: torch.Tensor) -> torch.Tensor:
        up_c = F.interpolate(self.coarse_proj(d_coarse), size=d_fine.shape[-2:], mode="bilinear", align_corners=True)
        raw = self.embed_proj(torch.cat([d_fine, up_c], dim=1))
        return F.normalize(raw, dim=1, eps=1e-6)

    def forward(self, d_coarse: torch.Tensor, d_fine: torch.Tensor) -> torch.Tensor:
        b, _, h, w = d_fine.shape
        if bool(self.fg_inited.any()) and bool(self.bg_inited.any()):
            emb = self._compute_embed(d_coarse, d_fine)
            sim_fg_all = torch.einsum("bchw,kc->bkhw", emb, self.fg_protos.detach())
            sim_fg_all = sim_fg_all.masked_fill(~self.fg_inited.view(1, self.num_protos, 1, 1), -1e4)
            s_fg = sim_fg_all.max(dim=1, keepdim=True).values

            sim_bg_all = torch.einsum("bchw,kc->bkhw", emb, self.bg_protos.detach())
            sim_bg_all = sim_bg_all.masked_fill(~self.bg_inited.view(1, self.num_protos, 1, 1), -1e4)
            s_bg = sim_bg_all.max(dim=1, keepdim=True).values
            s_diff = s_fg - s_bg
        else:
            z = torch.zeros((b, 1, h, w), device=d_fine.device, dtype=d_fine.dtype)
            s_fg, s_bg, s_diff = z, z, z

        res = self.out_proj(self.fuse(torch.cat([d_fine, s_fg, s_bg, s_diff], dim=1)))
        return d_fine + res

    @torch.no_grad()
    def _update_bank(self, emb: torch.Tensor, weights_b1hw: torch.Tensor, protos: torch.Tensor, inited: torch.Tensor):
        b = emb.shape[0]
        # 1. Seed any uninitialized slots from distinct labeled images
        for i in range(b):
            if bool(inited.all()):
                break
            w_i = weights_b1hw[i]
            w_sum = w_i.sum()
            if w_sum >= 8.0:
                v = (emb[i] * w_i).sum(dim=(1, 2)) / (w_sum + 1e-6)
                v_norm = torch.linalg.norm(v)
                if v_norm > 1e-6:
                    empty_idx = int((~inited).nonzero(as_tuple=False)[0].item())
                    protos[empty_idx].copy_(v / v_norm)
                    inited[empty_idx] = True

        if not bool(inited.any()):
            return

        # 2. EMA update of initialized slots using deterministic masked nearest-prototype assignment
        active_idx = inited.nonzero(as_tuple=False).squeeze(1)
        flat_emb = emb.permute(0, 2, 3, 1).reshape(-1, self.proto_dim)
        flat_w = weights_b1hw.permute(0, 2, 3, 1).reshape(-1)
        valid = flat_w > 1e-4
        if int(valid.sum().item()) < 8:
            return
        pix_emb = flat_emb[valid]
        pix_w = flat_w[valid]
        n_px = pix_emb.shape[0]
        if n_px > 4096:
            stride = max(1, n_px // 4096)
            pix_emb = pix_emb[::stride][:4096]
            pix_w = pix_w[::stride][:4096]

        act_protos = protos[active_idx]
        sims = torch.matmul(pix_emb, act_protos.t())
        assign = sims.argmax(dim=1)
        for j, k_tensor in enumerate(active_idx):
            k = int(k_tensor.item())
            sel = assign == j
            if int(sel.sum().item()) >= 8:
                w_sel = pix_w[sel].unsqueeze(1)
                mean_k = (pix_emb[sel] * w_sel).sum(dim=0) / (w_sel.sum() + 1e-6)
                mk_norm = torch.linalg.norm(mean_k)
                if mk_norm > 1e-6:
                    mean_k = mean_k / mk_norm
                    updated = self.momentum * protos[k] + (1.0 - self.momentum) * mean_k
                    u_norm = torch.linalg.norm(updated)
                    if u_norm > 1e-6:
                        protos[k].copy_(updated / u_norm)

    @torch.no_grad()
    def update_prototypes(
        self,
        d_coarse: torch.Tensor,
        d_fine: torch.Tensor,
        mask_bhw: torch.Tensor,
        seg_logits: torch.Tensor = None,
    ):
        if mask_bhw.dim() == 4:
            mask_bhw = mask_bhw[:, 0]
        m = (mask_bhw > 0.5).to(dtype=d_fine.dtype).unsqueeze(1)

        # Reliable lesion interior (2px erosion; fallback to full mask for small lesions)
        eroded = 1.0 - F.max_pool2d(1.0 - m, kernel_size=5, stride=1, padding=2)
        fg_w = m.clone()
        for i in range(m.shape[0]):
            if float(eroded[i].sum().item()) >= 16.0:
                fg_w[i] = eroded[i]

        # Perilesional confusable background ring: 4-16 px outside GT boundary
        dil_in = F.max_pool2d(m, kernel_size=2 * self.ring_inner + 1, stride=1, padding=self.ring_inner)
        dil_out = F.max_pool2d(m, kernel_size=2 * self.ring_outer + 1, stride=1, padding=self.ring_outer)
        ring = ((dil_out > 0.5) & (dil_in <= 0.5)).to(dtype=d_fine.dtype)
        if seg_logits is not None:
            p_fg = F.softmax(seg_logits.detach(), dim=1)[:, 1:2]
            bg_w = ring * (0.5 + p_fg)
        else:
            bg_w = ring

        emb = self._compute_embed(d_coarse, d_fine)
        self._update_bank(emb, fg_w, self.fg_protos, self.fg_inited)
        self._update_bank(emb, bg_w, self.bg_protos, self.bg_inited)
        self.update_steps.add_(1)

    @torch.no_grad()
    def sync_from(self, other: "FPBGPrototypeGuide"):
        self.fg_protos.copy_(other.fg_protos)
        self.bg_protos.copy_(other.bg_protos)
        self.fg_inited.copy_(other.fg_inited)
        self.bg_inited.copy_(other.bg_inited)
        self.update_steps.copy_(other.update_steps)
