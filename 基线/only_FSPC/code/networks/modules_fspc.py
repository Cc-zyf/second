# -*- coding: utf-8 -*-
"""Innovation 3: Foreground-Surrounding-Background Tripartite Prototype Calibration (FSPC).

Decomposes anatomical space into Lesion Core, Perilesional Ring, and Distant
Background via morphological operators, maintains a reliability-filtered EMA
tripartite prototype memory bank across labeled and unlabeled streams, and
calibrates ambiguous boundary logits via Q-K-V prototype cross-attention and
explicit Core-to-Ring cosine margin maps.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ConvBNAct(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class FSPCHead(nn.Module):
    """Tripartite Prototype Memory & Core-to-Ring Margin Calibration Head."""

    def __init__(self, in_ch: int = 16, proto_dim: int = 32, num_classes: int = 2,
                 momentum: float = 0.99, variant: str = "rich"):
        super().__init__()
        assert variant in ("rich", "simple")
        self.proto_dim = proto_dim
        self.momentum = momentum
        self.variant = variant

        self.base_head = nn.Conv2d(in_ch, num_classes, kernel_size=3, padding=1)
        self.feat_proj = _ConvBNAct(in_ch, proto_dim, kernel_size=3, padding=1)
        self.val_proj = nn.Linear(proto_dim, proto_dim, bias=False)

        # Float32 buffers for seamless compatibility with BCP update_model_ema
        init_bank = F.normalize(torch.randn(3, proto_dim, dtype=torch.float32), dim=-1)
        self.register_buffer("proto_bank", init_bank)
        self.register_buffer("proto_inited", torch.zeros(3, dtype=torch.float32))

        cal_in_ch = proto_dim * 2 + 5
        self.cal_head = nn.Sequential(
            _ConvBNAct(cal_in_ch, proto_dim, kernel_size=3, padding=1),
            nn.Conv2d(proto_dim, num_classes, kernel_size=1, bias=True),
        )
        self.gamma = nn.Parameter(torch.tensor(0.1))

    @staticmethod
    def _split_zones(mask_float: torch.Tensor):
        """Split [B, 1, H, W] binary/soft mask into (core, perilesional_ring, background)."""
        m = torch.clamp(mask_float, 0.0, 1.0)
        m_dil = F.max_pool2d(m, kernel_size=11, stride=1, padding=5)
        m_core = 1.0 - F.max_pool2d(1.0 - m, kernel_size=5, stride=1, padding=2)
        m_core = torch.clamp(m_core, 0.0, 1.0)
        m_ring = torch.clamp(m_dil - m_core, 0.0, 1.0)
        m_bg = torch.clamp(1.0 - m_dil, 0.0, 1.0)
        return m_core, m_ring, m_bg

    @torch.no_grad()
    def _update_bank(self, f_det: torch.Tensor, ref_mask: torch.Tensor, rel_mask: torch.Tensor = None):
        if ref_mask.dim() == 3:
            ref_f = ref_mask.float().unsqueeze(1)
        else:
            ref_f = ref_mask.float()
        if rel_mask is None:
            rel_f = torch.ones_like(ref_f)
        elif rel_mask.dim() == 3:
            rel_f = rel_mask.float().unsqueeze(1)
        else:
            rel_f = rel_mask.float()

        zones = self._split_zones((ref_f >= 0.5).float())
        for k, z_mask in enumerate(zones):
            w = z_mask * torch.clamp(rel_f, 0.0, 1.0)
            denom = w.sum()
            if denom.item() >= 8.0:
                vec = (f_det * w).sum(dim=(0, 2, 3)) / (denom + 1e-6)
                vec = F.normalize(vec, dim=0, eps=1e-6)
                if self.proto_inited[k].item() < 0.5:
                    self.proto_bank[k].copy_(vec)
                    self.proto_inited[k].fill_(1.0)
                else:
                    blended = self.momentum * self.proto_bank[k] + (1.0 - self.momentum) * vec
                    self.proto_bank[k].copy_(F.normalize(blended, dim=0, eps=1e-6))

    def forward(self, x_last: torch.Tensor, ref_mask: torch.Tensor = None,
                rel_mask: torch.Tensor = None, return_aux: bool = False):
        z_base = self.base_head(x_last)
        p_fg = torch.softmax(z_base, dim=1)[:, 1:2]
        u_map = 1.0 - torch.abs(2.0 * p_fg.detach() - 1.0)

        f_proj = self.feat_proj(x_last)
        f_norm = F.normalize(f_proj, dim=1, eps=1e-6)

        if self.training and ref_mask is not None and self.variant == "rich":
            self._update_bank(f_proj.detach(), ref_mask, rel_mask)

        B = x_last.shape[0]
        g_bank = F.normalize(self.proto_bank, dim=-1, eps=1e-6)
        coarse_zones = self._split_zones((p_fg.detach() >= 0.5).float())

        proto_list = []
        for k, cz in enumerate(coarse_zones):
            cnt = cz.sum(dim=(2, 3))  # [B, 1]
            im_vec = (f_proj.detach() * cz).sum(dim=(2, 3)) / (cnt + 1e-6)
            im_vec = F.normalize(im_vec, dim=-1, eps=1e-6)
            valid = (cnt >= 8.0).float()
            if self.variant == "rich":
                gk = g_bank[k].unsqueeze(0).expand(B, -1)
                pk = F.normalize((1.0 - 0.3 * valid) * gk + (0.3 * valid) * im_vec, dim=-1, eps=1e-6)
            else:
                gk = g_bank[k].unsqueeze(0).expand(B, -1)
                pk = torch.where(valid > 0.5, im_vec, gk)
            proto_list.append(pk)

        protos = torch.stack(proto_list, dim=1)  # [B, 3, C]
        sim = torch.einsum("bchw,bkc->bkhw", f_norm, protos)  # [B, 3, H, W]
        s_margin = sim[:, 0:1] - sim[:, 1:2]  # Core vs Perilesional Ring margin

        attn = F.softmax(sim * 4.0, dim=1)
        v_proto = self.val_proj(protos)
        f_ctx = torch.einsum("bkhw,bkc->bchw", attn, v_proto)

        cal_in = torch.cat([f_proj, f_ctx, sim, s_margin, u_map], dim=1)
        delta_z = self.cal_head(cal_in)
        z_final = z_base + self.gamma * delta_z

        if return_aux:
            return z_final, z_base
        return z_final
