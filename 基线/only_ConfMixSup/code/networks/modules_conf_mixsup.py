# -*- coding: utf-8 -*-
"""Innovation #1: Single-View Confidence Calibrated Mixed Supervision (Conf-MixSup).

Downweights low-confidence hard pseudo-labels on unlabeled regions synchronously
across both Dice and CE (without upward denominator renormalization), while preserving
100% full-weight ground-truth supervision on labeled regions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConfidenceMixSupervisor(nn.Module):
    def __init__(self, w_min: float = 0.15, gamma: float = 1.0, soft_weight: float = 0.0, temp: float = 1.5):
        super().__init__()
        self.w_min = w_min
        self.gamma = gamma
        self.soft_weight = soft_weight
        self.temp = temp
        self.ce_none = nn.CrossEntropyLoss(reduction="none")
        self.total_u_px = 0.0
        self.sum_conf = 0.0
        self.low_conf_px = 0.0

    @torch.no_grad()
    def reliability_map(self, teacher_logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(teacher_logits, dim=1)[:, 1]
        conf = torch.abs(2.0 * probs - 1.0)
        w = torch.clamp(conf.pow(self.gamma), min=self.w_min, max=1.0)
        self.total_u_px += float(conf.numel())
        self.sum_conf += float(conf.sum().item())
        self.low_conf_px += float((conf < 0.5).sum().item())
        return w

    def forward(
        self,
        student_logits: torch.Tensor,
        dice_loss_fn,
        lab_tgt: torch.Tensor,
        plab_tgt: torch.Tensor,
        loss_mask: torch.Tensor,
        teacher_logits_u: torch.Tensor,
        l_weight: float = 1.0,
        u_weight: float = 0.5,
        unlab: bool = False,
    ):
        lab_tgt = lab_tgt.long()
        plab_tgt = plab_tgt.long()
        mask = loss_mask.float()
        patch_mask = 1.0 - mask

        w_u = self.reliability_map(teacher_logits_u)
        out_soft = F.softmax(student_logits, dim=1)

        if unlab:
            u_reg, u_tgt = mask, plab_tgt
            l_reg, l_tgt = patch_mask, lab_tgt
        else:
            l_reg, l_tgt = mask, lab_tgt
            u_reg, u_tgt = patch_mask, plab_tgt

        # 1) Labeled pixels: 100% original BCP supervision
        l_dice = dice_loss_fn(out_soft, l_tgt.unsqueeze(1), l_reg.unsqueeze(1)) * l_weight
        l_ce = l_weight * (self.ce_none(student_logits, l_tgt) * l_reg).sum() / (l_reg.sum() + 1e-16)

        # 2) Unlabeled pixels: confidence-weighted Dice + CE (normalized by u_reg area, NO upward renorm)
        u_wmask = u_reg * w_u
        u_dice = dice_loss_fn(out_soft, u_tgt.unsqueeze(1), u_wmask.unsqueeze(1)) * u_weight
        u_denom = u_reg.sum() + 1e-16
        u_ce = u_weight * (self.ce_none(student_logits, u_tgt) * u_wmask).sum() / u_denom

        if self.soft_weight > 0.0:
            p_t = F.softmax(teacher_logits_u / self.temp, dim=1).detach()
            log_p_s = F.log_softmax(student_logits / self.temp, dim=1)
            soft_ce = -(p_t * log_p_s).sum(dim=1) * (self.temp * self.temp)
            amb_w = u_reg * (1.0 - w_u)
            u_ce = u_ce + (u_weight * self.soft_weight) * (soft_ce * amb_w).sum() / u_denom

        return l_dice + u_dice, l_ce + u_ce

    def summary_stats(self):
        denom = max(1.0, self.total_u_px)
        return {
            "mean_teacher_conf": round(self.sum_conf / denom, 4),
            "low_conf_lt05_pct": round(self.low_conf_px * 100.0 / denom, 2),
            "w_min": self.w_min,
            "gamma": self.gamma,
            "soft_weight": self.soft_weight,
        }
