"""Semi-supervision: FixMatch-style weak-view pseudo-labels -> strong-view consistency.

Reference: Sohn et al., *FixMatch: Simplifying Semi-Supervised Learning with
Consistency and Confidence*, NeurIPS 2020, arXiv:2001.07685.

One deviation: pseudo-labels can be produced by the large teacher on the weak
view rather than by the student itself. With a very small student this keeps
pseudo-label quality more stable, and the teacher soft targets double as KD
targets.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FixMatchLoss(nn.Module):
    def __init__(self, tau: float = 0.95, lambda_u: float = 1.0,
                 temperature: float = 1.0):
        super().__init__()
        self.tau = tau
        self.lambda_u = lambda_u
        # Teacher soft targets can be very flat under few labels / short training,
        # leaving the confidence mask empty. temperature < 1 sharpens the
        # pseudo-label distribution; 1.0 is standard FixMatch.
        self.temperature = temperature

    @torch.no_grad()
    def pseudo_label(self, logits_w: torch.Tensor):
        prob = torch.softmax(logits_w / self.temperature, dim=1)
        conf, pseudo = prob.max(dim=1)
        return pseudo, conf, conf.ge(self.tau)

    def forward(self, logits_w, logits_s, mask=None):
        """``logits_w``: weak-view prediction; ``logits_s``: strong-view prediction."""
        pseudo, conf, keep = self.pseudo_label(logits_w)
        mask = keep if mask is None else (keep & mask)
        if mask.sum() == 0:
            return logits_s.sum() * 0.0, 0.0, 0.0
        loss_u = (F.cross_entropy(logits_s, pseudo, reduction="none") * mask.float()).sum() \
            / mask.float().sum()
        return self.lambda_u * loss_u, mask.float().mean().item(), conf.mean().item()
