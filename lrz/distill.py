"""Knowledge distillation: Hinton soft targets + FitNets intermediate hints.

References:
    Hinton, Vinyals, Dean, *Distilling the Knowledge in a Neural Network*,
    arXiv:1503.02531, 2015.
    Romero et al., *FitNets: Hints for Thin Deep Nets*, ICLR 2015,
    arXiv:1412.6550.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class HintProjector(nn.Module):
    """Project student features into teacher space (1x1 conv + BN + adaptive pooling)."""

    def __init__(self, student_ch: int, teacher_ch: int):
        super().__init__()
        self.proj = nn.Conv2d(student_ch, teacher_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(teacher_ch)

    def forward(self, feat_s: torch.Tensor, target_hw=None):
        f = self.bn(self.proj(feat_s))
        if target_hw is not None and f.shape[-2:] != target_hw:
            f = F.adaptive_avg_pool2d(f, target_hw)
        return f


class DistillLoss(nn.Module):
    """``(1-a)*CE + a*T^2*KL(p_t^T || p_s^T) + w*||P(f_s) - f_t||^2``.

    ``T^2`` compensates the gradient scale of soft targets, as in Hinton et al.
    When ``labels is None`` the loss degenerates to pure soft-target KD, which is
    how unlabeled samples are used without leaking ground truth.
    """

    def __init__(self, temperature: float = 4.0, alpha: float = 0.7,
                 hint_weight: float = 0.0, label_smoothing: float = 0.0):
        super().__init__()
        self.T = temperature
        self.alpha = alpha
        self.hint_weight = hint_weight
        self.label_smoothing = label_smoothing

    def forward(self, s_logits, t_logits, labels=None, s_feat=None, t_feat=None, projector=None):
        t_prob = F.softmax(t_logits.detach() / self.T, dim=1)
        s_logprob = F.log_softmax(s_logits / self.T, dim=1)
        kd = F.kl_div(s_logprob, t_prob, reduction="batchmean") * (self.T ** 2)
        if labels is None:
            ce = s_logits.new_zeros(())
            loss = kd
        else:
            ce = F.cross_entropy(s_logits, labels, label_smoothing=self.label_smoothing)
            loss = (1.0 - self.alpha) * ce + self.alpha * kd

        hint = s_logits.new_zeros(())
        if self.hint_weight > 0 and s_feat is not None and t_feat is not None and projector is not None:
            fs = projector(s_feat, target_hw=t_feat.shape[-2:])
            hint = F.mse_loss(fs, t_feat.detach())
            loss = loss + self.hint_weight * hint
        return loss, dict(ce=ce.item(), kd=kd.item(), hint=hint.item())
