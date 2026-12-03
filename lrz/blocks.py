"""Basic building blocks.

RepBlock: three branches at training time / one 3x3 conv at inference time.
InvertedResidual: MobileNetV2 bottleneck, used as a comparison baseline.

References:
    Ding et al., *RepVGG*, CVPR 2021, arXiv:2101.03697.
    Sandler et al., *MobileNetV2*, CVPR 2018, arXiv:1801.04381.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def conv_bn(in_ch: int, out_ch: int, kernel: int, stride: int, padding: int,
            groups: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel, stride, padding, groups=groups, bias=False),
        nn.BatchNorm2d(out_ch),
    )


class RepBlock(nn.Module):
    """Training: 3x3-BN + 1x1-BN (+ identity-BN). Inference: one 3x3 conv + bias.

    After folding, the network becomes a plain serial stack of ``3x3 conv ->
    ReLU`` with no residual additions, no branches and no concatenation. Peak
    activation memory drops, and structured pruning no longer has to align
    shortcut channels.
    """

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, deploy: bool = False):
        super().__init__()
        self.in_ch, self.out_ch, self.stride = in_ch, out_ch, stride
        self.deploy = deploy
        self.relu = nn.ReLU(inplace=True)

        if deploy:
            self.rbr_reparam = nn.Conv2d(in_ch, out_ch, 3, stride, 1, bias=True)
        else:
            self.rbr_3x3 = conv_bn(in_ch, out_ch, 3, stride, 1)
            self.rbr_1x1 = conv_bn(in_ch, out_ch, 1, stride, 0)
            self.rbr_identity = (nn.BatchNorm2d(in_ch)
                                 if (in_ch == out_ch and stride == 1) else None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.relu(self.rbr_reparam(x))
        out = self.rbr_3x3(x) + self.rbr_1x1(x)
        if self.rbr_identity is not None:
            out = out + self.rbr_identity(x)
        return self.relu(out)

    def __repr__(self):
        mode = "deploy" if self.deploy else "train"
        return f"RepBlock({self.in_ch}->{self.out_ch}, stride={self.stride}, {mode})"


class InvertedResidual(nn.Module):
    """MobileNetV2 inverted residual with a linear bottleneck (baseline only)."""

    def __init__(self, in_ch: int, out_ch: int, stride: int, expand_ratio: float = 4.0):
        super().__init__()
        hidden = max(in_ch, int(round(in_ch * expand_ratio)))
        self.use_res = (stride == 1 and in_ch == out_ch)
        layers = []
        if expand_ratio != 1:
            layers += [nn.Conv2d(in_ch, hidden, 1, bias=False),
                       nn.BatchNorm2d(hidden), nn.ReLU6(inplace=True)]
        layers += [
            nn.Conv2d(hidden, hidden, 3, stride, 1, groups=hidden, bias=False),
            nn.BatchNorm2d(hidden), nn.ReLU6(inplace=True),
            nn.Conv2d(hidden, out_ch, 1, bias=False), nn.BatchNorm2d(out_ch),
        ]
        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv(x)
        return x + out if self.use_res else out


class ConvReLU(nn.Module):
    """Minimal deployment unit: one conv + bias + ReLU, easy to prune / quantize / export."""

    def __init__(self, conv: nn.Conv2d, relu: bool = True):
        super().__init__()
        self.conv = conv
        self.relu = nn.ReLU(inplace=True) if relu else nn.Identity()

    def forward(self, x):
        return self.relu(self.conv(x))
