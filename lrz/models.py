"""Model definitions: an isomorphic large teacher + small student, plus a MobileNetV2 baseline."""
from __future__ import annotations

import copy
from typing import Sequence

import torch
import torch.nn as nn

from .blocks import RepBlock, InvertedResidual


class RepNet(nn.Module):
    """A purely serial stack of RepBlocks.

    After folding it is a single-path 3x3 convolutional network with no residual
    connections and no concatenation. Stage channels grow as width, 2*width,
    4*width; the first block of stage 1/2 downsamples with stride 2.
    """

    def __init__(self, num_classes: int = 10, width: int = 24,
                 num_blocks: Sequence[int] = (1, 2, 2), dropout: float = 0.1,
                 deploy: bool = False, in_ch: int = 3):
        super().__init__()
        self.num_classes = num_classes
        self.width = width
        self.config = dict(num_classes=num_classes, width=width,
                           num_blocks=list(num_blocks), dropout=dropout, in_ch=in_ch)

        self.stem = RepBlock(in_ch, width, stride=1, deploy=deploy)
        channels = [width, width * 2, width * 4][:len(num_blocks)]
        blocks: list[nn.Module] = []
        prev = width
        for i, (n, c) in enumerate(zip(num_blocks, channels)):
            for b in range(n):
                stride = 2 if (i > 0 and b == 0) else 1
                blocks.append(RepBlock(prev, c, stride=stride, deploy=deploy))
                prev = c
        self.stages = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(prev, num_classes))
        self.out_channels = prev

    def iter_blocks(self):
        yield self.stem
        for b in self.stages:
            yield b

    def extract(self, x: torch.Tensor) -> torch.Tensor:
        return self.stages(self.stem(x))

    def forward(self, x: torch.Tensor, return_feat: bool = False):
        feat = self.extract(x)
        v = self.pool(feat).flatten(1)
        logits = self.head(v)
        return (logits, feat) if return_feat else logits


class MobileNetV2Lite(nn.Module):
    """Baseline: a small MobileNetV2 inverted-residual network (no re-parameterization)."""

    def __init__(self, num_classes: int = 10, width: int = 24,
                 num_blocks: Sequence[int] = (1, 2, 2), dropout: float = 0.1,
                 in_ch: int = 3, **_):
        super().__init__()
        self.num_classes = num_classes
        self.config = dict(num_classes=num_classes, width=width,
                           num_blocks=list(num_blocks), dropout=dropout, in_ch=in_ch)
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, width, 3, 1, 1, bias=False),
            nn.BatchNorm2d(width), nn.ReLU6(inplace=True),
        )
        channels = [width, width * 2, width * 4][:len(num_blocks)]
        layers, prev = [], width
        for i, (n, c) in enumerate(zip(num_blocks, channels)):
            for b in range(n):
                stride = 2 if (i > 0 and b == 0) else 1
                layers.append(InvertedResidual(prev, c, stride, expand_ratio=4.0))
                prev = c
        self.stages = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(prev, num_classes))
        self.out_channels = prev

    def iter_blocks(self):
        return iter([])

    def extract(self, x):
        return self.stages(self.stem(x))

    def forward(self, x, return_feat: bool = False):
        feat = self.extract(x)
        logits = self.head(self.pool(feat).flatten(1))
        return (logits, feat) if return_feat else logits


def build_model(name: str = "repnet", **kwargs) -> nn.Module:
    name = name.lower()
    if name in ("repnet", "rep", "lrnet"):
        return RepNet(**kwargs)
    if name in ("mobilenetv2", "mbv2", "mobilenet"):
        return MobileNetV2Lite(**kwargs)
    raise ValueError(f"unknown model: {name}")


def build_teacher(cfg: dict) -> nn.Module:
    """A scaled-up, structurally isomorphic RepNet makes hint alignment easier."""
    return RepNet(
        num_classes=cfg["num_classes"],
        width=cfg["teacher_width"],
        num_blocks=cfg["teacher_num_blocks"],
        dropout=cfg.get("dropout", 0.1),
    )


def clone_deploy_head(model: nn.Module) -> nn.Module:
    return copy.deepcopy(model.head)
