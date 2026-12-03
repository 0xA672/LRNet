"""Structured channel pruning: L1 filter pruning with one-shot pruning + fine-tuning.

Reference: Li et al., *Pruning Filters for Efficient ConvNets*, ICLR 2017,
arXiv:1608.08710.

Precondition: the model has been flattened by :func:`to_deploy_sequential` into
a purely serial stack of 3x3 convolutions. With no residual additions and no
branch concatenations, pruning an output channel only requires pruning the
matching input channel of the next convolution and the classifier head -- no
shortcut alignment is needed. FLOPs and parameter count therefore drop for real,
not via a sparse mask.

Sensitivity is not uniform across layers. The stem sees raw pixels and the last
convolution feeds the classifier directly, so both are protected by default.
Per-layer ratios and a floor on retained channels are supported.
"""
from __future__ import annotations

import copy
import math
from typing import Sequence

import torch
import torch.nn as nn

from .blocks import ConvReLU


def _resolve_ratios(ratio: float, layer_ratios: Sequence[float] | dict | None,
                    n_layers: int, skip_first: int, skip_last: int) -> list[float]:
    """Build a per-convolution ratio vector, zeroing out protected layers."""
    if isinstance(layer_ratios, dict):
        base = [float(ratio)] * n_layers
        for k, v in layer_ratios.items():
            base[int(k)] = float(v)
    elif layer_ratios is not None:
        base = [float(v) for v in layer_ratios]
        if len(base) != n_layers:
            raise ValueError(f"layer_ratios has {len(base)} entries, expected {n_layers}")
    else:
        base = [float(ratio)] * n_layers

    for i in range(n_layers):
        if i < skip_first or i >= n_layers - skip_last:
            base[i] = 0.0
    for i, r in enumerate(base):
        if not 0.0 <= r < 1.0:
            raise ValueError(f"ratio for layer {i} must be in [0, 1), got {r}")
    return base


def prune_deploy_model(model: nn.Sequential, ratio: float = 0.25,
                       layer_ratios: Sequence[float] | dict | None = None,
                       skip_first: int = 1, skip_last: int = 1,
                       min_keep: int = 8,
                       min_keep_ratio: float = 0.25) -> tuple[nn.Sequential, dict]:
    """Prune output channels by |W|_1 and cascade indices into the next layer.

    Args:
        ratio: default pruning fraction for every convolution.
        layer_ratios: optional list (one entry per convolution) or dict
            ``{layer_index: ratio}`` overriding ``ratio``.
        skip_first / skip_last: number of leading / trailing convolutions left
            untouched. Defaults protect the stem and the layer feeding the head.
        min_keep: absolute floor on retained output channels per layer.
        min_keep_ratio: relative floor, e.g. 0.25 keeps at least a quarter of
            the original channels even for a very thin layer.
    """
    if not 0.0 <= ratio < 1.0:
        raise ValueError("ratio must be in [0, 1)")
    if not 0.0 <= min_keep_ratio <= 1.0:
        raise ValueError("min_keep_ratio must be in [0, 1]")

    model = copy.deepcopy(model)
    crelus = [(i, m) for i, m in enumerate(model) if isinstance(m, ConvReLU)]
    if not crelus:
        raise ValueError("No ConvReLU layers found. Re-parameterize and flatten "
                         "the model into a deploy sequential first.")

    n_layers = len(crelus)
    skip_first = max(0, min(int(skip_first), n_layers))
    skip_last = max(0, min(int(skip_last), n_layers - skip_first))
    ratios = _resolve_ratios(ratio, layer_ratios, n_layers, skip_first, skip_last)

    keep_out: list[torch.Tensor] = []
    layer_log = []
    for layer_no, ((_, m), r) in enumerate(zip(crelus, ratios)):
        conv = m.conv
        n = conv.out_channels
        target = int(round(n * (1.0 - r)))
        floor = max(int(min_keep), int(math.ceil(n * min_keep_ratio)))
        k = min(n, max(target, floor))
        scores = conv.weight.detach().abs().sum(dim=(1, 2, 3))
        idx = torch.argsort(scores, descending=True)[:k]
        keep_out.append(torch.sort(idx).values)
        layer_log.append(dict(layer=layer_no, before=n, after=k, ratio=r,
                              protected=(r == 0.0 and
                                         (layer_no < skip_first or
                                          layer_no >= n_layers - skip_last))))

    prev_keep = None
    for (i, m), keep in zip(crelus, keep_out):
        conv = m.conv
        w = conv.weight.detach().clone()
        if prev_keep is not None:
            w = w.index_select(1, prev_keep.to(w.device))
        w = w.index_select(0, keep.to(w.device))
        b = (conv.bias.detach().clone().index_select(0, keep.to(conv.bias.device))
             if conv.bias is not None else None)

        new_conv = nn.Conv2d(
            in_channels=w.shape[1], out_channels=w.shape[0],
            kernel_size=conv.kernel_size, stride=conv.stride, padding=conv.padding,
            dilation=conv.dilation, groups=1, bias=b is not None,
        )
        with torch.no_grad():
            new_conv.weight.copy_(w)
            if b is not None:
                new_conv.bias.copy_(b)
        m.conv = new_conv
        prev_keep = keep

    # GAP + Flatten produces one value per channel: slice the head with the same indices.
    for idx, layer in enumerate(model):
        if isinstance(layer, nn.Linear):
            w = layer.weight.detach().clone().index_select(1, prev_keep.to(layer.weight.device))
            new_lin = nn.Linear(w.shape[1], layer.out_features, bias=layer.bias is not None)
            with torch.no_grad():
                new_lin.weight.copy_(w)
                if layer.bias is not None:
                    new_lin.bias.copy_(layer.bias.detach().clone())
            model[idx] = new_lin
            break

    model.out_channels = int(prev_keep.numel())
    info = dict(ratio=ratio, layer_ratios=ratios, skip_first=skip_first,
                skip_last=skip_last, min_keep=min_keep,
                min_keep_ratio=min_keep_ratio, layers=layer_log,
                final_channels=model.out_channels)
    return model, info


@torch.no_grad()
def verify_prune_equivalence(model: nn.Sequential, ratio: float = 0.0,
                             input_shape=(2, 3, 32, 32)) -> float:
    """With ratio=0, pruning must be an exact identity transform."""
    model.eval()
    x = torch.randn(*input_shape)
    y0 = model(x)
    pruned, _ = prune_deploy_model(model, ratio=ratio, skip_first=0, skip_last=0,
                                   min_keep=10 ** 6, min_keep_ratio=1.0)
    pruned.eval()
    y1 = pruned(x)
    diff = (y0 - y1).abs().max().item()
    if ratio == 0.0 and diff > 1e-5:
        raise AssertionError(f"Zero-ratio pruning must not change outputs, diff={diff:.3e}")
    return diff
