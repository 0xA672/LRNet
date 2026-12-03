"""Resource profiling: parameters, MACs/FLOPs, peak activation, CPU latency, accuracy.

Conventions:

* 1 MAC = 2 FLOPs (multiply and add counted separately), as in most efficient-CNN papers.
* ``peak_activation_kb`` is the largest *single output tensor* seen during the
  forward pass. It approximates the peak SRAM an MCU / edge device must hold and
  is often a tighter bottleneck than parameter count.

Hook registration is deliberately explicit: :class:`FakeQuantConv2d` owns an
inner :class:`nn.Conv2d`, so ``model.modules()`` yields both. Registering hooks
on both is a latent double-counting bug -- it happens to be harmless today only
because ``FakeQuantConv2d.forward`` calls ``F.conv2d`` instead of the inner
module. We exclude inner convolutions structurally so the accounting stays
correct even if that implementation changes.
"""
from __future__ import annotations

import time

import torch
import torch.nn as nn

from .quant import FakeQuantConv2d


def count_params(model: nn.Module) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return dict(total=int(total), trainable=int(trainable),
                fp32_mb=round(total * 4 / 1024 ** 2, 4),
                int8_mb=round(total / 1024 ** 2, 4))


def _inner_fq_convs(model: nn.Module) -> set[int]:
    """Ids of nn.Conv2d instances owned by a FakeQuantConv2d wrapper."""
    return {id(m.conv) for m in model.modules()
            if isinstance(m, FakeQuantConv2d) and isinstance(m.conv, nn.Conv2d)}


def _iter_stat_modules(model: nn.Module):
    """Yield each arithmetic layer exactly once, without nested duplicates."""
    inner = _inner_fq_convs(model)
    for m in model.modules():
        if isinstance(m, FakeQuantConv2d):
            yield m
        elif isinstance(m, (nn.Conv2d, nn.Linear)) and id(m) not in inner:
            yield m


@torch.no_grad()
def count_flops(model: nn.Module, input_shape=(1, 3, 32, 32)) -> dict:
    hooks, macs, counted = [], [0], [0]

    def hook(m, inp, out):
        x = inp[0]
        if isinstance(m, FakeQuantConv2d):
            conv = m.conv
            cin, cout = x.shape[1], out.shape[1]
            kh, kw = conv.kernel_size
            groups = conv.groups
            h, w = out.shape[-2:]
            macs[0] += int(cout * h * w * (cin // groups) * kh * kw)
            counted[0] += 1
        elif isinstance(m, nn.Conv2d):
            cin, cout = x.shape[1], out.shape[1]
            kh, kw = m.kernel_size
            groups = m.groups
            h, w = out.shape[-2:]
            macs[0] += int(cout * h * w * (cin // groups) * kh * kw)
            counted[0] += 1
        elif isinstance(m, nn.Linear):
            macs[0] += int(x.shape[-1] * out.shape[-1])
            counted[0] += 1

    for m in _iter_stat_modules(model):
        hooks.append(m.register_forward_hook(hook))
    model.eval()
    model(torch.randn(*input_shape))
    for h in hooks:
        h.remove()
    return dict(macs=int(macs[0]), flops=int(macs[0] * 2),
                mflops=round(macs[0] * 2 / 1e6, 3),
                counted_layers=int(counted[0]))


@torch.no_grad()
def activation_peak(model: nn.Module, input_shape=(1, 3, 32, 32)) -> dict:
    hooks, peak, total = [], [0], [0]
    inner = _inner_fq_convs(model)

    def hook(m, inp, out):
        tensors = out if isinstance(out, (tuple, list)) else (out,)
        for t in tensors:
            if torch.is_tensor(t) and t.is_floating_point():
                nbytes = t.numel() * t.element_size()
                peak[0] = max(peak[0], nbytes)
                total[0] += nbytes

    for m in model.modules():
        if id(m) in inner:
            continue  # never invoked directly by FakeQuantConv2d.forward
        is_leaf = len(list(m.children())) == 0
        if is_leaf or isinstance(m, FakeQuantConv2d):
            hooks.append(m.register_forward_hook(hook))
    model.eval()
    model(torch.randn(*input_shape))
    for h in hooks:
        h.remove()
    return dict(peak_kb=round(peak[0] / 1024, 2),
                total_kb=round(total[0] / 1024, 2))


@torch.no_grad()
def measure_latency(model: nn.Module, input_shape=(1, 3, 32, 32),
                    warmup: int = 10, runs: int = 50) -> float:
    model.eval()
    x = torch.randn(*input_shape)
    for _ in range(warmup):
        model(x)
    ts = []
    for _ in range(runs):
        t0 = time.perf_counter()
        model(x)
        ts.append((time.perf_counter() - t0) * 1000.0)
    ts.sort()
    return round(ts[len(ts) // 2], 3)


@torch.no_grad()
def accuracy(model: nn.Module, loader, device="cpu") -> dict:
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    for batch in loader:
        x = batch[0].to(device)
        y = batch[1].to(device)
        logits = model(x)
        loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return dict(top1=round(100.0 * correct / max(total, 1), 3),
                loss=round(loss_sum / max(total, 1), 5), n=int(total))


def resource_profile(model: nn.Module, input_shape=(1, 3, 32, 32),
                     runs: int = 50, device="cpu") -> dict:
    params = count_params(model)
    flops = count_flops(model, input_shape)
    act = activation_peak(model, input_shape)
    latency = measure_latency(model, input_shape, runs=runs)
    return dict(params=params["total"], params_m=round(params["total"] / 1e6, 4),
                fp32_mb=params["fp32_mb"], int8_mb=params["int8_mb"],
                mflops=flops["mflops"], macs=flops["macs"],
                peak_activation_kb=act["peak_kb"], total_activation_kb=act["total_kb"],
                cpu_latency_ms=latency,
                input_shape=list(input_shape))
