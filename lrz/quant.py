"""INT8 quantization: symmetric affine quantization with a straight-through estimator.

Weights are quantized per output channel, activations per tensor:

    scale = absmax / (2^(b-1) - 1)

Rounding uses ``torch.round``; gradients pass through unchanged via STE.

References:
    Jacob et al., *Quantization and Training of Neural Networks for Efficient
    Integer-Arithmetic-Only Inference*, CVPR 2018, pp. 2704-2713.
    Krishnamoorthi, *Quantizing deep convolutional networks for efficient
    inference: A whitepaper*, arXiv:1806.08342, 2018.

Design note: we do not depend on framework-specific quantization APIs. A small
self-contained fake-quant operator keeps the semantics identical across the
whole chain: KD/SSL training -> re-parameterization -> pruning -> QAT -> export.

Activation range tracking has two *explicit* modes instead of overloading
``module.training``:

* QAT (``training=True``): ranges are updated online during fine-tuning.
* PTQ (``calibrate_mode=True``): ranges are collected by :func:`calibrate_activations`
  on a calibration set, with the model left in eval mode throughout.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import ConvReLU


def _qmax(bits: int) -> int:
    return 2 ** (bits - 1) - 1


def fake_quant(x: torch.Tensor, scale: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Symmetric fake quantization with STE: dequantized value forward, identity backward."""
    qmax = _qmax(bits)
    q = torch.round(x / scale).clamp(-qmax, qmax) * scale
    return x + (q - x).detach()


class FakeQuantConv2d(nn.Module):
    """Conv2d with per-channel weight and per-tensor activation fake quantization."""

    def __init__(self, conv: nn.Conv2d, bits: int = 8, act_decay: float = 0.99):
        super().__init__()
        self.conv = conv
        self.bits = bits
        self.qmax = _qmax(bits)
        self.act_decay = act_decay
        # Plain Python flag: controls calibration only, never training/eval semantics.
        self.calibrate_mode = False
        self.register_buffer("act_scale", torch.tensor(1.0))
        self.register_buffer("scale_initialized", torch.tensor(False))

    def weight_scale(self):
        w = self.conv.weight.detach()
        amax = w.abs().amax(dim=(1, 2, 3)).clamp_min(1e-8)
        return (amax / self.qmax).reshape(-1, 1, 1, 1)

    @torch.no_grad()
    def update_act_scale(self, x: torch.Tensor) -> None:
        """Enlarge the activation range monotonically, with a slow decay fallback.

        The first observation initializes the scale directly instead of decaying
        from the sentinel value 1.0, which would otherwise keep activations in a
        far-too-wide range for many steps.
        """
        cur = max(x.detach().abs().amax().item() / self.qmax, 1e-8)
        if not bool(self.scale_initialized):
            self.act_scale.fill_(cur)
            self.scale_initialized.fill_(True)
        else:
            self.act_scale.fill_(max(cur, float(self.act_scale.item()) * self.act_decay))

    def forward(self, x: torch.Tensor):
        w_q = fake_quant(self.conv.weight, self.weight_scale(), self.bits)
        if self.calibrate_mode or self.training:
            self.update_act_scale(x)
        a_q = fake_quant(x, self.act_scale, self.bits)
        return F.conv2d(a_q, w_q, self.conv.bias, self.conv.stride,
                        self.conv.padding, self.conv.dilation, self.conv.groups)


def apply_fake_quant(model: nn.Module, bits: int = 8) -> nn.Module:
    """Replace every ConvReLU convolution in a deploy sequential with FakeQuantConv2d."""
    n = 0
    for m in model.modules():
        if isinstance(m, ConvReLU) and isinstance(m.conv, nn.Conv2d):
            fq = FakeQuantConv2d(m.conv, bits=bits)
            fq.train(m.training)  # newly built modules default to training=True
            m.conv = fq
            n += 1
    if n == 0:
        raise ValueError("No quantizable Conv2d found. Re-parameterize and flatten "
                         "the model into a deploy sequential first.")
    return model


def set_calibrate_mode(model: nn.Module, enabled: bool) -> None:
    for m in model.modules():
        if isinstance(m, FakeQuantConv2d):
            m.calibrate_mode = enabled


@torch.no_grad()
def calibrate_activations(model: nn.Module, calib_loader,
                          max_batches: int = 20) -> int:
    """Collect activation ranges for PTQ without touching ``module.training``.

    The model stays in eval mode; only ``calibrate_mode`` is toggled. Returns the
    number of calibration batches consumed.
    """
    model.eval()
    set_calibrate_mode(model, True)
    used = 0
    try:
        for batch in calib_loader:
            if used >= max_batches:
                break
            x = batch[0] if isinstance(batch, (list, tuple)) else batch
            model(x)
            used += 1
    finally:
        set_calibrate_mode(model, False)
    return used


@torch.no_grad()
def _int8_weight(conv: FakeQuantConv2d):
    scale = conv.weight_scale().reshape(-1).cpu().numpy().astype(np.float32)
    w = conv.conv.weight.detach().cpu().numpy()
    wq = np.clip(np.round(w / scale.reshape(-1, 1, 1, 1)), -conv.qmax, conv.qmax).astype(np.int8)
    bias = conv.conv.bias.detach().cpu().numpy().astype(np.float32) if conv.conv.bias is not None else None
    return wq, scale, bias


def export_int8_package(model: nn.Module, out_path: str, bits: int = 8) -> dict:
    """Export a backend-agnostic int8 parameter package.

    Contents: int8 weights, per-channel scales, fp32 biases, convolution metadata,
    per-tensor activation scales, and the fp32 classification head. A target-side
    integer kernel (CMSIS-NN, TFLM, or a custom one) consumes this package.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays, meta = {}, {"bits": bits, "layers": []}
    for i, m in enumerate(model.modules()):
        if not isinstance(m, FakeQuantConv2d):
            continue
        wq, scale, bias = _int8_weight(m)
        arrays[f"w{i}"] = wq
        arrays[f"s{i}"] = scale
        if bias is not None:
            arrays[f"b{i}"] = bias
        meta["layers"].append(dict(
            idx=i, shape=list(wq.shape),
            stride=list(m.conv.stride), padding=list(m.conv.padding),
            groups=m.conv.groups,
            act_scale=float(m.act_scale.item()),
            has_bias=bias is not None,
        ))
    for m in model.modules():
        if isinstance(m, nn.Linear):
            arrays["head_w"] = m.weight.detach().cpu().numpy().astype(np.float32)
            if m.bias is not None:
                arrays["head_b"] = m.bias.detach().cpu().numpy().astype(np.float32)
            meta["head"] = dict(in_features=m.in_features, out_features=m.out_features)
            break
    np.savez_compressed(out_path, **arrays)
    with open(out_path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    int8_bytes = sum(a.nbytes for k, a in arrays.items()
                     if k.startswith("w") and k != "head_w")
    return dict(path=str(out_path), layers=len(meta["layers"]),
                int8_weight_bytes=int(int8_bytes), meta=meta)


def ptq_int8(model: nn.Module, calib_loader, bits: int = 8, out_path: str | None = None,
             max_batches: int = 20, return_model: bool = False):
    """Post-training quantization: calibrate activation ranges, leave weights untouched."""
    m = copy.deepcopy(model).eval()
    apply_fake_quant(m, bits=bits)
    used = calibrate_activations(m, calib_loader, max_batches=max_batches)
    if out_path:
        pkg = export_int8_package(m, out_path, bits=bits)
        pkg["calibration_batches"] = used
    else:
        pkg = dict(calibrated=True, calibration_batches=used, layers=0,
                   int8_weight_bytes=0)
        pkg["layers"] = sum(1 for s in m.modules() if isinstance(s, FakeQuantConv2d))
    if return_model:
        return pkg, m
    return pkg
