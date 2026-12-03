"""Structural re-parameterization: fold a multi-branch RepBlock into one 3x3 conv.

For each branch, ``conv(W) + BN(mu, sigma^2, gamma, beta)`` is equivalent to::

    W_hat = gamma / sqrt(sigma^2 + eps) * W
    b_hat = beta - gamma * mu / sqrt(sigma^2 + eps) + gamma / sqrt(...) * b_conv

The 1x1 branch is zero-padded into the 3x3 centre; the identity branch is a 3x3
identity kernel scaled per channel. Finally ``W = sum_b W_hat_b`` and
``b = sum_b b_hat_b``.

Reference: Ding et al., *RepVGG: Making VGG-style ConvNets Great Again*,
CVPR 2021, arXiv:2101.03697.
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .blocks import RepBlock, ConvReLU


def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    """Return (W_fused, b_fused) using BN running statistics (inference semantics)."""
    std = (bn.running_var + bn.eps).sqrt()
    scale = (bn.weight / std).reshape(-1, 1, 1, 1)
    w = conv.weight * scale
    bias_conv = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
    b = (bias_conv - bn.running_mean) * (bn.weight / std) + bn.bias
    return w, b


def _identity_kernel_bias(block: RepBlock, ref_w: torch.Tensor):
    bn = block.rbr_identity
    std = (bn.running_var + bn.eps).sqrt()
    w = bn.weight / std
    b = bn.bias - bn.weight * bn.running_mean / std
    k = torch.zeros_like(ref_w)
    for i in range(block.in_ch):
        k[i, i, 1, 1] = w[i]
    return k, b


def reparameterize_block(block: RepBlock) -> None:
    """Fold a single RepBlock in place. The model must be in eval mode."""
    if block.deploy:
        return
    k3, b3 = fuse_conv_bn(block.rbr_3x3[0], block.rbr_3x3[1])
    k1, b1 = fuse_conv_bn(block.rbr_1x1[0], block.rbr_1x1[1])
    k1 = F.pad(k1, [1, 1, 1, 1])

    kernel, bias = k3 + k1, b3 + b1
    if block.rbr_identity is not None:
        kid, bid = _identity_kernel_bias(block, kernel)
        kernel, bias = kernel + kid, bias + bid

    # Create the replacement on the fused tensors' device/dtype *before* copying,
    # then assign once. Never construct a CPU module, copy into it and move it
    # afterwards: a future refactor can easily leave CPU parameters behind.
    conv = nn.Conv2d(block.in_ch, block.out_ch, 3, block.stride, 1, bias=True).to(
        device=kernel.device, dtype=kernel.dtype)
    conv.weight.data.copy_(kernel)
    conv.bias.data.copy_(bias)

    for attr in ("rbr_3x3", "rbr_1x1", "rbr_identity"):
        if hasattr(block, attr) and getattr(block, attr) is not None:
            delattr(block, attr)
    block.rbr_reparam = conv
    block.deploy = True


def switch_to_deploy(model: nn.Module) -> nn.Module:
    """Fold every RepBlock in the model. Call ``model.eval()`` first."""
    for m in model.modules():
        if isinstance(m, RepBlock):
            reparameterize_block(m)
    return model


def to_deploy_sequential(model: nn.Module) -> nn.Sequential:
    """Flatten a folded RepNet into ConvReLU + GAP + classifier head.

    With no cross-layer shortcut, structured pruning only needs to slice adjacent
    convolutions. No residual channel alignment is required -- a useful side
    effect of re-parameterization beyond raw inference speed.
    """
    blocks = list(model.iter_blocks())
    if not blocks:
        raise ValueError("to_deploy_sequential supports RepNet only; "
                         "use MobileNetV2Lite as-is")

    layers: list[nn.Module] = []
    for b in blocks:
        if not getattr(b, "deploy", False):
            raise RuntimeError("Call switch_to_deploy(model) first")
        layers.append(ConvReLU(copy.deepcopy(b.rbr_reparam), relu=True))

    layers += [nn.AdaptiveAvgPool2d(1), nn.Flatten(1)]
    for layer in model.head:
        layers.append(copy.deepcopy(layer))
    seq = nn.Sequential(*layers)
    seq.out_channels = model.out_channels
    seq.config = dict(model.config, deploy=True)
    return seq


@torch.no_grad()
def verify_reparam_equivalence(model: nn.Module, input_shape=(2, 3, 32, 32), tol: float = 1e-4):
    """Assert train-time multi-branch and deploy-time single-path outputs match.

    Returns ``(max_abs_diff, deploy_model)``. This is the most important
    numerical correctness check in the implementation.
    """
    model.eval()
    ref = next(model.parameters())
    x = torch.randn(*input_shape, dtype=ref.dtype, device=ref.device)
    y_train = model(x).clone()

    switch_to_deploy(model)
    y_folded = model(x).clone()
    deploy = to_deploy_sequential(model)
    deploy.eval()
    y_deploy = deploy(x).clone()

    d1 = (y_train - y_folded).abs().max().item()
    d2 = (y_train - y_deploy).abs().max().item()
    diff = max(d1, d2)
    if diff > tol:
        raise AssertionError(f"Re-parameterization is not equivalent: "
                             f"max diff={diff:.3e} > tol={tol}")
    return diff, deploy
