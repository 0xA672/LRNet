#!/usr/bin/env python3
"""Evaluate any checkpoint: accuracy + full resource profile.

Usage: python scripts/evaluate.py --ckpt runs/deploy_final.pt
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch

from lrz.data import get_loaders
from lrz.metrics import accuracy, resource_profile
from lrz.models import build_model
from lrz.utils import apply_overrides, build_arg_parser, load_ckpt, load_config, save_json


def resolve(path: str) -> str:
    return path if os.path.exists(path) else os.path.join(ROOT, path)


def load_any(path: str):
    obj = load_ckpt(path, map_location="cpu")
    if "model" in obj and isinstance(obj["model"], torch.nn.Module):
        return obj["model"]
    if "state_dict" in obj:
        cfg = dict(obj.get("config", {}))
        arch = cfg.pop("arch", "repnet")
        model = build_model(arch, **cfg)
        model.load_state_dict(obj["state_dict"])
        return model
    raise ValueError(f"Unrecognized checkpoint: {path}")


def main():
    ap = build_arg_parser("Evaluate accuracy and resource cost of a checkpoint")
    ap.add_argument("--ckpt", default="runs/deploy_final.pt")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))
    apply_overrides(cfg, args.set)

    model = load_any(resolve(args.ckpt))
    model.eval()
    bundle = get_loaders(cfg)
    size = int(cfg["data"].get("image_size", 32))

    acc = accuracy(model, bundle.test_loader, "cpu")
    prof = resource_profile(model, (1, 3, size, size), runs=50)
    result = dict(ckpt=os.path.abspath(resolve(args.ckpt)), **acc, **prof)
    print("=" * 68)
    print(f"checkpoint : {result['ckpt']}")
    print(f"top1       : {result['top1']:.2f}%  (n={result['n']})")
    print(f"params     : {result['params']:,}  ({result['params_m']} M, "
          f"fp32 {result['fp32_mb']} MB / int8 {result['int8_mb']} MB)")
    print(f"compute    : {result['mflops']} MFLOPs  ({result['macs']:,} MACs)")
    print(f"activation : peak {result['peak_activation_kb']} KB / "
          f"total {result['total_activation_kb']} KB")
    print(f"latency    : {result['cpu_latency_ms']} ms / image (CPU, bs=1)")
    print("=" * 68)

    if args.report:
        save_json(result, args.report)
        print(f"report -> {args.report}")
    return result


if __name__ == "__main__":
    main()
