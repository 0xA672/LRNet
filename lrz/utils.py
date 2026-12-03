"""Shared utilities: seeding, logging, checkpoints, configuration."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


def load_config(path: str | os.PathLike) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(obj, path: str | os.PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_ckpt(state: dict, path: str | os.PathLike) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_ckpt(path: str | os.PathLike, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum, self.count, self.last = 0.0, 0, 0.0

    def update(self, value: float, n: int = 1):
        self.last = float(value)
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self):
        return self.sum / max(self.count, 1)


def cosine_lr(optimizer, base_lr: float, epoch: int, total_epochs: int, warmup: int = 0):
    import math

    if epoch < warmup:
        lr = base_lr * (epoch + 1) / max(warmup, 1)
    else:
        t = (epoch - warmup) / max(total_epochs - warmup, 1)
        lr = 0.5 * base_lr * (1.0 + math.cos(math.pi * t))
    for group in optimizer.param_groups:
        group["lr"] = lr
    return lr


def count_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def apply_overrides(cfg: dict, pairs: list[str]) -> dict:
    """Apply ``a.b.c=value`` CLI overrides to a nested config (YAML-typed values)."""
    for pair in pairs or []:
        if "=" not in pair:
            raise ValueError(f"Override must be key=value, got: {pair}")
        key, raw = pair.split("=", 1)
        value = yaml.safe_load(raw)
        cur = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            if p not in cur:
                cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = value
    return cfg


def build_arg_parser(description: str):
    import argparse

    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--set", nargs="*", default=[],
                   help="Config overrides, e.g. train.epochs=3 model.width=8")
    p.add_argument("--output", default=None, help="Output directory override")
    return p
