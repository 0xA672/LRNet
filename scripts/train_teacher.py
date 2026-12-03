#!/usr/bin/env python3
"""Stage 1: train the large teacher on the few-label subset only.

The teacher exists only during training; ground-truth labels of unlabeled
samples are never exposed to it.

Usage: python scripts/train_teacher.py --config configs/default.yaml --set train.epochs=3
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F
from tqdm import tqdm

from lrz.data import get_loaders, get_supervised_loader
from lrz.metrics import accuracy
from lrz.models import build_teacher
from lrz.utils import (apply_overrides, build_arg_parser, cosine_lr,
                       load_config, save_ckpt, save_json, set_seed)


def resolve(path: str) -> str:
    return path if os.path.exists(path) else os.path.join(ROOT, path)


def main():
    ap = build_arg_parser("Train the LRNet teacher model")
    ap.add_argument("--save", default=None)
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    apply_overrides(cfg, args.set)
    set_seed(cfg.get("seed", 42))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    bundle = get_loaders(cfg)
    sup_loader = get_supervised_loader(cfg)
    mcfg = cfg["model"]
    tcfg = dict(num_classes=bundle.num_classes,
                teacher_width=mcfg["teacher_width"],
                teacher_num_blocks=mcfg["teacher_num_blocks"],
                dropout=mcfg.get("dropout", 0.1))
    teacher = build_teacher(tcfg).to(device)
    n_params = sum(p.numel() for p in teacher.parameters())
    print(f"[teacher] params={n_params:,} labeled={bundle.n_labeled} device={device}")

    t = cfg["train"]
    opt = torch.optim.SGD(teacher.parameters(), lr=t["lr"], momentum=t["momentum"],
                          weight_decay=t["weight_decay"])
    best = 0.0
    for epoch in range(int(t["epochs"])):
        teacher.train()
        lr = cosine_lr(opt, t["lr"], epoch, int(t["epochs"])) if t.get("cosine", True) else t["lr"]
        pbar = tqdm(sup_loader, desc=f"teacher ep{epoch + 1}/{t['epochs']}", leave=False)
        running = 0.0
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(teacher(x), y, label_smoothing=t.get("label_smoothing", 0.0))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.4f}")
        acc = accuracy(teacher, bundle.test_loader, device)["top1"]
        best = max(best, acc)
        print(f"[teacher] epoch {epoch + 1}: loss={running / max(len(sup_loader), 1):.4f} "
              f"test_acc={acc:.2f}% best={best:.2f}%")

    out_dir = args.output or os.path.join(ROOT, cfg["deploy"]["output_dir"])
    os.makedirs(out_dir, exist_ok=True)
    save_path = args.save or os.path.join(out_dir, "teacher.pt")
    save_ckpt(dict(state_dict=teacher.state_dict(), config=tcfg,
                   best_acc=best, num_classes=bundle.num_classes), save_path)
    save_json(dict(best_acc=best, labeled=bundle.n_labeled, params=n_params),
              os.path.join(out_dir, "teacher_metrics.json"))
    print(f"[teacher] saved -> {save_path}")
    return save_path


if __name__ == "__main__":
    main()
