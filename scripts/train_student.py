#!/usr/bin/env python3
"""Stage 2: train the small student.

Objective = labeled CE + Hinton KD + FitNets hint
          + teacher soft targets on unlabeled samples
          + FixMatch weak-view pseudo-labels / strong-view consistency

Usage: python scripts/train_student.py --teacher runs/teacher.pt --set train.epochs=3
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch.nn.functional as F
from tqdm import tqdm

from lrz.data import get_loaders
from lrz.distill import DistillLoss, HintProjector
from lrz.metrics import accuracy
from lrz.models import build_model, build_teacher
from lrz.ssl import FixMatchLoss
from lrz.utils import (apply_overrides, build_arg_parser, cosine_lr,
                       load_ckpt, load_config, save_ckpt, save_json, set_seed)


def resolve(path: str) -> str:
    return path if os.path.exists(path) else os.path.join(ROOT, path)


def main():
    ap = build_arg_parser("Train the LRNet student (KD + semi-supervised consistency)")
    ap.add_argument("--teacher", default=None)
    ap.add_argument("--save", default=None)
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    apply_overrides(cfg, args.set)
    set_seed(cfg.get("seed", 42))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    bundle = get_loaders(cfg)
    mcfg = cfg["model"]
    scfg = dict(num_classes=bundle.num_classes, width=mcfg["width"],
                num_blocks=mcfg["num_blocks"], dropout=mcfg.get("dropout", 0.1))
    student = build_model(mcfg["student"], **scfg).to(device)

    dcfg = cfg["distill"]
    teacher, projector = None, None
    if dcfg.get("enabled", True):
        tpath = args.teacher or os.path.join(resolve(cfg["deploy"]["output_dir"]), "teacher.pt")
        ck = load_ckpt(resolve(tpath), map_location=device)
        teacher = build_teacher(ck["config"]).to(device)
        teacher.load_state_dict(ck["state_dict"])
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        if dcfg.get("hint_weight", 0.0) > 0:
            projector = HintProjector(student.out_channels, teacher.out_channels).to(device)
        print(f"[student] teacher loaded from {resolve(tpath)} "
              f"(best_acc={ck.get('best_acc')})")

    criterion = DistillLoss(temperature=dcfg.get("temperature", 4.0),
                            alpha=dcfg.get("alpha", 0.7),
                            hint_weight=dcfg.get("hint_weight", 0.0),
                            label_smoothing=cfg["train"].get("label_smoothing", 0.0))
    scfg_ssl = cfg["ssl"]
    fixmatch = FixMatchLoss(tau=scfg_ssl.get("tau", 0.95),
                            lambda_u=scfg_ssl.get("lambda_u", 1.0),
                            temperature=scfg_ssl.get("pseudo_temperature", 1.0))

    params = list(student.parameters()) + (list(projector.parameters()) if projector else [])
    t = cfg["train"]
    opt = torch.optim.SGD(params, lr=t["lr"], momentum=t["momentum"],
                          weight_decay=t["weight_decay"])
    epochs = int(t["epochs"])
    use_kd = dcfg.get("enabled", True)
    use_ssl = scfg_ssl.get("enabled", True)
    kd_unlab = dcfg.get("kd_on_unlabeled", True)
    warmup = max(int(scfg_ssl.get("unsup_warmup", 5)), 1)
    pseudo_teacher = scfg_ssl.get("pseudo_source", "teacher") == "teacher"
    use_hint = dcfg.get("hint_weight", 0.0) > 0 and projector is not None

    n_params = sum(p.numel() for p in student.parameters())
    print(f"[student] arch={mcfg['student']} params={n_params:,} "
          f"labeled={bundle.n_labeled} unlabeled={bundle.n_unlabeled} "
          f"kd={use_kd} ssl={use_ssl} hint={use_hint}")

    best, history = 0.0, []
    sampler = bundle.train_loader.batch_sampler
    for epoch in range(epochs):
        student.train()
        if projector is not None:
            projector.train()
        lr = cosine_lr(opt, t["lr"], epoch, epochs) if t.get("cosine", True) else t["lr"]
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        pbar = tqdm(bundle.train_loader, desc=f"student ep{epoch + 1}/{epochs}", leave=False)
        agg = dict(loss=0.0, ce=0.0, kd=0.0, unsup=0.0, keep=0.0)
        n = 0
        for xw, xs, y, flag in pbar:
            xw, xs, y, flag = xw.to(device), xs.to(device), y.to(device), flag.to(device)
            mask = flag.bool()
            unmask = ~mask

            with torch.no_grad():
                t_logits, t_feat = None, None
                if teacher is not None:
                    t_logits, t_feat = teacher(xw, return_feat=True)
            s_logits_w, s_feat_w = student(xw, return_feat=True)

            loss = s_logits_w.new_zeros(())
            ce_v = kd_v = un_v = keep_v = 0.0
            if mask.any():
                if use_kd:
                    l_sup, info = criterion(
                        s_logits_w[mask], t_logits[mask], y[mask],
                        s_feat_w[mask] if use_hint else None,
                        t_feat[mask] if use_hint else None, projector)
                    ce_v, kd_v = info["ce"], info["kd"]
                else:
                    l_sup = F.cross_entropy(s_logits_w[mask], y[mask],
                                            label_smoothing=t.get("label_smoothing", 0.0))
                    ce_v = l_sup.item()
                loss = loss + l_sup

            if use_kd and kd_unlab and unmask.any():
                l_kdu, _ = criterion(s_logits_w[unmask], t_logits[unmask], labels=None)
                loss = loss + 0.5 * l_kdu
                kd_v += 0.5 * l_kdu.item()

            if use_ssl and unmask.any():
                with torch.no_grad():
                    src = (t_logits[unmask] if (pseudo_teacher and teacher is not None)
                           else s_logits_w[unmask].detach())
                logits_s = student(xs[unmask])
                l_unsup, keep_v, _ = fixmatch(src, logits_s)
                ramp = min(1.0, (epoch + 1) / warmup)
                loss = loss + ramp * l_unsup
                un_v = float(l_unsup.item()) * ramp

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            agg["loss"] += loss.item(); agg["ce"] += ce_v; agg["kd"] += kd_v
            agg["unsup"] += un_v; agg["keep"] += keep_v
            n += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{lr:.4f}")

        acc = accuracy(student, bundle.test_loader, device)["top1"]
        best = max(best, acc)
        row = dict(epoch=epoch + 1, test_acc=acc,
                   **{k: round(v / max(n, 1), 5) for k, v in agg.items()})
        history.append(row)
        print(f"[student] epoch {epoch + 1}: test_acc={acc:.2f}% best={best:.2f}% "
              f"loss={row['loss']:.4f} ce={row['ce']:.4f} kd={row['kd']:.4f} "
              f"unsup={row['unsup']:.4f} pseudo_keep={row['keep']:.3f}")

    out_dir = args.output or os.path.join(ROOT, cfg["deploy"]["output_dir"])
    os.makedirs(out_dir, exist_ok=True)
    save_path = args.save or os.path.join(out_dir, "student_train.pt")
    save_cfg = dict(scfg, arch=mcfg["student"])
    save_ckpt(dict(state_dict=student.state_dict(), config=save_cfg,
                   best_acc=best, history=history), save_path)
    save_json(dict(best_acc=best, history=history, labeled=bundle.n_labeled,
                   unlabeled=bundle.n_unlabeled, params=n_params),
              os.path.join(out_dir, "student_metrics.json"))
    print(f"[student] saved -> {save_path}")
    return save_path


if __name__ == "__main__":
    main()
