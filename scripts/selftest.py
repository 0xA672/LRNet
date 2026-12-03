#!/usr/bin/env python3
"""Offline end-to-end self-check: no dataset download required.

    python scripts/selftest.py

Checks:
  1. Re-parameterization is numerically equivalent (also after BN updates)
  2. Zero-ratio structured pruning is an identity transform
  3. Fake-quant STE gradients flow
  4. FixMatch confidence masking works
  5. FLOP hooks do not double-count FakeQuantConv2d's inner conv
  6. SemiSampler handles purely supervised batches without out-of-range indices
  7. Full chain teacher -> student(KD+SSL) -> reparam/prune/QAT/int8 produces artifacts
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch.nn as nn

from lrz.data import SemiSampler
from lrz.metrics import count_flops
from lrz.models import RepNet
from lrz.prune import prune_deploy_model
from lrz.quant import FakeQuantConv2d, apply_fake_quant
from lrz.reparam import verify_reparam_equivalence
from lrz.ssl import FixMatchLoss
from lrz.utils import set_seed


def unit_checks():
    set_seed(0)
    print("[1/6] Re-parameterization equivalence ...")
    m = RepNet(num_classes=10, width=8, num_blocks=[1, 1, 1], dropout=0.0)
    m.train()
    for _ in range(4):
        m(torch.randn(4, 3, 32, 32))  # move BN running stats away from init
    diff, deploy = verify_reparam_equivalence(m, input_shape=(2, 3, 32, 32), tol=1e-4)
    assert diff < 1e-4, diff
    print(f"      max_abs_diff = {diff:.3e}")

    print("[2/6] Zero-ratio pruning is identity ...")
    deploy.eval()
    x = torch.randn(2, 3, 32, 32)
    y0 = deploy(x)
    p0, _ = prune_deploy_model(deploy, ratio=0.0, skip_first=0, skip_last=0,
                               min_keep=10 ** 6, min_keep_ratio=1.0)
    p0.eval()
    assert (y0 - p0(x)).abs().max().item() < 1e-5
    print("      OK")

    print("[3/6] Fake-quant STE gradients ...")
    conv = nn.Conv2d(4, 4, 3, padding=1)
    fq = FakeQuantConv2d(conv)
    inp = torch.randn(2, 4, 8, 8, requires_grad=True)
    fq(inp).sum().backward()
    assert conv.weight.grad is not None and torch.isfinite(conv.weight.grad).all()
    assert inp.grad is not None and torch.isfinite(inp.grad).all()
    print("      OK")

    print("[4/6] FixMatch confidence mask ...")
    fm = FixMatchLoss(tau=0.95)
    logits_w = torch.tensor([[10.0, 0.0, 0.0], [0.1, 0.1, 0.1]])
    logits_s = torch.randn(2, 3, requires_grad=True)
    loss, keep, conf = fm(logits_w, logits_s)
    assert 0.0 <= keep <= 1.0 and torch.isfinite(loss) and loss.requires_grad
    loss.backward()
    print(f"      pseudo_keep_ratio = {keep:.2f}, loss = {loss.item():.4f}")

    print("[5/6] FLOP hook deduplication ...")
    net = RepNet(num_classes=10, width=8, num_blocks=[1, 1, 1], dropout=0.0)
    _, flat = verify_reparam_equivalence(net)
    fp32 = count_flops(flat, (1, 3, 32, 32))
    apply_fake_quant(flat)
    int8 = count_flops(flat, (1, 3, 32, 32))
    assert fp32["macs"] == int8["macs"], (fp32["macs"], int8["macs"])
    assert fp32["counted_layers"] == int8["counted_layers"]
    print(f"      MACs fp32={fp32['macs']:,} / fake-quant={int8['macs']:,} "
          f"(layers={int8['counted_layers']})")

    print("[6/6] SemiSampler pure-supervised branch ...")
    for n_lab, bs in [(5, 16), (100, 16)]:
        s = SemiSampler(n_lab, n_lab, bs, 8, seed=0)
        for batch in s:
            assert len(batch) == bs
            assert all(0 <= i < n_lab for i in batch), (n_lab, bs, batch)
    print("      OK (n_labeled < batch_size and n_labeled > batch_size)")


def e2e():
    print("[E2E] Full pipeline (synthetic data / tiny network) ...")
    out = os.path.join(ROOT, "runs", "selftest")
    os.makedirs(out, exist_ok=True)
    cfg = "configs/selftest.yaml"
    teacher = os.path.join(out, "teacher.pt")
    student = os.path.join(out, "student_train.pt")
    cmds = [
        [sys.executable, "scripts/train_teacher.py", "--config", cfg,
         "--save", teacher, "--output", out, "--set", "train.epochs=8"],
        [sys.executable, "scripts/train_student.py", "--config", cfg,
         "--teacher", teacher, "--save", student, "--output", out,
         "--set", "train.epochs=6"],
        [sys.executable, "scripts/export.py", "--config", cfg,
         "--ckpt", student, "--output", out],
    ]
    for c in cmds:
        print(">>", " ".join(c[1:]), flush=True)
        subprocess.run(c, cwd=ROOT, check=True)

    required = ["teacher.pt", "student_train.pt", "deploy_fp32.pt",
                "deploy_final.pt", "int8_weights.npz", "int8_weights.json",
                "export_metrics.json"]
    for f in required:
        assert os.path.isfile(os.path.join(out, f)), f"Missing artifact: {f}"
    with open(os.path.join(out, "export_metrics.json"), "r", encoding="utf-8") as f:
        m = json.load(f)
    assert m["reparam_max_abs_diff"] < 1e-4
    for k in ("train_state", "reparam_deploy", "pruned", "int8_qat"):
        assert k in m["stages"], k
        assert 0.0 <= m["stages"][k]["acc"] <= 100.0
    assert m["int8_package"]["layers"] >= 1
    assert m["prune"]["skip_first"] == 1 and m["prune"]["skip_last"] == 1
    print(f"      stages = {list(m['stages'].keys())}")
    print(f"      reparam_diff = {m['reparam_max_abs_diff']:.3e}, "
          f"param_reduction = {m['summary']['param_reduction']:.2%}, "
          f"flop_reduction = {m['summary']['flop_reduction']:.2%}")


if __name__ == "__main__":
    unit_checks()
    e2e()
    print("\nSELFTEST PASSED - full chain runs, artifacts in runs/selftest/")
