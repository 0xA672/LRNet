#!/usr/bin/env python3
"""Stage 3: deployment chain -- re-param -> prune -> fine-tune -> INT8 -> export.

The order matters: only after folding into a purely serial 3x3 stack can
structured pruning skip shortcut channel alignment; QAT runs last so fake-quant
noise cannot disturb filter-importance ranking.

Usage: python scripts/export.py --ckpt runs/student_train.pt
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
from lrz.metrics import accuracy, resource_profile
from lrz.models import build_model
from lrz.prune import prune_deploy_model
from lrz.quant import apply_fake_quant, export_int8_package, ptq_int8
from lrz.reparam import verify_reparam_equivalence
from lrz.utils import (apply_overrides, build_arg_parser, load_ckpt,
                       load_config, save_json, set_seed)


def resolve(path: str) -> str:
    return path if os.path.exists(path) else os.path.join(ROOT, path)


@torch.enable_grad()
def finetune(model, loader, epochs: int, lr: float, device: str, tag: str = "finetune"):
    if epochs <= 0:
        return model
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    for e in range(epochs):
        model.train()
        pbar = tqdm(loader, desc=f"{tag} ep{e + 1}/{epochs}", leave=False)
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
    model.eval()
    return model


def main():
    ap = build_arg_parser("Re-parameterization / pruning / INT8 export")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--onnx", action="store_true", help="Also export ONNX (requires onnx)")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    apply_overrides(cfg, args.set)
    set_seed(cfg.get("seed", 42))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dcfg = cfg["deploy"]
    out_dir = args.output or os.path.join(ROOT, dcfg["output_dir"])
    os.makedirs(out_dir, exist_ok=True)

    bundle = get_loaders(cfg)
    sup_loader = get_supervised_loader(cfg, batch_size=64)
    ckpt_path = resolve(args.ckpt or os.path.join(out_dir, "student_train.pt"))
    ck = load_ckpt(ckpt_path, map_location=device)
    mcfg = dict(ck["config"])
    arch = mcfg.pop("arch", "repnet")
    model = build_model(arch, **mcfg).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()

    size = int(cfg["data"].get("image_size", 32))
    input_shape = (1, 3, size, size)
    stages = {}
    acc0 = accuracy(model, bundle.test_loader, device)["top1"]
    stages["train_state"] = dict(acc=acc0, **resource_profile(model, input_shape, runs=20))
    print(f"[export] train_state acc={acc0:.2f}% "
          f"params={stages['train_state']['params']:,} "
          f"MFLOPs={stages['train_state']['mflops']}")

    # 1) Structural re-parameterization + numerical equivalence check.
    diff, deploy = verify_reparam_equivalence(model, input_shape=(2, *input_shape[1:]))
    deploy = deploy.to(device).eval()
    acc1 = accuracy(deploy, bundle.test_loader, device)["top1"]
    stages["reparam_deploy"] = dict(acc=acc1, **resource_profile(deploy, input_shape, runs=20))
    print(f"[export] reparam max_diff={diff:.3e} acc={acc1:.2f}% "
          f"peak_act={stages['reparam_deploy']['peak_activation_kb']}KB "
          f"latency={stages['reparam_deploy']['cpu_latency_ms']}ms")
    torch.save(dict(model=deploy, state_dict=deploy.state_dict(), arch="deploy"),
               os.path.join(out_dir, "deploy_fp32.pt"))
    current = deploy

    # 2) L1 structured channel pruning + recovery fine-tuning.
    ratio = float(dcfg.get("prune_ratio", 0.0))
    prune_info = None
    if ratio > 0:
        pruned, prune_info = prune_deploy_model(
            deploy, ratio=ratio,
            layer_ratios=dcfg.get("prune_layer_ratios"),
            skip_first=int(dcfg.get("prune_skip_first", 1)),
            skip_last=int(dcfg.get("prune_skip_last", 1)),
            min_keep=int(dcfg.get("prune_min_keep", 8)),
            min_keep_ratio=float(dcfg.get("prune_min_keep_ratio", 0.25)),
        )
        pruned = pruned.to(device)
        acc_p0 = accuracy(pruned, bundle.test_loader, device)["top1"]
        pruned = finetune(pruned, sup_loader, int(dcfg.get("prune_finetune_epochs", 0)),
                          float(cfg["train"]["lr"]) * 0.2, device, "prune-ft")
        acc_p = accuracy(pruned, bundle.test_loader, device)["top1"]
        stages["pruned"] = dict(acc=acc_p, acc_before_finetune=acc_p0,
                                **resource_profile(pruned, input_shape, runs=20))
        print(f"[export] prune r={ratio}: acc {acc_p0:.2f}% -> {acc_p:.2f}% "
              f"params={stages['pruned']['params']:,} "
              f"MFLOPs={stages['pruned']['mflops']}")
        current = pruned

    # 3) INT8 quantization (QAT or PTQ).
    qmode = str(dcfg.get("quant", "qat")).lower()
    int8_pkg = None
    if qmode == "qat":
        apply_fake_quant(current, bits=int(dcfg.get("bits", 8)))
        current = finetune(current, sup_loader, int(dcfg.get("qat_epochs", 5)),
                           float(cfg["train"]["lr"]) * 0.05, device, "qat")
        current.eval()
        acc_q = accuracy(current, bundle.test_loader, device)["top1"]
        int8_pkg = export_int8_package(
            current, os.path.join(out_dir, "int8_weights.npz"),
            bits=int(dcfg.get("bits", 8)))
        stages["int8_qat"] = dict(acc=acc_q, **resource_profile(current, input_shape, runs=20))
        print(f"[export] QAT int8 acc={acc_q:.2f}% "
              f"int8_weight_bytes={int8_pkg['int8_weight_bytes']:,}")
    elif qmode == "ptq":
        int8_pkg, qmodel = ptq_int8(
            current, calib_loader=sup_loader, bits=int(dcfg.get("bits", 8)),
            out_path=os.path.join(out_dir, "int8_weights.npz"), return_model=True)
        qmodel = qmodel.to(device).eval()
        acc_q = accuracy(qmodel, bundle.test_loader, device)["top1"]
        stages["int8_ptq"] = dict(acc=acc_q, **resource_profile(qmodel, input_shape, runs=20))
        print(f"[export] PTQ int8 acc={acc_q:.2f}% "
              f"int8_weight_bytes={int8_pkg['int8_weight_bytes']:,}")
        current = qmodel
    else:
        print("[export] quant=none, skipping quantization")

    current.eval()
    torch.save(dict(model=current, state_dict=current.state_dict(),
                    arch="deploy", quant=qmode),
               os.path.join(out_dir, "deploy_final.pt"))

    # 4) Optional ONNX export.
    onnx_path = None
    if args.onnx:
        try:
            onnx_path = os.path.join(out_dir, "deploy.onnx")
            torch.onnx.export(current, torch.randn(*input_shape), onnx_path,
                              input_names=["input"], output_names=["logits"],
                              opset_version=13, do_constant_folding=True)
            print(f"[export] ONNX -> {onnx_path}")
        except Exception as e:
            print(f"[export] ONNX skipped ({type(e).__name__}: {e}); "
                  "install onnx to enable it")
            onnx_path = None

    final_stage = stages.get("int8_qat", stages.get("int8_ptq",
                             stages.get("pruned", stages["reparam_deploy"])))
    metrics = dict(reparam_max_abs_diff=diff, prune=prune_info,
                   int8_package=int8_pkg, onnx=onnx_path, stages=stages,
                   summary=dict(
                       acc_train=acc0, acc_deploy=acc1, acc_final=final_stage["acc"],
                       param_reduction=round(1 - final_stage["params"]
                                             / max(stages["train_state"]["params"], 1), 4),
                       flop_reduction=round(1 - final_stage["mflops"]
                                            / max(stages["train_state"]["mflops"], 1e-9), 4),
                   ))
    save_json(metrics, os.path.join(out_dir, "export_metrics.json"))
    print(f"[export] metrics -> {os.path.join(out_dir, 'export_metrics.json')}")
    return metrics


if __name__ == "__main__":
    main()
