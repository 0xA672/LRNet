#!/usr/bin/env python3
"""Ablation matrix: strip components one at a time, emit CSV + Markdown tables.

Usage:
  python scripts/ablate.py --config configs/selftest.yaml       # fast (synthetic)
  python scripts/ablate.py --config configs/default.yaml       # CIFAR-10
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from lrz.utils import apply_overrides, build_arg_parser, load_config


def resolve(path: str) -> str:
    return path if os.path.exists(path) else os.path.join(ROOT, path)


# Each override list is passed to both train_student.py and export.py.
VARIANTS = [
    ("A_ce_only", ["distill.enabled=false", "ssl.enabled=false",
                   "deploy.reparam=true", "deploy.prune_ratio=0", "deploy.quant=none"]),
    ("B_plus_kd", ["distill.enabled=true", "ssl.enabled=false",
                   "deploy.reparam=true", "deploy.prune_ratio=0", "deploy.quant=none"]),
    ("C_plus_ssl", ["distill.enabled=true", "ssl.enabled=true",
                    "deploy.reparam=true", "deploy.prune_ratio=0", "deploy.quant=none"]),
    ("D_plus_prune", ["distill.enabled=true", "ssl.enabled=true",
                      "deploy.reparam=true", "deploy.prune_ratio=0.25",
                      "deploy.prune_finetune_epochs=2", "deploy.quant=none"]),
    ("E_plus_qat", ["distill.enabled=true", "ssl.enabled=true",
                    "deploy.reparam=true", "deploy.prune_ratio=0.25",
                    "deploy.prune_finetune_epochs=2", "deploy.quant=qat",
                    "deploy.qat_epochs=2"]),
    ("F_plus_ptq", ["distill.enabled=true", "ssl.enabled=true",
                    "deploy.reparam=true", "deploy.prune_ratio=0",
                    "deploy.quant=ptq"]),
]


def run(cmd):
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main():
    ap = build_arg_parser("LRNet ablation study")
    ap.add_argument("--skip-teacher", action="store_true")
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))
    apply_overrides(cfg, args.set)
    base = args.output or os.path.join(ROOT, "runs", "ablation")
    os.makedirs(base, exist_ok=True)
    teacher = os.path.join(base, "teacher.pt")

    if not args.skip_teacher:
        run([sys.executable, "scripts/train_teacher.py", "--config", args.config,
             "--save", teacher, "--output", base, "--set", *args.set])

    rows = []
    for name, overrides in VARIANTS:
        out = os.path.join(base, name)
        os.makedirs(out, exist_ok=True)
        student_ckpt = os.path.join(out, "student_train.pt")
        run([sys.executable, "scripts/train_student.py", "--config", args.config,
             "--teacher", teacher, "--save", student_ckpt, "--output", out,
             "--set", *args.set, *overrides])
        run([sys.executable, "scripts/export.py", "--config", args.config,
             "--ckpt", student_ckpt, "--output", out,
             "--set", *args.set, *overrides])

        with open(os.path.join(out, "export_metrics.json"), "r", encoding="utf-8") as f:
            m = json.load(f)
        st = m["stages"]
        final_key = next((k for k in ("int8_qat", "int8_ptq", "pruned", "reparam_deploy")
                          if k in st), "reparam_deploy")
        s = st[final_key]
        rows.append(dict(
            variant=name, stage=final_key, top1=s["acc"], params=s["params"],
            mflops=s["mflops"], peak_activation_kb=s["peak_activation_kb"],
            cpu_latency_ms=s["cpu_latency_ms"], int8_mb=s["int8_mb"],
            reparam_diff=m["reparam_max_abs_diff"],
            param_reduction=m["summary"]["param_reduction"],
            flop_reduction=m["summary"]["flop_reduction"],
        ))
        print(f"[ablate] {name}: top1={s['acc']:.2f}% params={s['params']:,} "
              f"MFLOPs={s['mflops']} latency={s['cpu_latency_ms']}ms", flush=True)

    columns = list(rows[0].keys())
    with open(os.path.join(base, "ablation.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)

    lines = ["| variant | stage | top1(%) | params | MFLOPs | peak act (KB) | CPU ms | int8 MB |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['variant']} | {r['stage']} | {r['top1']:.2f} | "
                     f"{r['params']:,} | {r['mflops']} | {r['peak_activation_kb']} | "
                     f"{r['cpu_latency_ms']} | {r['int8_mb']} |")
    with open(os.path.join(base, "ablation.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n[ablate] table -> {os.path.join(base, 'ablation.md')}")
    print("\n".join(lines))
    return rows


if __name__ == "__main__":
    main()
