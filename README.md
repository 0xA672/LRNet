# LRNet - Decoupled Lightweight Neural Networks for Low-Resource Settings

> **In one line:** be generous during training and frugal at deployment. Multi-branch blocks, a large teacher and unlabeled data buy accuracy at training time; all of it is then folded into a small integer-only serial `3x3 conv + ReLU` stack.

LRNet targets **two simultaneous low-resource constraints**:

| Constraint | Meaning | Mechanism |
|---|---|---|
| Compute / memory / energy | MCU, edge devices, mobile: small SRAM, no GPU, integer arithmetic preferred | Structural re-parameterization, structured channel pruning, INT8 QAT |
| Label scarcity | 4-25 labeled samples per class, everything else unlabeled | Knowledge distillation, teacher soft targets on unlabeled samples, FixMatch consistency |

The deliverable is a purely serial, residual-free, BN-free, integer-quantizable `nn.Sequential`, plus reproducible training / evaluation / ablation / export code.

---

## Design: three decouplings + two deployment compressions

```
Training time                                    Deployment time
--------------------------------------------------------------------------------
RepBlock 3 branches (3x3-BN / 1x1-BN / id-BN) --fold--> one 3x3 conv + bias + ReLU
Large teacher (training only)                  --distill-> 0 extra deployment cost
Few labels + many unlabeled (soft targets /     --SSL----> 0 extra labeling cost
pseudo-labels)                                                 |
                                                               +-- L1 structured channel pruning
                                                               +-- INT8 quantization / export
```

1. **Structure** (RepVGG-style): multi-branch training gives gradient diversity; inference folds into a single `3x3`. After folding, branches, BN and residual additions all disappear.
2. **Capacity** (Hinton KD + FitNets): a scaled-up, isomorphic teacher supplies softened logits and intermediate hints; it never ships.
3. **Supervision** (FixMatch): a weak view produces high-confidence pseudo-labels; a strong view must agree. Teacher soft targets additionally cover unlabeled samples, so semi-supervision also delivers dark knowledge.
4. **Deployment compression**: L1 filter pruning (real channel removal, not a sparse mask) plus symmetric INT8 affine quantization (per-channel weights / per-tensor activations, STE-trained).

> **Order matters:** re-parameterize first (pure serial stack) -> prune (no shortcut channel alignment) -> QAT last (fake-quant noise cannot disturb filter-importance ranking).

---

## Layout

```
lowresource-net/
├── README.md                  This file
├── REPORT.md                  Technical report: formulation, derivations, experiments, references
├── requirements.txt
├── configs/
│   ├── default.yaml           Full protocol: CIFAR-10 / 25 labels per class / 60 epochs
│   └── selftest.yaml           Offline check: synthetic data / tiny net / seconds to run
├── lrz/                       Core library
│   ├── blocks.py              RepBlock / InvertedResidual / ConvReLU
│   ├── models.py              RepNet (student + teacher) / MobileNetV2Lite baseline
│   ├── reparam.py             Structural re-parameterization + equivalence check + flattening
│   ├── distill.py             KD loss + FitNets hint projection
│   ├── ssl.py                 FixMatch pseudo-label consistency (with temperature calibration)
│   ├── prune.py               L1 structured pruning with per-layer ratios and protected layers
│   ├── quant.py               Fake-quant operator / QAT / PTQ calibration / int8 export
│   ├── data.py                Few-label splits, dual-view augmentation, sampler, synthetic set
│   ├── metrics.py             Params / FLOPs / peak activation / CPU latency / accuracy
│   └── utils.py               Config, seeding, checkpoints, CLI overrides
├── scripts/
│   ├── train_teacher.py       Stage 1: teacher on the few-label subset
│   ├── train_student.py       Stage 2: CE + KD + hint + FixMatch
│   ├── export.py              Stage 3: fold -> prune -> fine-tune -> QAT/PTQ -> export
│   ├── evaluate.py            Accuracy + resource profile of any checkpoint
│   ├── ablate.py              One-command ablation matrix (CSV + Markdown)
│   └── selftest.py            Offline end-to-end check, no download required
├── tests/test_reparam.py      23 numerical and behavioral regression tests
└── runs/                      Example artifacts (self-check + quick ablation)
```

---

## Quick start

### 0. Install

```bash
pip install -r requirements.txt
```

### 1. Offline self-check (start here, ~20 s, no network)

```bash
python scripts/selftest.py
python -m unittest discover -s tests -v
```

The self-check verifies re-parameterization equivalence, identity zero-ratio pruning, STE gradients, FixMatch masking, FLOP-hook deduplication, pure-supervised sampling, and runs the full chain `teacher -> student -> reparam -> prune -> QAT -> int8 export`. Artifacts land in `runs/selftest/`.

### 2. Full protocol (CIFAR-10, 25 labels per class)

```bash
python scripts/train_teacher.py --config configs/default.yaml
python scripts/train_student.py --config configs/default.yaml --teacher runs/teacher.pt
python scripts/export.py        --config configs/default.yaml --ckpt runs/student_train.pt
python scripts/evaluate.py      --ckpt runs/deploy_final.pt --report runs/final_report.json
```

### 3. Ablation

```bash
python scripts/ablate.py --config configs/default.yaml       # full
python scripts/ablate.py --config configs/selftest.yaml      # fast (synthetic)
```

Results: `runs/ablation/ablation.csv` and `ablation.md`.

---

## Data

`data.dataset=cifar10|cifar100` downloads through torchvision into `data.root`. If a host cannot reach the upstream mirror, place `cifar-10-batches-py/` under `data.root` manually, or set `data.dataset=synthetic` to exercise the entire pipeline offline. CIFAR-100 needs only `--set data.dataset=cifar100 data.labels_per_class=25`.

The CIFAR protocol is provided for reproduction and is expected to be run in the target environment. All measurements quoted in `REPORT.md` come from the offline synthetic functional check and are labeled as such.

---

## Command reference

| Goal | Command |
|---|---|
| Change labels per class | `--set data.labels_per_class=4` |
| Disable KD / semi-supervision | `--set distill.enabled=false` / `--set ssl.enabled=false` |
| Resize student | `--set model.width=16 model.num_blocks=[1,2,2]` |
| Fold only (no prune, no quant) | `--set deploy.prune_ratio=0 deploy.quant=none` |
| Change pruning strength | `--set deploy.prune_ratio=0.4 deploy.prune_finetune_epochs=10` |
| Per-layer pruning ratios | `--set deploy.prune_layer_ratios=[0,0.4,0.4,0]` |
| Prune the stem / head layer too | `--set deploy.prune_skip_first=0 deploy.prune_skip_last=0` |
| Raise the channel floor | `--set deploy.prune_min_keep=16 deploy.prune_min_keep_ratio=0.5` |
| Post-training quantization | `--set deploy.quant=ptq` |
| Export ONNX | `python scripts/export.py --onnx` (needs `pip install onnx`) |
| Inspect resource profile | `python scripts/evaluate.py --ckpt runs/deploy_final.pt` |

---

## Artifacts

| File | Meaning |
|---|---|
| `teacher.pt` / `student_train.pt` | Training-time checkpoints with build config and history |
| `deploy_fp32.pt` | Folded, purely serial fp32 model |
| `deploy_final.pt` | Final deployment model after pruning + quantization |
| `int8_weights.npz` + `.json` | Backend-agnostic int8 weights / per-channel scales / fp32 biases / layer metadata |
| `export_metrics.json` | Per-stage accuracy, params, MFLOPs, peak activation, latency, folding error |
| `teacher_metrics.json` / `student_metrics.json` | Training curves |
| `ablation.csv` / `ablation.md` | Ablation table |

---

## Notes for reproduction

1. **Folding must use BN `running_mean/running_var` with the model in `eval()`.** `verify_reparam_equivalence()` compares train-time, folded and flattened outputs on random input and raises if the max absolute difference exceeds `1e-4`. It infers dtype/device from model parameters, so double-precision and GPU models are covered too.
2. **The teacher never sees ground-truth labels of unlabeled samples.** `get_supervised_loader()` exposes only the stratified labeled subset.
3. **FLOP convention:** 1 MAC = 2 FLOPs. `peak_activation_kb` is the largest single output tensor of the forward pass, a proxy for MCU SRAM pressure. CPU latency is a same-machine bs=1 median; sub-millisecond values fluctuate with scheduling and caching and should be read as an order of magnitude only.
4. **Fake-quant layers are simulated, not fused integer kernels.** QAT latency can therefore exceed fp32 latency in PyTorch. The exported `int8_weights.npz` is what a real integer kernel consumes.
5. **Pruning protects the stem and the convolution feeding the head by default**, because those two layers are the most sensitivity-critical. Peak activation is dominated by the stem output, so protecting it keeps `peak_activation_kb` unchanged; set `deploy.prune_skip_first=0` or supply a small per-layer ratio if SRAM is the binding constraint.
6. **Sparse pseudo-labels early in training are normal FixMatch behavior.** If teacher logits stay too flat for `pseudo_keep` to become non-zero, lower `ssl.pseudo_temperature` (0.25-0.5 sharpens) or relax `ssl.tau`.

---

## References

| Component | Paper |
|---|---|
| Lightweight convolutions | Sandler et al., *MobileNetV2*, CVPR 2018, arXiv:1801.04381 |
| Structural re-parameterization | Ding et al., *RepVGG*, CVPR 2021, arXiv:2101.03697 |
| Knowledge distillation | Hinton, Vinyals, Dean, 2015, arXiv:1503.02531 |
| Feature hints | Romero et al., *FitNets*, ICLR 2015, arXiv:1412.6550 |
| Semi-supervised consistency | Sohn et al., *FixMatch*, NeurIPS 2020, arXiv:2001.07685 |
| Structured pruning | Li et al., *Pruning Filters for Efficient ConvNets*, ICLR 2017, arXiv:1608.08710 |
| INT8 quantization | Jacob et al., CVPR 2018, pp.2704-2713 |
| Quantization whitepaper | Krishnamoorthi, 2018, arXiv:1806.08342 |

Full derivations, complexity analysis and measured data are in [`REPORT.md`](REPORT.md).
