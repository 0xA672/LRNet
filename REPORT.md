# LRNet: Algorithm Design and Implementation for Low-Resource Neural Networks

> Technical report, v1.1. Companion code and quick-start instructions: `README.md`.

---

## Abstract

We address the joint low-resource regime where **compute/memory/energy** and **labeled data** are both scarce. LRNet decouples structure, capacity and supervision between training and deployment: at training time the network uses multi-branch RepBlocks, receives soft targets and hints from a large teacher, and exploits abundant unlabeled samples through weak-view pseudo-labels and strong-view consistency. Before deployment, structural re-parameterization folds the branches into a purely serial stack of `3x3 conv + bias + ReLU`, followed by L1 structured channel pruning and INT8 quantization-aware training. Folding is a numerically equivalent transform; pruning and quantization reduce channels and bitwidth for real. The implementation ships with equivalence assertions, 23 regression tests, an offline end-to-end self-check, resource profiling and an ablation harness.

On the offline synthetic functional check, train-time and folded models agree to `4.77e-07` max absolute output difference with identical accuracy (100.00%). With a 0.25 pruning ratio and the two boundary convolutions protected, parameters fall `29,834 -> 19,342` (-35.17%) and FLOPs `11.470 -> 7.522` MFLOPs (-34.42%); accuracy remains 100.00% after fine-tuning and QAT. The exported int8 convolution weights occupy 18,576 bytes across 4 layers.

**Keywords:** low-resource learning, structural re-parameterization, knowledge distillation, semi-supervised learning, structured pruning, quantization-aware training.

---

## 1 Problem Formulation

Let $\mathcal D = \{(x_i,y_i)\}_{i=1}^N$ contain a labeled subset $\mathcal D_l$ with $k$ samples per class ($k \ll N/C$) and an unlabeled subset $\mathcal D_u = \mathcal D \setminus \mathcal D_l$. The deployment target imposes

$$
\mathrm{Params}(g) \le P_{\max},\quad \mathrm{FLOPs}(g)\le F_{\max},\quad
\mathrm{PeakAct}(g)\le M_{\max},\quad \mathrm{bitwidth}(g)\le 8 ,
$$

where $\mathrm{PeakAct}$ is the largest single output tensor of the forward pass. On MCUs and edge accelerators this quantity tracks peak SRAM more closely than parameter count does.

The objective is constrained empirical risk minimization:

$$
\min_{g\in\mathcal G_{\text{deploy}}}\ \mathcal L_{\text{sup}}(g;\mathcal D_l)
\quad \text{subject to the four constraints above.}
$$

**The central tension:** the constraints bind only the deployed model $g$, while gradient signal may come from arbitrarily rich auxiliary structures at training time. LRNet borrows that freedom during training and returns it before deployment, with as little accuracy loss as possible.

---

## 2 Related Work

| Direction | Representative work | Problem solved | Role in LRNet |
|---|---|---|---|
| Lightweight convolution | MobileNetV1/V2 [1] | Depthwise separable / inverted residuals cut FLOPs | `MobileNetV2Lite` baseline; its residuals and concat are unfriendly to pruning |
| Structural re-parameterization | RepVGG [2] | Multi-branch training, single-path inference, better memory locality | **Structure decoupling**; the residual-free folded form also simplifies pruning |
| Knowledge distillation | Hinton et al. [3] | Compress dark knowledge into a small model | **Capacity decoupling** |
| Feature hints | FitNets [4] | Guide a thin student with intermediate representations | Complementary hint loss |
| Semi-supervision | FixMatch [5] | Confidence-thresholded pseudo-labels + strong/weak consistency | **Supervision decoupling** |
| Structured pruning | Li et al. [6] | Remove low-L1 filters, reduce FLOPs for real | Deployment compression I |
| Integer quantization | Jacob et al. [7], Krishnamoorthi [8] | 8-bit weights/activations, integer-only inference | Deployment compression II |

The contribution is not a new individual component but the **order dependency** between them: folding produces a residual-free serial stack, which makes structured pruning a simple adjacent-layer index cascade; QAT then runs on the already compact structure so fake-quant noise cannot perturb filter-importance ranking.

---

## 3 Method

### 3.1 Structure Decoupling: RepBlock and Its Equivalent Fold

A training-time RepBlock with $C_{\rm in}$, $C_{\rm out}$ and stride $s$ computes

$$
h(x) = \mathrm{ReLU}\Big(\underbrace{\mathrm{BN}_3(W_3 * x)}_{\text{3x3 branch}}
+ \underbrace{\mathrm{BN}_1(W_1 * x)}_{\text{1x1 branch}}
+ \underbrace{\mathrm{BN}_{\rm id}(x)}_{\text{identity, only if } C_{\rm in}=C_{\rm out},\, s=1}\Big).
$$

For a `conv + BN` branch with BN parameters $(\mu,\sigma^2,\gamma,\beta,\epsilon)$, folding with inference statistics gives

$$
\hat W_b=\frac{\gamma_b}{\sqrt{\sigma_b^2+\epsilon}}\,W_b,\qquad
\hat b_b=\beta_b-\frac{\gamma_b\mu_b}{\sqrt{\sigma_b^2+\epsilon}}
+\frac{\gamma_b}{\sqrt{\sigma_b^2+\epsilon}}\,b_{\rm conv}.
$$

The 1x1 kernel is zero-padded into the 3x3 centre; the identity branch is a 3x3 identity kernel scaled per channel, $\hat W_{\rm id}[c,c,1,1]=\gamma_c/\sqrt{\sigma_c^2+\epsilon}$. Hence

$$
W=\hat W_{3\times3}+\mathrm{pad}_1(\hat W_{1\times1})+\hat W_{\rm id},\qquad b=\sum_b \hat b_b .
$$

The network becomes `ConvReLU -> ConvReLU -> ... -> GAP -> Linear`: no BN, no residual addition, no branch concatenation.

**Correctness guarantee.** `verify_reparam_equivalence()` compares train-time, folded and flattened outputs on random input drawn with the model's own dtype/device, and raises if the max absolute difference exceeds `1e-4`. Folding must use `running_mean/running_var` with the model in `eval()`; otherwise the result does not match inference semantics.

**Why this matters for low-resource deployment.** The cost of multi-branch designs is often not MACs but simultaneously resident intermediate activations and operator scheduling. Folding also removes the shortcut channel-alignment problem that complicates ResNet pruning in [6].

### 3.2 Capacity Decoupling: Soft Targets + Feature Hints

Teacher $g_t$ and student $g_s$ are isomorphic (only width and block count differ), which makes intermediate feature alignment easier. For labeled samples:

$$
\mathcal L_{\rm sup}=(1-\alpha)\,\mathrm{CE}(y,\sigma(z_s))
+\alpha\,T^2\,\mathrm{KL}\big(\sigma(z_t/T)\,\|\,\sigma(z_s/T)\big)
+\lambda_h\|P(f_s)-f_t\|_2^2 ,
$$

where $T$ is the distillation temperature, $T^2$ compensates the soft-target gradient scale [3], and $P(\cdot)$ is a 1x1 projection with adaptive pooling (FitNets [4]).

For **unlabeled** samples the teacher supplies soft targets without ground truth:

$$
\mathcal L_{\rm kd}^{u}=T^2\,\mathrm{KL}\big(\sigma(z_t/T)\,\|\,\sigma(z_s/T)\big),\qquad x\in\mathcal D_u .
$$

This connects semi-supervision with distillation: unlabeled samples provide both a consistency constraint and dark knowledge, at zero labeling cost.

### 3.3 Supervision Decoupling: FixMatch Consistency

A weak view $\mathcal A_w$ yields a pseudo-label, and a strong view $\mathcal A_s$ must agree:

$$
\hat y_i=\arg\max \sigma\big(g_{\rm src}(\mathcal A_w(x_i))/T_p\big),\qquad
\mathcal M=\{i:\max \sigma(g_{\rm src}(\mathcal A_w(x_i))/T_p)\ge\tau\},
$$

$$
\mathcal L_u=\frac{1}{|\mathcal M|}\sum_{i\in\mathcal M}
\mathrm{CE}\big(\hat y_i,\ g_s(\mathcal A_s(x_i))\big).
$$

Two adjustments relative to [5]:

1. **Selectable pseudo-label source**: `pseudo_source=teacher|student`. A teacher-generated label is more stable when the student is very small.
2. **Pseudo-label temperature** $T_p$: with few labels and short training, teacher logits can be nearly flat and $\mathcal M$ stays empty (a common early-FixMatch failure). $T_p<1$ sharpens the distribution; $T_p=1$ is standard FixMatch.

The unsupervised term is linearly warmed up by $r(e)=\min(1,(e+1)/E_{\rm warm})$. Total objective:

$$
\boxed{\ \mathcal L=\mathcal L_{\rm sup}+\tfrac12\mathcal L_{\rm kd}^{u}+\lambda_u\,r(e)\,\mathcal L_u\ } .
$$

### 3.4 Deployment Compression I: Boundary-Aware L1 Pruning

For convolution $l$, rank filters by $s_j^{(l)}=\|W^{(l)}_{j,:,:,:}\|_1$ and keep

$$
\mathcal K_l=\mathrm{TopK}\big(s^{(l)},\ k_l\big),\qquad
k_l=\min\Big(C_l,\ \max\big(\lceil C_l(1-r_l)\rceil,\ m_{\rm abs},\ \lceil m_{\rm rel}C_l\rceil\big)\Big).
$$

$r_l$ is a **per-layer ratio** (scalar default, list or `{index: ratio}` override), $m_{\rm abs}$ an absolute channel floor (default 8) and $m_{\rm rel}$ a relative floor (default 0.25). $\mathcal K_l$ is kept as output channels of layer $l$, applied as input-channel indices of layer $l+1$, and finally used to slice the classifier head after GAP.

Sensitivity is not uniform: the stem sees raw pixels and the last convolution feeds the classifier directly. `skip_first=1` and `skip_last=1` protect both by default; setting them to 0 restores uniform pruning. Because the folded network has no shortcuts, no residual channel alignment is needed - the main complication for ResNet pruning in [6].

### 3.5 Deployment Compression II: INT8 Quantization-Aware Training

Symmetric affine quantization, per-output-channel for weights and per-tensor for activations:

$$
s_w^{(c)}=\frac{\max|W_c|}{2^{b-1}-1},\qquad
Q(x;s)=\mathrm{clip}\big(\mathrm{round}(x/s),-q_{\max},q_{\max}\big)\cdot s,\quad q_{\max}=2^{b-1}-1 .
$$

A straight-through estimator passes gradients through rounding:

$$
\tilde x = x + \big(Q(x;s)-x\big).\mathrm{detach}().
$$

Activation ranges are tracked by an explicit, testable API rather than by overloading `module.training`:

* **QAT** (`training=True`): `update_act_scale()` runs online during fine-tuning. The first observation initializes the scale directly instead of decaying from a sentinel value of 1.0.
* **PTQ** (`calibrate_mode=True`): `calibrate_activations()` collects ranges on a calibration set with the model left in eval mode, then clears the flag in a `finally` block.

Export produces a backend-agnostic `int8_weights.npz + .json`: int8 weights, per-channel scales, fp32 biases, convolution metadata, activation scales and the fp32 head. A target-side integer kernel (CMSIS-NN, TFLM or custom) consumes it.

### 3.6 Full Algorithm

```
Algorithm 1  LRNet
----------------------------------------------------------------------
Input: D_l (k labels per class), D_u (unlabeled), teacher/student configs,
       per-layer ratios r_l, tau, T, T_p
 1  Train teacher g_t on D_l only                 # never sees D_u labels
 2  for e = 1..E:
 3      sample a batch with k_b labeled + remaining unlabeled examples
 4      z_t, f_t <- g_t(A_w(x))                   # no_grad
 5      z_s, f_s <- g_s(A_w(x))
 6      L <- L_sup(D_l) + 1/2 L_kd^u(D_u) + lambda_u r(e) L_u(A_w, A_s)
 7      update g_s and hint projector P
 8  g_d <- reparam(g_s)                          # equivalent fold
 9  assert max|g_s(x) - g_d(x)| < 1e-4
10  g_p <- prune(g_d, r_l); fine-tune on D_l
11  g_q <- QAT(g_p) or PTQ(g_p); export int8 package
12  return g_q
----------------------------------------------------------------------
```

---

## 4 Complexity Analysis

For a layer with $C_{\rm in}, C_{\rm out}$ channels and spatial size $H\times W$, using only 3x3 convolutions:

| Stage | MACs per block | Parameters per block | Note |
|---|---|---|---|
| RepBlock, training | $HW C_{\rm in}C_{\rm out}(9+1)$ | $10\,C_{\rm in}C_{\rm out}+O(C_{\rm out})$ | 3x3 + 1x1 + three BN branches |
| Folded | $9\,HW C_{\rm in}C_{\rm out}$ | $9\,C_{\rm in}C_{\rm out}+C_{\rm out}$ | about 10% fewer MACs, 1x1 weights and BN parameters gone |
| Pruned ratio $r$ | approx. $\times(1-r)^2$ for interior layers, $\times(1-r)$ at boundaries | same order | boundary layers are protected by default |
| INT8 deployment | unchanged | weight bytes $\times 1/4$ | integer arithmetic, weights can stay resident in SRAM |

**Peak activation**: after folding only one output tensor and one input tensor need to be live at a time, versus three branch outputs during training. Pruning scales channel counts further. Note that when the stem is protected, the peak is still dominated by the stem output, so `PeakAct` does not drop; see Section 6.3.

Measured values match the derivation: folding reduces MFLOPs `11.470 -> 10.323` (-10.0%, exactly the removed 1x1 branch) and parameters `29,834 -> 26,554` (-11.0%); pruning to `7.522` MFLOPs is a further 27.1% reduction.

---

## 5 Implementation and Numerical Safeguards

Five invariants are enforced by dedicated regression tests in `tests/test_reparam.py`.

**5.1 Hook deduplication in resource profiling.** `FakeQuantConv2d` owns an inner `nn.Conv2d`, so `model.modules()` yields both. Blindly registering hooks on every `(Conv2d, Linear, FakeQuantConv2d)` is a latent double-counting bug: it is harmless today only because `FakeQuantConv2d.forward` calls `F.conv2d` rather than the inner module. `_iter_stat_modules()` collects the ids of inner convolutions and excludes them structurally, so MACs stay correct even if that implementation changes. Tests assert that MACs, FLOPs and the counted-layer number are identical before and after `apply_fake_quant()`.

**5.2 Device- and dtype-safe folding.** The replacement convolution is constructed on `kernel.device` with `kernel.dtype` *before* `copy_`, and assigned once. Constructing on CPU, copying and moving afterwards is fragile: any refactor can silently leave CPU parameters behind. `verify_reparam_equivalence()` now infers input dtype/device from model parameters, and a double-precision regression test checks the folded kernel's dtype and device.

**5.3 Boundary-aware pruning.** See 3.4. Tests cover per-layer lists, dict overrides, protected stem/head layers, absolute and relative channel floors, and invalid ratios. Zero-ratio pruning is asserted to be an exact identity transform.

**5.4 Explicit calibration path.** `calibrate_activations()` toggles a plain `calibrate_mode` flag and never mutates `module.training`; `ptq_int8()` calls it instead of manually flipping training state. Tests assert that eval mode is preserved, scales are initialized from the first observation, the flag is always cleared, and PTQ leaves every fake-quant module in eval mode.

**5.5 Pure-supervised sampler.** `SemiSampler` has two explicit modes. With `n_unlabeled <= 0`, every batch is drawn from the labeled pool only, cycling with repetition when `n_labeled < batch_size`. The previous fallback could construct an out-of-range index in that case. Tests cover small pools, large pools, mixed batches and invalid inputs.

---

## 6 Experiments

### 6.1 Setup and Data Provenance

All measurements below were produced by the offline functional check `configs/selftest.yaml`: a synthetic 10-class colored-stripe dataset (256 train / 128 test), 8 labels per class (80 labeled + 176 unlabeled), student `width=16, num_blocks=[1,1,1]`, teacher `width=32, num_blocks=[1,1,1]`, teacher 8 epochs / student 6 epochs / prune fine-tuning 1 epoch / QAT 1 epoch. Its purpose is to verify that the chain is correct, numerically equivalent and artifact-complete.

The CIFAR-10 protocol in `configs/default.yaml` (25 labels per class, 60 epochs) is the reproducible benchmark and is expected to be run in the target environment. No CIFAR results are reported here.

The quick ablation in 6.4 reads `selftest.yaml` directly (2 epochs for both teacher and student), whereas 6.3 overrides these to 8 and 6 epochs. Absolute values across the two are not directly comparable.

### 6.2 Correctness Checks

| Check | Result |
|---|---|
| Regression suite (`python -m unittest discover -s tests -v`) | 23/23 passed |
| Fold equivalence, train-time vs folded vs flattened | max abs diff `4.77e-07` (< `1e-4`) |
| Accuracy across the fold | 100.00% -> 100.00% (unchanged) |
| Zero-ratio pruning | max abs diff `< 1e-5` |
| FLOPs with fake-quant layers | identical MACs / FLOPs / counted layers to fp32 |
| Fake-quant STE gradients | finite gradients on weights and inputs |
| PTQ calibration | eval mode preserved, all scales initialized |
| `SemiSampler` pure-supervised branch | no out-of-range indices for `n_labeled < bs` and `n_labeled > bs` |

Teacher: 115,978 params, 100.00% on the synthetic test set. Student: 29,834 params (3.9x smaller), reaching 100.00% at epoch 3 with `pseudo_keep=1.000`.

### 6.3 End-to-End Resource Profile (measured)

| Stage | top-1 (%) | params | FP32 / INT8 (MB) | MFLOPs | PeakAct (KB) | TotalAct (KB) | CPU (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train-time student $g_s$ | 100.00 | 29,834 | 0.1138 / 0.0285 | 11.470 | 64.0 | 944.5 | 0.818 |
| Re-parameterized $g_d$ | **100.00** | 26,554 | 0.1013 / 0.0253 | 10.323 | 64.0 | 352.8 | 0.296 |
| Pruned 0.25 + fine-tune $g_p$ | 100.00 | 19,342 | 0.0738 / 0.0184 | 7.522 | 64.0 | 304.8 | 0.414 |
| QAT INT8 $g_q$ | 100.00 | 19,342 | - / 0.0184 | 7.522 | 64.0 | 304.8 | 0.820 |

* Parameters `29,834 -> 19,342` (**-35.17%**), FLOPs `11.470 -> 7.522` MFLOPs (**-34.42%**), total activation bytes `944.5 -> 304.8 KB` (-67.7%).
* Applied pruning ratios: `[0.0, 0.25, 0.25, 0.0]` over channel counts `[16, 16, 32, 64]` -> `[16, 12, 24, 64]`. The stem and the head-feeding convolution are protected. Accuracy right after pruning is 81.25% and recovers to 100.00% after one fine-tuning epoch.
* **Peak activation stays at 64 KB** because the protected 16-channel stem output dominates it. If SRAM is the binding constraint, set `deploy.prune_skip_first=0` or give the stem a small per-layer ratio. This is the explicit trade-off behind the default protection.
* Exported int8 convolution weights: **18,576 bytes across 4 layers**, plus per-channel scales, fp32 biases and the fp32 head.
* Independent evaluation of `deploy_final.pt`: 100.00% (n=128), 7.522 MFLOPs / 3,760,768 MACs, peak 64.0 KB, 0.832 ms/image.
* CPU latency is a same-machine bs=1 median at sub-millisecond scale; it fluctuates with scheduling and caching. Fake-quant layers are **simulated** in PyTorch rather than fused integer kernels, which is why QAT latency (0.820 ms) exceeds the fp32 pruned model (0.414 ms). Neither figure is a deployment speed claim.

### 6.4 Quick Ablation (synthetic, 2 epochs)

`python scripts/ablate.py --config configs/selftest.yaml` produces `runs/ablation/ablation.csv` and `ablation.md`:

| Variant | top-1 (%) | params | MFLOPs | PeakAct (KB) |
|---|---:|---:|---:|---:|
| A `ce_only` | 79.69 | 26,554 | 10.323 | 64.0 |
| B `+kd` | 78.91 | 26,554 | 10.323 | 64.0 |
| C `+ssl` | 71.09 | 26,554 | 10.323 | 64.0 |
| D `+prune` | 78.91 | 19,342 | 7.522 | 64.0 |
| E `+qat` | 82.03 | 19,342 | 7.522 | 64.0 |
| F `+ptq` | 71.88 | 26,554 | 10.323 | 64.0 |

**Observations, stated as they are:**

* **A -> B -> C declines.** The teacher in this 2-epoch run reaches only 48.44%, so its soft targets and pseudo-labels are weak; the extra objectives dilute the CE gradient. On the 6-epoch run in 6.3 the same full objective reaches 100.00%. This fast ablation is therefore a pipeline sanity check, not evidence for or against KD or FixMatch. Evaluate them under the full protocol, and tune `ssl.unsup_warmup`, `ssl.lambda_u`, `ssl.tau` and `ssl.pseudo_temperature` when the teacher is under-trained.
* **C -> D / E** shows the compression: 26,554 -> 19,342 params and 10.323 -> 7.522 MFLOPs with only 2 recovery epochs.
* **E > D** is mostly the two extra QAT fine-tuning epochs, not a benefit of quantization itself.
* **F is not comparable to A/B**: it is PTQ applied to variant C (71.09%) without pruning, and PTQ has no fine-tuning step.

---

## 7 Limitations

1. **Re-parameterization applies to RepNet only.** `MobileNetV2Lite` keeps residuals and depthwise convolutions; it is a baseline and does not enter the fold/prune/INT8 chain.
2. **Pruning is one-shot L1 ranking**, not iterative or activation-based; [6] also reports substantial layer-wise sensitivity differences. Per-layer ratios are supported but must currently be set manually.
3. **Pseudo-label quality depends on the teacher.** An under-fitted teacher can leave $\mathcal M$ empty. `pseudo_temperature` and `pseudo_source` are provided; EMA teachers and curriculum thresholds (as in FlexMatch) are not.
4. **Quantization export is a parameter package, not an executable kernel.** A target-side integer implementation is required; no fused integer operator ships with this repository.
5. **All reported numbers come from the synthetic functional check.** Generalization must be assessed with the CIFAR protocol or on the target domain.
6. **`peak_activation_kb`** measures the largest single output tensor, not the true allocator peak, which also depends on operator implementation and buffer reuse.

---

## 8 References

[1] Sandler M., Howard A., Zhu M., Zhmoginov A., Chen L.-C. *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR 2018. arXiv:1801.04381.

[2] Ding X., Zhang X., Ma N., Han J., Ding G., Sun J. *RepVGG: Making VGG-style ConvNets Great Again*. CVPR 2021. arXiv:2101.03697.

[3] Hinton G., Vinyals O., Dean J. *Distilling the Knowledge in a Neural Network*. 2015. arXiv:1503.02531.

[4] Romero A., Ballas N., Kahou S. E., Chassang A., Gatta C., Bengio Y. *FitNets: Hints for Thin Deep Nets*. ICLR 2015. arXiv:1412.6550.

[5] Sohn K., Berthelot D., Li C.-L., Zhang Z., Carlini N., Cubuk E. D., Kurakin A., Zhang H., Raffel C. *FixMatch: Simplifying Semi-Supervised Learning with Consistency and Confidence*. NeurIPS 2020. arXiv:2001.07685.

[6] Li H., Kadav A., Durdanovic I., Samet H., Graf H. P. *Pruning Filters for Efficient ConvNets*. ICLR 2017. arXiv:1608.08710.

[7] Jacob B., Kligys S., Chen B., Zhu M., Tang M., Howard A., Adam H., Kalenichenko D. *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. CVPR 2018, pp. 2704-2713.

[8] Krishnamoorthi R. *Quantizing deep convolutional networks for efficient inference: A whitepaper*. 2018. arXiv:1806.08342.

---

## Appendix A: Reproduction Checklist

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/selftest.py

# Full protocol (needs CIFAR-10 data)
python scripts/train_teacher.py --config configs/default.yaml
python scripts/train_student.py --config configs/default.yaml --teacher runs/teacher.pt
python scripts/export.py       --config configs/default.yaml --ckpt runs/student_train.pt
python scripts/evaluate.py     --ckpt runs/deploy_final.pt --report runs/final_report.json
python scripts/ablate.py       --config configs/default.yaml

# Extreme low-label setting: 4 labels per class
python scripts/train_teacher.py --config configs/default.yaml --set data.labels_per_class=4
```

## Appendix B: File Index

| To change | Go to |
|---|---|
| Network width/depth, teacher capacity | `configs/default.yaml` -> `model.*`; `lrz/models.py` |
| Folding formula | `lrz/reparam.py`: `fuse_conv_bn`, `reparameterize_block` |
| Distillation weights and temperature | `configs/default.yaml` -> `distill.*`; `lrz/distill.py` |
| Pseudo-label threshold and sharpening | `configs/default.yaml` -> `ssl.*`; `lrz/ssl.py` |
| Per-layer pruning, protected layers, channel floors | `configs/default.yaml` -> `deploy.*`; `lrz/prune.py` |
| Activation calibration / PTQ / int8 export | `lrz/quant.py`; `scripts/export.py` |
| Augmentation strength | `lrz/data.py`: `WeakAug`, `StrongAug` |
| Resource metric conventions and hook dedup | `lrz/metrics.py` |
