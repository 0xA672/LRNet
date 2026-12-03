"""Numerical and behavioral regression tests.

Run with: python -m unittest discover -s tests -v
"""
from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import torch
import torch.nn as nn

from lrz.blocks import RepBlock, ConvReLU
from lrz.data import SemiSampler
from lrz.distill import DistillLoss
from lrz.metrics import activation_peak, count_flops, _iter_stat_modules
from lrz.models import RepNet
from lrz.prune import prune_deploy_model
from lrz.quant import (FakeQuantConv2d, apply_fake_quant, calibrate_activations,
                       ptq_int8, set_calibrate_mode)
from lrz.reparam import verify_reparam_equivalence
from lrz.ssl import FixMatchLoss


def _deploy(width=8):
    m = RepNet(num_classes=10, width=width, num_blocks=[1, 1, 1], dropout=0.0)
    _, deploy = verify_reparam_equivalence(m)
    deploy.eval()
    return deploy


def _conv_layers(seq):
    return [m for m in seq if isinstance(m, ConvReLU)]


class TestReparam(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def _net(self):
        return RepNet(num_classes=10, width=8, num_blocks=[1, 1, 1], dropout=0.0)

    def test_equivalence_random(self):
        m = self._net()
        diff, deploy = verify_reparam_equivalence(m, input_shape=(2, 3, 32, 32))
        self.assertLess(diff, 1e-4)
        self.assertFalse(any(isinstance(x, RepBlock) for x in deploy.modules()))

    def test_equivalence_after_bn_updates(self):
        m = self._net().train()
        for _ in range(4):
            m(torch.randn(4, 3, 32, 32))
        diff, _ = verify_reparam_equivalence(m, input_shape=(3, 3, 32, 32))
        self.assertLess(diff, 1e-4)

    def test_folded_conv_keeps_dtype_and_device(self):
        # Regression for the fragile "construct on CPU, copy, then move" order.
        m = self._net().double()
        verify_reparam_equivalence(m)
        for b in m.iter_blocks():
            self.assertEqual(b.rbr_reparam.weight.dtype, torch.float64)
            self.assertEqual(b.rbr_reparam.bias.dtype, torch.float64)
            self.assertEqual(b.rbr_reparam.weight.device,
                             b.rbr_reparam.bias.device)

    def test_prune_zero_is_identity(self):
        deploy = _deploy()
        x = torch.randn(2, 3, 32, 32)
        y0 = deploy(x)
        p, _ = prune_deploy_model(deploy, ratio=0.0, skip_first=0, skip_last=0,
                                  min_keep=10 ** 6, min_keep_ratio=1.0)
        p.eval()
        self.assertLess((y0 - p(x)).abs().max().item(), 1e-5)

    def test_prune_reduces_params_and_flops(self):
        deploy = _deploy(width=16)
        p, info = prune_deploy_model(deploy, ratio=0.4)
        n0 = sum(x.numel() for x in deploy.parameters())
        n1 = sum(x.numel() for x in p.parameters())
        self.assertLess(n1, n0)
        # The last convolution is protected by default, so compare real FLOPs
        # rather than the (unchanged) classifier input width.
        self.assertLess(count_flops(p, (1, 3, 32, 32))["macs"],
                        count_flops(deploy, (1, 3, 32, 32))["macs"])
        self.assertEqual(p(torch.randn(2, 3, 32, 32)).shape, (2, 10))

    def test_prune_protects_boundary_layers(self):
        deploy = _deploy(width=16)
        before = [m.conv.out_channels for m in _conv_layers(deploy)]
        p, info = prune_deploy_model(deploy, ratio=0.4)
        after = [m.conv.out_channels for m in _conv_layers(p)]
        self.assertEqual(info["skip_first"], 1)
        self.assertEqual(info["skip_last"], 1)
        self.assertEqual(before[0], after[0])   # stem untouched
        self.assertEqual(before[-1], after[-1]) # conv before head untouched
        self.assertLess(after[1], before[1])
        self.assertTrue(info["layers"][0]["protected"])
        self.assertTrue(info["layers"][-1]["protected"])

    def test_prune_per_layer_ratios(self):
        deploy = _deploy(width=16)
        before = [m.conv.out_channels for m in _conv_layers(deploy)]
        ratios = [0.0, 0.5, 0.0, 0.0]
        p, info = prune_deploy_model(deploy, ratio=0.0, layer_ratios=ratios,
                                     skip_first=0, skip_last=0,
                                     min_keep=2, min_keep_ratio=0.0)
        after = [m.conv.out_channels for m in _conv_layers(p)]
        self.assertEqual(info["layer_ratios"], ratios)
        self.assertEqual(after[0], before[0])
        self.assertEqual(after[1], before[1] // 2)
        self.assertEqual(after[2], before[2])
        self.assertEqual(after[3], before[3])

    def test_prune_dict_override_and_invalid(self):
        deploy = _deploy(width=16)
        p, info = prune_deploy_model(deploy, ratio=0.2, layer_ratios={2: 0.75},
                                     skip_first=1, skip_last=1)
        self.assertEqual(info["layer_ratios"][2], 0.75)
        self.assertEqual(info["layer_ratios"][0], 0.0)
        self.assertEqual(p(torch.randn(1, 3, 32, 32)).shape, (1, 10))
        with self.assertRaises(ValueError):
            prune_deploy_model(deploy, ratio=0.2, layer_ratios=[0.1] * 3)
        with self.assertRaises(ValueError):
            prune_deploy_model(deploy, ratio=1.0)

    def test_prune_min_keep_floor(self):
        deploy = _deploy(width=8)  # first conv has only 8 output channels
        _, info = prune_deploy_model(deploy, ratio=0.9, skip_first=0,
                                     skip_last=0, min_keep=8,
                                     min_keep_ratio=0.25)
        self.assertGreaterEqual(info["layers"][0]["after"], 8)


class TestMetrics(unittest.TestCase):
    def test_stat_modules_exclude_inner_conv(self):
        deploy = _deploy()
        apply_fake_quant(deploy)
        inner = {id(m.conv) for m in deploy.modules()
                 if isinstance(m, FakeQuantConv2d)}
        mods = list(_iter_stat_modules(deploy))
        self.assertEqual(sum(isinstance(m, FakeQuantConv2d) for m in mods), 4)
        self.assertEqual(sum(isinstance(m, nn.Linear) for m in mods), 1)
        for m in mods:
            self.assertNotIn(id(m), inner)

    def test_flops_not_double_counted(self):
        deploy = _deploy()
        fp32 = count_flops(deploy, (1, 3, 32, 32))
        apply_fake_quant(deploy)
        q = count_flops(deploy, (1, 3, 32, 32))
        self.assertEqual(fp32["macs"], q["macs"])
        self.assertEqual(fp32["flops"], q["flops"])
        self.assertEqual(fp32["counted_layers"], q["counted_layers"])

    def test_activation_peak_unaffected_by_fake_quant(self):
        deploy = _deploy()
        fp32 = activation_peak(deploy, (1, 3, 32, 32))
        apply_fake_quant(deploy)
        q = activation_peak(deploy, (1, 3, 32, 32))
        self.assertEqual(fp32["peak_kb"], q["peak_kb"])


class TestQuant(unittest.TestCase):
    def test_fake_quant_ste(self):
        conv = nn.Conv2d(4, 4, 3, padding=1)
        fq = FakeQuantConv2d(conv)
        x = torch.randn(2, 4, 8, 8, requires_grad=True)
        fq(x).sum().backward()
        self.assertIsNotNone(conv.weight.grad)
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(conv.weight.grad).all())

    def test_act_scale_initializes_from_observation(self):
        fq = FakeQuantConv2d(nn.Conv2d(3, 4, 3, padding=1))
        fq.update_act_scale(torch.randn(2, 3, 8, 8) * 0.1)
        self.assertTrue(bool(fq.scale_initialized))
        self.assertLess(float(fq.act_scale.item()), 1.0)

    def test_calibrate_keeps_eval_mode(self):
        deploy = _deploy().eval()
        apply_fake_quant(deploy)
        fqs = [m for m in deploy.modules() if isinstance(m, FakeQuantConv2d)]
        self.assertTrue(all(not f.training for f in fqs))
        used = calibrate_activations(deploy, [(torch.randn(2, 3, 32, 32),)] * 2)
        self.assertEqual(used, 2)
        self.assertTrue(all(not f.training for f in fqs))
        self.assertTrue(all(bool(f.scale_initialized) for f in fqs))
        self.assertTrue(all(not f.calibrate_mode for f in fqs))
        self.assertTrue(all(float(f.act_scale.item()) > 0 for f in fqs))

    def test_set_calibrate_mode_toggles(self):
        deploy = _deploy()
        apply_fake_quant(deploy)
        set_calibrate_mode(deploy, True)
        self.assertTrue(all(f.calibrate_mode for f in deploy.modules()
                            if isinstance(f, FakeQuantConv2d)))
        set_calibrate_mode(deploy, False)
        self.assertTrue(all(not f.calibrate_mode for f in deploy.modules()
                            if isinstance(f, FakeQuantConv2d)))

    def test_ptq_does_not_flip_training(self):
        deploy = _deploy().eval()
        pkg, qmodel = ptq_int8(deploy, [(torch.randn(2, 3, 32, 32),)] * 2,
                               return_model=True)
        self.assertEqual(pkg["calibration_batches"], 2)
        self.assertFalse(qmodel.training)
        self.assertTrue(all(not f.training for f in qmodel.modules()
                            if isinstance(f, FakeQuantConv2d)))


class TestLosses(unittest.TestCase):
    def test_fixmatch_mask(self):
        fm = FixMatchLoss(tau=0.95)
        lw = torch.tensor([[10.0, 0.0, 0.0], [0.1, 0.1, 0.1]])
        ls = torch.randn(2, 3, requires_grad=True)
        loss, keep, conf = fm(lw, ls)
        self.assertGreaterEqual(keep, 0.0)
        self.assertLessEqual(keep, 1.0)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(ls.grad)

    def test_distill_soft_only(self):
        crit = DistillLoss(temperature=4.0, alpha=0.7)
        s = torch.randn(4, 10, requires_grad=True)
        t = torch.randn(4, 10)
        loss, info = crit(s, t, labels=None)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(info["ce"], 0.0)
        loss.backward()
        self.assertIsNotNone(s.grad)


class TestSemiSampler(unittest.TestCase):
    def test_pure_supervised_small_pool(self):
        # n_labeled < batch_size: previously produced out-of-range indices.
        s = SemiSampler(n_labeled=5, n_total=5, batch_size=16,
                        n_labeled_per_batch=8, seed=0)
        self.assertTrue(s.pure_supervised)
        for batch in s:
            self.assertEqual(len(batch), 16)
            self.assertTrue(all(0 <= i < 5 for i in batch))

    def test_pure_supervised_large_pool(self):
        s = SemiSampler(n_labeled=100, n_total=100, batch_size=16,
                        n_labeled_per_batch=8, seed=0)
        for batch in s:
            self.assertEqual(len(batch), 16)
            self.assertTrue(all(0 <= i < 100 for i in batch))

    def test_mixed_batches(self):
        s = SemiSampler(n_labeled=20, n_total=120, batch_size=16,
                        n_labeled_per_batch=6, seed=1)
        for batch in s:
            self.assertEqual(len(batch), 16)
            self.assertEqual(sum(i < 20 for i in batch), 6)
            self.assertEqual(sum(20 <= i < 120 for i in batch), 10)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            SemiSampler(0, 100, 16, 8)
        with self.assertRaises(ValueError):
            SemiSampler(20, 10, 16, 8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
