"""LRNet: a decoupled lightweight neural network for low-resource settings.

Three decouplings:

1. Structure -- multi-branch training / single-path 3x3 inference (structural
   re-parameterization).
2. Capacity -- a large teacher exists only during training and injects soft
   targets and hints into a small student.
3. Supervision -- weak-view pseudo-labels with strong-view consistency let
   unlabeled data supply gradients.

Deployment adds structured channel pruning and INT8 quantization-aware training.
"""

__version__ = "1.0.0"

from .models import build_model, RepNet, MobileNetV2Lite
from .reparam import switch_to_deploy, verify_reparam_equivalence
from .distill import DistillLoss, HintProjector
from .ssl import FixMatchLoss
from .prune import prune_deploy_model
from .quant import (apply_fake_quant, export_int8_package, ptq_int8,
                    calibrate_activations, set_calibrate_mode)
from .metrics import resource_profile, accuracy

__all__ = [
    "build_model", "RepNet", "MobileNetV2Lite",
    "switch_to_deploy", "verify_reparam_equivalence",
    "DistillLoss", "HintProjector", "FixMatchLoss",
    "prune_deploy_model", "apply_fake_quant", "export_int8_package", "ptq_int8",
    "calibrate_activations", "set_calibrate_mode",
    "resource_profile", "accuracy",
]
