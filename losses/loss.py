"""Final masked BCE objective, reduced in FP32 on valid labeled pixels only.

This release intentionally exposes the frozen experiment's BCE recipe only.
Unknown/invalid pixels are selected out before numerical operations.
"""
from collections.abc import Mapping
import math

import torch
from torch import nn
from torch.nn import functional as F


def _finite_number(value, name, *, positive=False):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite number") from error
    if not math.isfinite(number) or (number <= 0 if positive else number < 0):
        qualifier = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return number


def validate_loss_config(loss_config=None, pos_weight=1.0):
    """Return the explicit BCE recipe and reject unsupported or ambiguous options."""
    if loss_config is None:
        source = {}
    elif isinstance(loss_config, str):
        source = {"name": loss_config}
    elif isinstance(loss_config, Mapping):
        source = dict(loss_config)
    else:
        raise ValueError("loss must be an object or 'bce'")
    name = source.pop("name", "bce")
    if name != "bce":
        raise ValueError(f"Unsupported loss {name!r}; this release supports 'bce' only")
    effective_pos_weight = _finite_number(pos_weight, "pos_weight", positive=True)
    if "pos_weight" in source:
        serialized = _finite_number(source.pop("pos_weight"), "pos_weight", positive=True)
        if serialized != effective_pos_weight:
            raise ValueError("Loss pos_weight conflicts with the training pos_weight argument")
    unknown = set(source).difference({"bce_weight"})
    if unknown:
        raise ValueError(f"Unknown options for bce: {', '.join(sorted(unknown))}")
    weight = _finite_number(source.get("bce_weight", 1.0), "bce_weight", positive=True)
    return {"name": "bce", "bce_weight": weight, "pos_weight": effective_pos_weight}


def _masked_inputs(logits, labels, valid):
    if logits.ndim != 4 or logits.shape[1] != 1 or not logits.is_floating_point():
        raise ValueError("Expected floating-point binary logits shaped [B, 1, H, W]")
    scores = logits[:, 0].float()
    if scores.shape != labels.shape:
        raise ValueError(f"Logit/label shape mismatch: {scores.shape} vs {labels.shape}")
    mask = labels != -100
    if valid is not None:
        if valid.shape != labels.shape:
            raise ValueError("Valid-mask shape must exactly match labels")
        mask = mask & valid.bool()
    targets = labels[mask]
    if targets.numel() and not torch.all((targets == 0) | (targets == 1)):
        raise ValueError("Valid labels must be 0 or 1; ignore_index is -100")
    selected_scores = scores[mask]
    if selected_scores.numel() and not torch.isfinite(selected_scores).all():
        raise FloatingPointError("Non-finite logits on valid labeled pixels")
    return scores, mask, selected_scores, targets.float()



class MaskedBinaryLoss(nn.Module):
    """BCE with explicit observation masking and a serializable recipe."""

    def __init__(self, loss_config=None, pos_weight=1.0):
        super().__init__()
        self.config = validate_loss_config(loss_config, pos_weight)
        self.register_buffer("pos_weight", torch.tensor(self.config["pos_weight"], dtype=torch.float32))

    def forward(self, logits, labels, valid=None):
        with torch.autocast(device_type=logits.device.type, enabled=False):
            _, _, selected_scores, target = _masked_inputs(logits, labels, valid)
            if not selected_scores.numel():
                zero = selected_scores.sum()
                return {"total": zero, "bce": zero}
            bce = F.binary_cross_entropy_with_logits(
                selected_scores, target, pos_weight=self.pos_weight.float())
            return {"total": self.config["bce_weight"] * bce, "bce": bce}


def build_loss(loss_config=None, pos_weight=1.0):
    """Construct the final objective; caller moves its buffer to the device."""
    return MaskedBinaryLoss(loss_config, pos_weight=pos_weight)
