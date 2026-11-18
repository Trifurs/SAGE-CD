"""Opt-in, evaluation-only direct graph inference for frozen SAGE-CD.

The training implementation computes an optical state and its prior-induced
difference together. This preserves exactly zero neutral corrections and
their optical derivatives. Evaluation needs only their sum: in real
arithmetic it is the same four Jacobi iterations with the perturbed unary,
precision and edges. This adapter computes that sum directly, retaining the
original model, weights, padding and LRBP potentials. FP32 rounding may differ;
it must pass a checkpoint-bound numerical compatibility audit before use.

The adapter deliberately does not populate ``last_prior_diagnostics``: those
quantities require the optical/difference states that this path avoids.
Any diagnostic dictionary already stored on the source model is untouched and
is not updated by this adapter. Training and the model registry are unchanged.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .components import (
    EDGE_OFFSETS, PRIOR_CENTER, edge_endpoints, jacobi_graph,
)
from .sage_cd import SAGECD


class FastSAGECDInference(nn.Module):
    """Share an already-evaluating full LRBP model; allocate no new parameters.

    Call ``source.eval()`` before constructing this adapter. It rejects source
    deletion subclasses and training mode, including a source submodule that
    has been independently returned to training mode. ``torch.no_grad`` (or inference mode) is
    required from the caller; enabled gradients are rejected. This is an optional
    deployment backend, not a replacement for the training forward method.
    """

    diagnostics_available = False

    def __init__(self, source: SAGECD):
        super().__init__()
        if type(source) is not SAGECD:
            raise TypeError('Fast inference requires the full SAGECD model')
        if any(module.training for module in source.modules()):
            raise ValueError('Source and all its submodules must already be in eval mode')
        self.source = source
        # Do not call source.train/eval or change its tensors during wrapping.
        self.training = False

    def train(self, mode: bool = True) -> FastSAGECDInference:
        if type(mode) is not bool:
            raise ValueError('Training mode must be a boolean')
        if mode:
            raise RuntimeError('FastSAGECDInference is eval-only; use the original model for training')
        if any(module.training for module in self.source.modules()):
            raise RuntimeError('Source or one of its submodules has left eval mode')
        self.training = False
        return self

    def forward(self, x: Tensor) -> Tensor:
        if self.training or any(module.training for module in self.source.modules()):
            raise RuntimeError('FastSAGECDInference requires eval mode throughout the source model')
        if torch.is_grad_enabled():
            raise RuntimeError('FastSAGECDInference requires torch.no_grad or inference_mode')
        if x.ndim != 4 or x.shape[1] not in (12, 13):
            raise ValueError('Expected BCHW with 12 or 13 channels')
        if min(x.shape[0], *x.shape[-2:]) < 1:
            raise ValueError('Batch and spatial dimensions must be positive')
        original = x.shape[-2:]
        padded = tuple(max(32, ((n + 15) // 16) * 16) for n in original)
        if padded != original:
            x = F.pad(x, (0, padded[1] - original[1], 0, padded[0] - original[0]))
        with torch.autocast(device_type=x.device.type, enabled=False):
            present = x[:, :12].detach().float().abs().sum(1, keepdim=True) > 0
            center = x.new_full((), PRIOR_CENTER).float()
            prior = x[:, 12:13].float() if x.shape[1] == 13 else present.float() * center
            offset = (prior - center) * present
        unary, decoded, descriptor = self.source.jdr(x[:, :6], x[:, 6:12])
        precision, weights = self.source.oagi.graph(decoded, descriptor)
        # Retain the original coefficient interpolation, RBF basis and /8
        # normalization. Bypass only the coupled state/difference recursion.
        _, potential = self.source.napm.potential_fields(unary, decoded, offset, present)
        with torch.autocast(device_type=x.device.type, enabled=False):
            strength = 2 * self.source.napm.unary_strength_raw.float().sigmoid()
            unary_shift = strength * potential[:, :1].tanh()
            precision_shift = .5 * precision * potential[:, 1:2].tanh()
            shifted_weights = []
            for index, (weight, off) in enumerate(zip(weights, EDGE_OFFSETS)):
                first, second = edge_endpoints(potential[:, index + 2:index + 3], off)
                weight_shift = .75 * weight * ((first + second) * .5).tanh()
                shifted_weights.append(weight + weight_shift)
            output = jacobi_graph(
                unary.float() + unary_shift, precision + precision_shift,
                shifted_weights, self.source.napm.steps)
        return output[..., :original[0], :original[1]]


# Compatibility alias for existing integrations; both names share one class.
FastTerrainGraphInference = FastSAGECDInference

__all__ = ['FastSAGECDInference', 'FastTerrainGraphInference']
