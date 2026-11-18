"""Input/output adapter around the authors' unmodified SNUNet-CD + ECAM.

See ``third_party/snunet_cd/SOURCE.json`` and ``compare/METHOD_REFERENCES.md`` for
provenance, MIT licensing, the published reference and exact task adaptations.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from compare.common import validate_channels, validate_input
from third_party.snunet_cd.Models import SNUNet_ECAM


class SNUNetCD(nn.Module):
    """Official fixed-width SNUNet_ECAM with six/seven bands per timestamp.

    Inputs: before(6), after(6), optional susceptibility(1). The auxiliary band
    is appended unchanged to both timestamps. The original binary two-logit
    head is retained; their difference is the project's single binary logit.
    """

    def __init__(self, in_channels: int = 13) -> None:
        super().__init__()
        validate_channels(in_channels)
        self.in_channels = in_channels
        self.temporal_channels = 6 + int(in_channels == 13)
        self.network = SNUNet_ECAM(in_ch=self.temporal_channels, out_ch=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        validate_input(x, self.in_channels)
        height, width = x.shape[-2:]
        # The original nested decoder requires exact 2x shape matches. Padding
        # outside the network preserves it unchanged; 256x256 needs no padding.
        # A minimum of 32 also avoids B=1 BatchNorm on a 1x1 bottom feature.
        target_h = max(32, ((height + 15) // 16) * 16)
        target_w = max(32, ((width + 15) // 16) * 16)
        if target_h != height or target_w != width:
            x = F.pad(x, (0, target_w - width, 0, target_h - height), mode="replicate")
        before, after = x[:, :6], x[:, 6:12]
        if self.in_channels == 13:
            prior = x[:, 12:13]
            before = torch.cat((before, prior), dim=1)
            after = torch.cat((after, prior), dim=1)
        # Official SNUNet_ECAM returns a one-element tuple (fused ECAM logits,).
        logits = self.network(before, after)[0]
        # sigmoid(z1-z0) == softmax([z0,z1])[:,1]; no classifier replacement.
        binary_logit = logits[:, 1:2] - logits[:, 0:1]
        return binary_logit[:, :, :height, :width]


__all__ = ["SNUNetCD"]
