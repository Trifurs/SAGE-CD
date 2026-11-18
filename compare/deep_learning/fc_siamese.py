"""Adapters around the authors' ICIP 2018 change-detection architectures.

Daudt, Le Saux and Boulch, Fully Convolutional Siamese Networks for Change
Detection, ICIP 2018, pp.4063-4067, doi:10.1109/ICIP.2018.8451652.

Upstream network definitions preserve fixed widths, BatchNorm, dropout,
transposed convolutions, replication padding and fusion topology. See
third_party/fc_cd/SOURCE.json and LICENSE_NOTICE.md for provenance.
"""

from __future__ import annotations

import torch
from torch import nn

from third_party.fc_cd.siamunet_conc import SiamUnet_conc
from third_party.fc_cd.siamunet_diff import SiamUnet_diff
from third_party.fc_cd.unet import Unet

from ..common import validate_channels, validate_input


class _FCInputOutputAdapter(nn.Module):
    """Preserve upstream two-class parameters and expose one equivalent logit.

    sigmoid(z1-z0) equals softmax(z)[1]. Removing parameter-free LogSoftmax and
    returning the two logits' difference retains the original binary model.
    Appending the same static terrain prior to both dates is a dataset input
    adaptation, not a multimodal method proposed in the original paper.
    """

    official_widths = (16, 32, 64, 128)

    def __init__(self, in_channels: int, base_channels: int) -> None:
        super().__init__()
        validate_channels(in_channels)
        if not isinstance(base_channels, int) or base_channels < 4:
            raise ValueError("base_channels must be an integer >= 4")
        self.in_channels = in_channels
        self.stream_channels = 7 if in_channels == 13 else 6
        # API compatibility only: paper architectures retain their fixed width.
        self.requested_base_channels = base_channels
        self.base_channels = self.official_widths[0]

    def temporal_inputs(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        validate_input(x, self.in_channels)
        if min(x.shape[-2:]) < 16:
            raise ValueError("The official four-pool FC architectures need H and W >= 16")
        before, after = x[:, :6], x[:, 6:12]
        if self.in_channels == 13:
            prior = x[:, 12:13]
            before = torch.cat((before, prior), dim=1)
            after = torch.cat((after, prior), dim=1)
        return before, after

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        before, after = self.temporal_inputs(x)
        logits = self.network(before, after)
        return logits[:, 1:2] - logits[:, 0:1]


class FCEarlyFusion(_FCInputOutputAdapter):
    """Original FC-EF topology, with 12 or repacked 14 optical/prior channels."""

    def __init__(self, in_channels: int = 13, base_channels: int = 32) -> None:
        super().__init__(in_channels, base_channels)
        self.network = Unet(input_nbr=2 * self.stream_channels, label_nbr=2)
        self.network.sm = nn.Identity()


class FCSiamese(_FCInputOutputAdapter):
    """Original FC-Siam-conc or FC-Siam-diff with the shared-weight encoder."""

    def __init__(self, in_channels: int = 13, base_channels: int = 32,
                 fusion: str = "diff") -> None:
        super().__init__(in_channels, base_channels)
        if fusion not in ("conc", "diff"):
            raise ValueError("fusion must be 'conc' or 'diff'")
        self.fusion = fusion
        constructor = SiamUnet_conc if fusion == "conc" else SiamUnet_diff
        self.network = constructor(input_nbr=self.stream_channels, label_nbr=2)
        self.network.sm = nn.Identity()
