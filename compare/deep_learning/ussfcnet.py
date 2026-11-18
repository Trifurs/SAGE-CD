"""Input/logit adapter around the published authors' USSFC-Net implementation.

Source: SUST-reynole/USSFC-Net, commit 49ee4308ad6eb846390af231ae75140b0b93a9e1.
The preserved source, minimal runtime diff, and license status live under
third_party/ussfcnet. The multiscale and spatial-spectral blocks are unchanged.
"""

import torch
from torch import nn
from torch.nn import functional as F

from compare.common import validate_channels, validate_input
from third_party.ussfcnet.networks.USSFCNet import USSFCNet


class USSFCNetBaseline(nn.Module):
    """Author implementation with its fixed ratio=0.5 and original one-logit head."""

    def __init__(self, in_channels=13, base_channels=32):
        super().__init__()
        validate_channels(in_channels)
        self.in_channels = in_channels
        self.stream_channels = 7 if in_channels == 13 else 6
        # base_channels is a shared factory argument; published widths stay fixed.
        self.network = USSFCNet(in_ch=self.stream_channels, out_ch=1, ratio=0.5)

    def forward(self, image):
        validate_input(image, self.in_channels)
        before, after = image[:, :6], image[:, 6:12]
        if self.in_channels == 13:
            prior = image[:, 12:13]
            before = torch.cat((before, prior), dim=1)
            after = torch.cat((after, prior), dim=1)
        height, width = image.shape[-2:]
        # Dataset patches are 256 x 256. This only extends support to arbitrary
        # image sizes without changing the author's skip/upsampling operations.
        target_h = max(32, ((height + 15) // 16) * 16)
        target_w = max(32, ((width + 15) // 16) * 16)
        padding = (0, target_w - width, 0, target_h - height)
        if padding[1] or padding[3]:
            before = F.pad(before, padding, mode="replicate")
            after = F.pad(after, padding, mode="replicate")
        return self.network(before, after)[..., :height, :width]
