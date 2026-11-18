"""CFNet (JSTARS 2025), adapted from the fixed official implementation."""
import torch
from torch import nn
from torch.nn import functional as F
from compare.common import validate_input, validate_channels
from third_party.cfnet.runtime.CFNet import CFNet


class CFNetBaseline(nn.Module):
    def __init__(self, in_channels=13):
        super().__init__()
        validate_channels(in_channels)
        self.in_channels = in_channels
        self.network = CFNet(6 if in_channels == 12 else 7, 1)

    def forward(self, image):
        validate_input(image, self.in_channels)
        height, width = image.shape[-2:]
        before, after = image[:, :6], image[:, 6:12]
        if self.in_channels == 13:
            before = torch.cat((before, image[:, 12:13]), 1)
            after = torch.cat((after, image[:, 12:13]), 1)
        target_h, target_w = max(32, (height+15)//16*16), max(32, (width+15)//16*16)
        padding = (0, target_w-width, 0, target_h-height)
        before, after = F.pad(before, padding, mode='replicate'), F.pad(after, padding, mode='replicate')
        score = self.network(before, after, before.device)[0]
        # Expose the author's pre-tanh score for the common masked BCE loss.
        # This changes output/loss semantics: the author's MSE target is {0,1}
        # and its threshold is tanh(z)>.5, not a binary-logit interface.
        return score[..., :height, :width]
