"""Official SMOW-Net (Pattern Recognition 2026) with multispectral input adapter."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from ..common import validate_channels, validate_input
from third_party.smow_net.SMOW_Net import SMOW_Net


class SMOWNet(nn.Module):
    def __init__(self, in_channels=13):
        super().__init__()
        validate_channels(in_channels)
        self.in_channels = in_channels
        stream_channels = 7 if in_channels == 13 else 6
        # Preserve ResNet18 and the author's exact 2D->3D conversion. This is a
        # scratch comparison: do not download or require RGB ImageNet weights.
        backbone = resnet18(weights=None)
        backbone.conv1 = nn.Conv2d(stream_channels, 64, 7, stride=2, padding=3, bias=False)
        nn.init.kaiming_normal_(backbone.conv1.weight, mode="fan_out", nonlinearity="relu")
        self.network = SMOW_Net(backbone)

    def forward(self, image):
        validate_input(image, self.in_channels)
        height, width = image.shape[-2:]
        target_h = max(64, ((height + 63) // 64) * 64)
        target_w = max(64, ((width + 63) // 64) * 64)
        if (height, width) != (target_h, target_w):
            image = F.pad(image, (0, target_w - width, 0, target_h - height), mode="replicate")
        before, after = image[:, :6], image[:, 6:12]
        if self.in_channels == 13:
            prior = image[:, 12:13]
            before = torch.cat((before, prior), dim=1)
            after = torch.cat((after, prior), dim=1)
        return self.network(before, after)[..., :height, :width]
