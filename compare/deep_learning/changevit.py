"""ChangeViT-S author architecture with explicit multispectral/scratch adaptation.

The paper's principal small variant uses DINOv2 initialization. This adapter
keeps its 12-layer/384-channel ViT, ResNet detail capture, three cross-attention
feature injectors and temporal decoder, but trains all active layers from
scratch under the common project protocol. It makes no DINO-pretraining or
published-accuracy claim. See third_party/changevit/SOURCE.json.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from compare.common import validate_channels, validate_input
from third_party.changevit.trainer import Trainer


class ChangeViT(nn.Module):
    """Fixed ChangeViT-S, shared 6/7-band streams, one pre-sigmoid output."""

    def __init__(self, in_channels: int = 13, base_channels: int = 32):
        super().__init__()
        validate_channels(in_channels)
        if type(in_channels) is not int:
            raise ValueError('in_channels must be the integer 12 or 13')
        if type(base_channels) is not int or base_channels != 32:
            raise ValueError('ChangeViT-S uses fixed author widths; remove width overrides')
        self.in_channels = in_channels
        self.temporal_channels = 6 + int(in_channels == 13)
        self.model_variant = 'ChangeViT-S'
        self.initialization = 'scratch'
        self.network = Trainer(model_type='small', in_chans=self.temporal_channels)
        # The author's detail_capture() calls conv1/bn1/relu/layer1/2/3 only.
        # Remove unused classification parameters, preserving the active graph.
        self.network.encoder.resnet.layer4 = nn.Identity()
        self.network.encoder.resnet.fc = nn.Identity()
        self.network.encoder.resnet.avgpool = nn.Identity()
        # The author ViT exposes a masked-pretraining token. Change detection
        # never supplies masks, so retain it as a frozen compatibility parameter.
        self.network.encoder.vit.mask_token.requires_grad_(False)

    def temporal_inputs(self, image):
        before, after = image[:, :6], image[:, 6:12]
        if self.in_channels == 13:
            prior = image[:, 12:13]
            before, after = torch.cat((before, prior), 1), torch.cat((after, prior), 1)
        return before, after

    def forward(self, image):
        validate_input(image, self.in_channels)
        height, width = image.shape[-2:]
        # 256x256 training tiles need no padding. General image sizes are padded
        # to the common ViT/decoder grid, then cropped back after prediction.
        target_h = max(32, ((height + 15) // 16) * 16)
        target_w = max(32, ((width + 15) // 16) * 16)
        if (height, width) != (target_h, target_w):
            image = F.pad(image, (0, target_w-width, 0, target_h-height), mode='replicate')
        before, after = self.temporal_inputs(image)
        return self.network(before, after, return_logits=True)[..., :height, :width]


__all__ = ['ChangeViT']
