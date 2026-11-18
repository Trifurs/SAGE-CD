"""BIT author implementation: ResNet18-S4, four tokens, encoder1/decoder8."""
import torch
from torch import nn
from torch.nn import functional as F

from third_party.bit_cd.networks import BASE_Transformer, init_weights
from ..common import validate_channels, validate_input


class BIT(nn.Module):
    def __init__(self, in_channels=13):
        super().__init__()
        validate_channels(in_channels)
        self.in_channels = in_channels
        channels = 7 if in_channels == 13 else 6
        self.network = BASE_Transformer(
            input_nc=channels, output_nc=2, token_len=4, resnet_stages_num=4,
            with_pos='learned', enc_depth=1, dec_depth=8, decoder_dim_head=8,
        )
        # The upstream input_nc option is not wired to its RGB conv1.
        self.network.resnet.conv1 = nn.Conv2d(channels, 64, 7, stride=2, padding=3, bias=False)
        # S4 never calls layer4 or the ImageNet classifier. Remove unused weights
        # without changing the active forward graph or any remaining parameters.
        self.network.resnet.layer4 = nn.Identity()
        self.network.resnet.fc = nn.Identity()
        self.network.resnet.avgpool = nn.Identity()
        # Match the author's define_G initialization, with no ImageNet download.
        init_weights(self.network, init_type='normal', init_gain=0.02)

    def forward(self, x):
        validate_input(x, self.in_channels)
        height, width = x.shape[-2:]
        x = F.pad(x, (0, (-width) % 16, 0, (-height) % 16), mode='replicate')
        before, after = x[:, :6], x[:, 6:12]
        if self.in_channels == 13:
            before = torch.cat((before, x[:, 12:13]), dim=1)
            after = torch.cat((after, x[:, 12:13]), dim=1)
        logits = self.network(before, after)
        # sigmoid(z1-z0) == softmax([z0,z1])[:,1], preserving the binary head.
        return (logits[:, 1:2] - logits[:, 0:1])[:, :, :height, :width]
