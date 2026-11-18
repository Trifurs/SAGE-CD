import torch
import torch.nn as nn

from .encoder import Encoder
from .decoder import Decoder

from .utils import weight_init


class Trainer(nn.Module):
    def __init__(self, model_type='small', in_chans=3):
        super().__init__()
        if model_type == 'tiny':
            embed_dim = 192
        elif model_type == 'small':
            embed_dim = 384
        else:
            assert False, r'Trainer: check the vit model type'

        self.encoder = Encoder(model_type, in_chans=in_chans)

        self.decoder = Decoder(in_dim=[64, 128, 256, embed_dim])
        weight_init(self.decoder)
        
    def forward(self, x, y, return_logits=False):
        fx, fy = self.encoder(x, y)
        pred = self.decoder(fx, fy, return_logits=return_logits)

        return pred
        