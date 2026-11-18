"""Published DMLCDNet, with a registered auxiliary fusion projection bug fix."""

from torch import nn
from torch.nn import functional as F

from compare.common import validate_channels, validate_input


class DMLCDNetBaseline(nn.Module):
    """Use the authors' actual Mamba blocks; CUDA and mamba_ssm are required."""

    requires_cuda = True

    def __init__(self, in_channels=13, base_channels=32):
        super().__init__()
        validate_channels(in_channels)
        self.in_channels = in_channels
        try:
            from third_party.dmlcdnet.dmlcdnet import DMLCDNet
        except ImportError as error:
            raise RuntimeError(
                "DMLCDNet requires the official mamba_ssm CUDA extension. "
                "Use a Python environment containing the matching compiled extension; "
                "see compare/METHOD_REFERENCES.md."
            ) from error
        # The shared factory base_channels argument does not alter published widths.
        auxiliary_channels = [1] if in_channels == 13 else None
        self.network = DMLCDNet(fixed_in_channels=6, dynamic_in_channels=auxiliary_channels)

    def forward(self, image):
        validate_input(image, self.in_channels)
        if image.device.type != "cuda":
            raise RuntimeError("DMLCDNet uses real Mamba selective_scan CUDA kernels; move inputs/model to CUDA")
        height, width = image.shape[-2:]
        target_h = max(32, ((height + 7) // 8) * 8)
        target_w = max(32, ((width + 7) // 8) * 8)
        padding = (0, target_w - width, 0, target_h - height)
        if padding[1] or padding[3]:
            image = F.pad(image, padding, mode="replicate")
        before, after = image[:, :6], image[:, 6:12]
        auxiliary = [image[:, 12:13]] if self.in_channels == 13 else None
        logits = self.network(before, after, auxiliary)
        # sigmoid(logit_1 - logit_0) == softmax(two_logits)[:, 1].
        return (logits[:, 1:2] - logits[:, 0:1])[..., :height, :width]
