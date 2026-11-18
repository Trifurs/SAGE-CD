"""Author CDMamba (IEEE TGRS 2025), with its published AGLGF stage-2 recipe."""

import torch
from torch import nn
from torch.nn import functional as F

from compare.common import validate_channels, validate_input


class CDMambaBaseline(nn.Module):
    requires_cuda = True

    def __init__(self, in_channels=13):
        super().__init__()
        validate_channels(in_channels)
        self.in_channels = in_channels
        try:
            from third_party.cdmamba.models.CDMamba import CDMamba, L_GF, G_GF
        except ImportError as error:
            raise RuntimeError("CDMamba requires monai==1.3.0 and the real official mamba_ssm CUDA backend; "
                               "see docs/environment.md for compatible dependencies") from error
        self.network = CDMamba(
            spatial_dims=2, in_channels=6 + int(in_channels == 13), out_channels=2,
            init_filters=16, blocks_down=(1, 2, 2, 4), blocks_up=(1, 1, 1),
            norm=("GROUP", {"num_groups": 8}), mode="AGLGF", stage=2,
            conv_mode="orignal_dinner", local_query_model="orignal_dinner",
            up_mode="SRCM", up_conv_mode="deepwise", resdiual=False,
            diff_abs="later", mamba_act="relu",
        )
        # The author constructs all four fusion stages but stage=2 only calls
        # the first two. Drop both aliases of the dormant stages, preserving
        # every active operation and the seeded initialization of active weights.
        for prefix in ("l_gf", "g_gf", "ag"):
            for index in range(self.network.stage, 4):
                setattr(self.network, f"{prefix}{index + 1}", nn.Identity())
                getattr(self.network, prefix)[index] = nn.Identity()
        for module in self.network.modules():
            if isinstance(module, (L_GF, G_GF)) and not module.resdiual:
                module.register_parameter("skip_scale", None)

    def forward(self, image):
        validate_input(image, self.in_channels)
        if image.device.type != "cuda":
            raise RuntimeError("CDMamba requires genuine selective_scan_cuda kernels; move model and inputs to CUDA")
        height, width = image.shape[-2:]
        # The author recovers 2D local features with sqrt(sequence_length).
        # Dataset tiles are square 256x256. Pad other shapes to a square /8,
        # then crop, retaining that original local-feature implementation.
        side = max(16, ((max(height, width) + 7) // 8) * 8)
        if (height, width) != (side, side):
            image = F.pad(image, (0, side - width, 0, side - height), mode="replicate")
        before, after = image[:, :6], image[:, 6:12]
        if self.in_channels == 13:
            before = torch.cat((before, image[:, 12:13]), dim=1)
            after = torch.cat((after, image[:, 12:13]), dim=1)
        logits = self.network(before, after)
        return (logits[:, 1:2] - logits[:, 0:1])[..., :height, :width]
