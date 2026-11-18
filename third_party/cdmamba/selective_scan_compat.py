"""Vim's unprojected Mamba operator using the real official CUDA scan.

CDMamba's authors use ``mamba_inner_fn_no_out_proj`` from the Vim fork. That
symbol is absent from official mamba_ssm 2.3.1. Expanding its convolution and
linear projections leaves the state-space recurrence in selective_scan_cuda;
no directional, gating or cross-temporal branch is removed.

The real-valued formula follows official Mamba's mamba_inner_ref and its
non-fused Mamba.forward, copyright Tri Dao and Albert Gu (Apache-2.0).
"""

import torch.nn.functional as F
from einops import rearrange
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn


def mamba_inner_fn_no_out_proj(
    xz, conv1d_weight, conv1d_bias, x_proj_weight, delta_proj_weight,
    A, B=None, C=None, D=None, delta_bias=None, B_proj_bias=None,
    C_proj_bias=None, delta_softplus=True,
):
    if A.is_complex():
        raise ValueError("The published CDMamba configuration uses real-valued states")
    length = xz.shape[-1]
    rank = delta_proj_weight.shape[1]
    state = A.shape[-1]
    x, z = xz.chunk(2, dim=1)
    # Causal depthwise convolution + SiLU, matching the author's fused operator.
    x = F.silu(F.conv1d(x, conv1d_weight, conv1d_bias,
                       padding=conv1d_weight.shape[-1] - 1, groups=x.shape[1])[..., :length])
    projected = F.linear(rearrange(x, "b d l -> (b l) d"), x_proj_weight)
    delta = delta_proj_weight @ projected[:, :rank].t()
    delta = rearrange(delta, "d (b l) -> b d l", l=length)
    if B is None:
        B = projected[:, rank:rank + state]
        if B_proj_bias is not None:
            B = B + B_proj_bias.to(dtype=B.dtype)
        B = rearrange(B, "(b l) n -> b n l", l=length).contiguous()
    if C is None:
        C = projected[:, -state:]
        if C_proj_bias is not None:
            C = C + C_proj_bias.to(dtype=C.dtype)
        C = rearrange(C, "(b l) n -> b n l", l=length).contiguous()
    # This call executes the installed, ABI-matched selective_scan_cuda kernel.
    return selective_scan_fn(x, delta, A, B, C, D, z=z,
                             delta_bias=delta_bias, delta_softplus=delta_softplus)
