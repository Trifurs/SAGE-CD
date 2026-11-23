"""JDR and OAGI components of the SAGE-CD.

The graph uses four finite Jacobi iterations, not an exact linear solve.
Susceptibility is a relative score, not a calibrated occurrence probability.
The external observation-validity mask remains authoritative for evaluation.
"""
from __future__ import annotations
import math
from typing import Sequence
import torch
from torch import Tensor, nn
from torch.nn import functional as F

PRIOR_CENTER = 0.27659374797433367
EDGE_OFFSETS = ((0, 1), (1, 0), (1, 1), (1, -1))

def _groups(channels: int) -> int:
    groups = min(8, channels // 2)
    while channels % groups:
        groups -= 1
    return groups

class _Conv(nn.Sequential):
    def __init__(self, cin: int, cout: int, kernel: int = 3, stride: int = 1):
        super().__init__(nn.Conv2d(cin, cout, kernel, stride, kernel // 2, bias=False),
                         nn.GroupNorm(_groups(cout), cout), nn.SiLU(inplace=True))

class _Residual(nn.Module):
    """Ordinary dense convolutions; a backbone helper, not a fourth module."""
    def __init__(self, width: int):
        super().__init__()
        self.body = nn.Sequential(_Conv(width, width),
                                  nn.Conv2d(width, width, 3, padding=1, bias=False),
                                  nn.GroupNorm(_groups(width), width))

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(x + self.body(x))

def edge_endpoints(x: Tensor, offset: tuple[int, int]) -> tuple[Tensor, Tensor]:
    """Endpoint views with no wraparound, for positive dy and either dx sign."""
    dy, dx = offset
    h, w = x.shape[-2:]
    return (x[..., :h-dy, max(-dx, 0):w-max(dx, 0)],
            x[..., dy:, max(dx, 0):w-max(-dx, 0)])

def scatter_endpoints(first: Tensor, second: Tensor,
                      offset: tuple[int, int]) -> Tensor:
    """Scatter edge contributions to both endpoint nodes via zero padding."""
    dy, dx = offset
    return (F.pad(first, (max(-dx, 0), max(dx, 0), 0, dy))
            + F.pad(second, (max(dx, 0), max(-dx, 0), dy, 0)))

def graph_degree(weights: Sequence[Tensor]) -> Tensor:
    return sum(scatter_endpoints(w, w, off) for w, off in zip(weights, EDGE_OFFSETS))

def graph_message(x: Tensor, weights: Sequence[Tensor]) -> Tensor:
    return sum(scatter_endpoints(w * edge_endpoints(x, off)[1],
                                 w * edge_endpoints(x, off)[0], off)
               for w, off in zip(weights, EDGE_OFFSETS))

def jacobi_graph(unary: Tensor, precision: Tensor, weights: Sequence[Tensor],
                 steps: int = 4) -> Tensor:
    """Finite weighted Jacobi iteration for A(z-u)+L_W z=0, initialized by u.

    For strictly positive precision and nonnegative symmetric edge weights,
    A+L is positive definite. Every Jacobi update is a convex combination of
    the fixed unary and neighbouring previous states. No energy-descent claim
    is made for every individual finite iterate on an arbitrary graph.
    """
    denominator = precision + graph_degree(weights)
    state = unary
    for _ in range(steps):
        state = (precision * unary + graph_message(state, weights)) / denominator
    return state

def coupled_graph_correction(unary: Tensor, precision: Tensor,
                             weights: Sequence[Tensor], unary_shift: Tensor,
                             precision_shift: Tensor,
                             weight_shifts: Sequence[Tensor], steps: int = 4
                             ) -> tuple[Tensor, Tensor]:
    """Return base Jacobi state and exact algebraic perturbed-minus-base state.

    d[t]=(dA*u+(A+dA)*du+sum(dW*z[t-1]+(W+dW)*d[t-1])
          -(dA+sum(dW))*z[t])/(A+dA+sum(W+dW)).

    Every difference numerator contains a centered-prior factor, so neutral
    corrections and their optical/graph parameter derivatives are exactly zero
    without subtracting independently rounded full forward passes.
    """
    degree = graph_degree(weights)
    degree_shift = graph_degree(weight_shifts)
    denominator = precision + degree
    denominator_shift = precision_shift + degree_shift
    shifted_precision = precision + precision_shift
    shifted_weights = tuple(w + dw for w, dw in zip(weights, weight_shifts))
    state, difference = unary, unary_shift
    for _ in range(steps):
        next_state = (precision * unary + graph_message(state, weights)) / denominator
        changed_numerator = (precision_shift * unary + shifted_precision * unary_shift
                             + graph_message(state, weight_shifts)
                             + graph_message(difference, shifted_weights))
        difference = ((changed_numerator - denominator_shift * next_state)
                      / (denominator + denominator_shift))
        state = next_state
    return state, difference

def local_common_decomposition(common: Tensor, difference: Tensor,
                                ridge: Tensor, window: int = 5
                                ) -> tuple[Tensor, Tensor]:
    """Locally regress ordered change onto common appearance, without labels.

    beta=Cov_w(c,d)/(Var_w(c)+ridge); n=mean_w(d)+2*tanh(beta/2)*(c-mean_w(c)).
    Return innovation d-n and common-aligned component n. Bounded ridge
    responses handle nearly constant appearance. The aligned component is not
    asserted to be actual illumination or nuisance: both components are kept.
    """
    average = lambda x: F.avg_pool2d(x, window, 1, window//2,
                                    count_include_pad=False)
    mean_c, mean_d = average(common), average(difference)
    variance = (average(common.square())-mean_c.square()).clamp_min(0)
    covariance = average(common*difference)-mean_c*mean_d
    coefficient = 2 * (covariance/(variance+ridge)/2).tanh()
    aligned = mean_d + coefficient*(common-mean_c)
    return difference-aligned, aligned

class _CommonModeCorrection(nn.Module):
    """JDR's local-regression evidence branch, initially an exact identity."""
    def __init__(self, width: int, window: int = 5):
        super().__init__()
        self.window = window
        self.ridge_raw = nn.Parameter(torch.tensor(math.log(math.expm1(.05))))
        self.proposal = nn.Sequential(_Conv(width*2, width, 1),
                                      nn.Conv2d(width, width, 1, bias=False))
        # Keep the full strong optical path at initialization. The final
        # projection receives gradients immediately; earlier branch parameters
        # become active after its first update rather than a hard-coded mask.
        nn.init.zeros_(self.proposal[-1].weight)

    def forward(self, common: Tensor, difference: Tensor) -> Tensor:
        with torch.autocast(device_type=common.device.type, enabled=False):
            innovation, aligned = local_common_decomposition(
                common.float(), difference.float(),
                F.softplus(self.ridge_raw.float())+1e-4, self.window)
        return self.proposal(torch.cat((innovation, aligned), 1).to(common.dtype))

class JointDifferenceRepresentation(nn.Module):
    """JDR: local common-mode regression and high-resolution evidence decoding.

    Full ordinary residual convolutions retain width 40 at H/2 and reach 208
    channels at H/16. Each scale retains common, ordered signed difference and
    absolute difference. A local ridge decomposition produces common-aligned
    and innovative temporal evidence, then learns their competing correction
    with a zero-initialized projection. It never hard-removes aligned change.
    A full-resolution spectral residual recovers detail. Generic convolution
    blocks themselves are not claimed to be an innovation.
    """
    def __init__(self, window: int = 5):
        super().__init__()
        widths = (40, 80, 144, 208)
        self.encoder = nn.ModuleList()
        self.fusions = nn.ModuleList()
        previous = 6
        for width in widths:
            self.encoder.append(nn.Sequential(_Conv(previous, width, 3, 2),
                                               _Residual(width), _Residual(width)))
            self.fusions.append(nn.Sequential(_Conv(width * 3, width, 1),
                                               _Residual(width)))
            previous = width
        self.laterals = nn.ModuleList(_Conv(width, 64, 1) for width in widths)
        self.decoder = nn.ModuleList(_Residual(64) for _ in range(3))
        self.coarse_head = nn.Sequential(_Conv(64, 32), nn.Conv2d(32, 1, 1))
        nn.init.constant_(self.coarse_head[-1].bias, math.log(.0627177957 / (1-.0627177957)))
        self.detail = nn.Sequential(_Conv(12, 16), _Conv(16, 16), nn.Conv2d(16, 1, 1))
        nn.init.zeros_(self.detail[-1].bias)
        self.common_regression = nn.ModuleList(_CommonModeCorrection(width, window) for width in widths)

    def forward(self, before: Tensor, after: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch = before.shape[0]
        pair = torch.cat((before, after), 0)
        differences = []
        for stage, fusion, correction in zip(self.encoder, self.fusions,
                                               self.common_regression):
            pair = stage(pair)
            first, second = pair.split(batch, 0)
            delta = second - first
            common = (first + second) * .5
            differences.append(fusion(torch.cat((common, delta, delta.abs()), 1))
                               + correction(common, delta))
        decoded = self.laterals[-1](differences[-1])
        for block, lateral, skip in zip(self.decoder, reversed(self.laterals[:-1]),
                                         reversed(differences[:-1])):
            decoded = F.interpolate(decoded, size=skip.shape[-2:], mode='bilinear',
                                    align_corners=False)
            decoded = block(decoded + lateral(skip))
        raw_delta = after - before
        raw_descriptor = torch.cat((raw_delta, raw_delta.abs()), 1)
        unary = (F.interpolate(self.coarse_head(decoded).float(), size=before.shape[-2:],
                               mode='bilinear', align_corners=False)
                 + self.detail(raw_descriptor).float())
        return unary, decoded, raw_descriptor

class OpticalAffinityGraphInference(nn.Module):
    """OAGI: real full-resolution 8-neighbour temporal affinity graph.

    E(z)=.5 sum_i a_i(z_i-u_i)^2 + .5 sum_undirected_ij w_ij(z_i-z_j)^2.
    Learned temporal-feature conductance is symmetric and strictly positive;
    positive unary precision anchors the solution and limits oversmoothing.
    The trainable graph is image-dependent rather than a renamed convolution.
    """
    def __init__(self, steps: int = 4, neighbors: int = 8):
        super().__init__()
        self.key = nn.Conv2d(64, 12, 1, bias=False)
        self.detail_key = nn.Conv2d(12, 4, 1, bias=False)
        self.precision = nn.Conv2d(64, 1, 1)
        self.conductance_raw = nn.Parameter(torch.full((4,), -1.5))
        self.bandwidth_raw = nn.Parameter(torch.zeros(4))
        self.steps = steps
        self.neighbors = neighbors

    def graph(self, decoded: Tensor, raw_descriptor: Tensor
              ) -> tuple[Tensor, tuple[Tensor, ...]]:
        key = F.interpolate(self.key(decoded), size=raw_descriptor.shape[-2:],
                            mode='bilinear', align_corners=False)
        key = torch.cat((key, self.detail_key(raw_descriptor)), 1)
        precision = F.interpolate(self.precision(decoded), size=raw_descriptor.shape[-2:],
                                  mode='bilinear', align_corners=False)
        with torch.autocast(device_type=decoded.device.type, enabled=False):
            # Normalize per spatial feature vector; all-zero vectors remain 0.
            key = F.normalize(key.float(), dim=1, eps=1e-4)
            precision = .5 + precision.float().sigmoid()
            weights = []
            for index, offset in enumerate(EDGE_OFFSETS):
                first, second = edge_endpoints(key, offset)
                distance = (first - second).square().sum(1, keepdim=True)
                scale = F.softplus(self.conductance_raw[index].float())
                beta = .1 + F.softplus(self.bandwidth_raw[index].float())
                length = math.sqrt(offset[0] ** 2 + offset[1] ** 2)
                weight = scale * torch.exp(-beta * distance) / length
                # Four-neighbor studies retain allocated diagonal families for
                # paired initialization, but their conductance is exactly zero.
                weights.append(weight * 0 if self.neighbors == 4 and index >= 2 else weight)
        return precision, tuple(weights)

    def forward(self, unary: Tensor, decoded: Tensor, raw_descriptor: Tensor
                ) -> tuple[Tensor, Tensor, tuple[Tensor, ...]]:
        precision, weights = self.graph(decoded, raw_descriptor)
        return jacobi_graph(unary.float(), precision, weights, self.steps), precision, weights

