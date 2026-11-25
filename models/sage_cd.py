"""SAGE-CD: susceptibility-adaptive graph energy change detection.

State-dict prefixes are deliberately stable: ``napm`` is the historical
checkpoint key for the final LRBP module. No obsolete model is implemented.
"""
from __future__ import annotations
import math
from typing import Dict, Sequence
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .components import (PRIOR_CENTER, EDGE_OFFSETS, _Conv,
    JointDifferenceRepresentation, OpticalAffinityGraphInference,
    coupled_graph_correction, edge_endpoints)

SAGE_CD_DELETION_MODEL_NAMES = (
    'sage_cd_delete_jdr', 'sage_cd_delete_oagi', 'sage_cd_delete_lrbp',
)
SAGE_CD_MODEL_NAMES = ('sage_cd',) + SAGE_CD_DELETION_MODEL_NAMES
# Config aliases are accepted only for existing checkpoints; they do not
# select a different architecture or a historical model implementation.
LEGACY_MODEL_NAME_MAP = {
    'terrain_graph_local_rbf': 'sage_cd',
    'terrain_local_rbf_delete_jdr': 'sage_cd_delete_jdr',
    'terrain_local_rbf_delete_oagi': 'sage_cd_delete_oagi',
    'terrain_local_rbf_delete_lrbp': 'sage_cd_delete_lrbp',
}
LOCAL_RBF_DELETION_MODEL_NAMES = tuple(list(LEGACY_MODEL_NAME_MAP)[1:])
LOCAL_RBF_MODEL_NAMES = tuple(LEGACY_MODEL_NAME_MAP)
RBF_CENTERS = tuple(index / 7 for index in range(8))
RBF_BANDWIDTH = .15
LOCAL_BASIS_COUNT = 8
STUDY_OPTION_DEFAULTS = {
    'enable_jdr': True, 'enable_oagi': True, 'enable_lrbp': True,
    'jdr_window': 5, 'graph_steps': 4, 'graph_neighbors': 8,
    'lrbp_basis_count': 8, 'lrbp_bandwidth': .15,
}


def canonical_study_options(options: dict) -> dict:
    """Validate explicit study settings and remove baseline-equivalent defaults.

    This bounded interface is only for the declared module-factorial and
    one-factor sensitivity studies. It cannot modify the frozen baseline.
    """
    if not isinstance(options, dict) or set(options) - set(STUDY_OPTION_DEFAULTS):
        raise ValueError('study_options must contain only declared SAGE-CD study settings')
    effective = dict(STUDY_OPTION_DEFAULTS, **options)
    for key in ('enable_jdr', 'enable_oagi', 'enable_lrbp'):
        if type(effective[key]) is not bool:
            raise ValueError('study_options.' + key + ' must be boolean')
    for key, allowed in (
            ('jdr_window', (3, 5, 7)), ('graph_steps', (0, 1, 2, 3, 4, 8)),
            ('graph_neighbors', (4, 8)), ('lrbp_basis_count', (4, 8, 12))):
        if type(effective[key]) is not int or effective[key] not in allowed:
            raise ValueError('Unsupported study_options.' + key)
    bandwidth = effective['lrbp_bandwidth']
    if type(bandwidth) not in (int, float) or bandwidth not in (.1, .15, .25):
        raise ValueError('Unsupported study_options.lrbp_bandwidth')
    effective['lrbp_bandwidth'] = float(bandwidth)
    dependent = {'enable_jdr': ('jdr_window',),
                 'enable_oagi': ('graph_steps', 'graph_neighbors'),
                 'enable_lrbp': ('lrbp_basis_count', 'lrbp_bandwidth')}
    for enabled, settings in dependent.items():
        if not effective[enabled] and any(effective[key] != STUDY_OPTION_DEFAULTS[key] for key in settings):
            raise ValueError('Nondefault study settings require the corresponding module: ' + enabled)
    return {key: effective[key] for key in STUDY_OPTION_DEFAULTS
            if effective[key] != STUDY_OPTION_DEFAULTS[key]}


def _advance_checkpoint_constructor_rng() -> None:
    """Preserve frozen-run initialization without constructing an old model.

    Existing paired runs consumed these three draws between OAGI and LRBP.
    They are transient initialization buffers only: no obsolete module, state
    key or parameter is retained. This also preserves the caller's next RNG
    draw, important when reproducing an existing training seed.
    """
    nn.init.kaiming_uniform_(torch.empty(32, 64, 1, 1), a=math.sqrt(5))
    nn.init.kaiming_uniform_(torch.empty(18, 32, 1, 1), a=math.sqrt(5))
    nn.init.uniform_(torch.empty(18), -1 / math.sqrt(32), 1 / math.sqrt(32))

def local_rbf_prior_basis(offset: Tensor, present: Tensor, basis_count: int = LOCAL_BASIS_COUNT,
                          bandwidth: float = RBF_BANDWIDTH) -> Tensor:
    """Return pointwise phi_j(P)-phi_j(c) fields, eight by default, in FP32.

    A constant P different from c remains meaningful. No pixel statistics,
    labels or learned prior calibration enter these fields. Missing positions
    contribute exact zeros; valid P=0 remains an actual low-score observation.
    """
    if offset.ndim != 4 or offset.shape[1] != 1 or present.shape != offset.shape:
        raise ValueError('Expected aligned Bx1xHxW prior offset and presence mask')
    with torch.autocast(device_type=offset.device.type, enabled=False):
        mask = present.bool()
        value = torch.where(mask, offset.float(), torch.zeros_like(offset, dtype=torch.float32))
        center = value.new_tensor(PRIOR_CENTER)
        centers = (RBF_CENTERS if basis_count == LOCAL_BASIS_COUNT else
                   tuple(index / (basis_count - 1) for index in range(basis_count)))
        centers = value.new_tensor(centers).view(1, basis_count, 1, 1)
        prior = value + center
        response = torch.exp(-.5 * ((prior - centers) / bandwidth).square())
        anchor = torch.exp(-.5 * ((center - centers) / bandwidth).square())
        return (response - anchor) * mask

class LocalRiskBasisPotentials(nn.Module):
    """Route local bases to six bounded potentials; default head is 64->32->48.

    The routes are unary, precision and four symmetric edge families. The
    basis sum is divided by its count (eight by default), matching the convention
    rather than silently increasing its modulation amplitude.
    """
    def __init__(self, steps: int = 4, basis_count: int = LOCAL_BASIS_COUNT,
                 bandwidth: float = RBF_BANDWIDTH):
        super().__init__()
        self.basis_count = basis_count
        self.bandwidth = bandwidth
        self.coefficients = nn.Sequential(
            _Conv(64, 32, 1), nn.Conv2d(32, 6 * basis_count, 1),
        )
        # Small optical-conditioned coefficients preserve the frozen model's
        # initial modulation scale.
        nn.init.normal_(self.coefficients[-1].weight, mean=0., std=.01)
        nn.init.zeros_(self.coefficients[-1].bias)
        self.unary_strength_raw = nn.Parameter(torch.tensor(-.5))
        self.steps = steps
        self.last_diagnostics: Dict[str, Tensor] = {}

    def potential_fields(self, unary: Tensor, decoded: Tensor, offset: Tensor,
                         present: Tensor) -> tuple[Tensor, Tensor]:
        coefficients = F.interpolate(self.coefficients(decoded), size=unary.shape[-2:],
                                     mode='bilinear', align_corners=False)
        with torch.autocast(device_type=unary.device.type, enabled=False):
            basis = local_rbf_prior_basis(offset, present, self.basis_count, self.bandwidth)
            coefficient = coefficients.float().reshape(
                unary.shape[0], 6, self.basis_count, *unary.shape[-2:])
            potential = (coefficient * basis[:, None]).sum(2) / self.basis_count
        return basis, potential

    def forward(self, unary: Tensor, decoded: Tensor, precision: Tensor,
                weights: Sequence[Tensor], offset: Tensor, present: Tensor
                ) -> tuple[Tensor, Tensor]:
        basis, potential = self.potential_fields(unary, decoded, offset, present)
        with torch.autocast(device_type=unary.device.type, enabled=False):
            strength = 2 * self.unary_strength_raw.float().sigmoid()
            unary_shift = strength * potential[:, :1].tanh()
            precision_shift = .5 * precision * potential[:, 1:2].tanh()
            weight_shifts = []
            for index, (weight, off) in enumerate(zip(weights, EDGE_OFFSETS)):
                first, second = edge_endpoints(potential[:, index + 2:index + 3], off)
                weight_shifts.append(.75 * weight * ((first + second) * .5).tanh())
            base, correction = coupled_graph_correction(
                unary.float(), precision, weights, unary_shift, precision_shift,
                weight_shifts, self.steps)
            self.last_diagnostics = {
                'prior_local_rbf_basis_abs_mean': basis.detach().abs().mean(),
                'prior_local_potential_abs_mean': potential.detach().abs().mean(),
                'prior_residual_abs_mean': correction.detach().abs().mean(),
                'prior_gate_mean': strength.detach(),
                'prior_basis_abs_mean': basis.detach().abs().mean(),
                'prior_unary_shift_abs_mean': unary_shift.detach().abs().mean(),
                'prior_precision_shift_abs_mean': precision_shift.detach().abs().mean(),
                'prior_edge_shift_abs_mean': torch.stack([w.detach().abs().mean() for w in weight_shifts]).mean(),
                'graph_precision_mean': precision.detach().mean(),
                'graph_conductance_mean': torch.stack([w.detach().mean() for w in weights]).mean(),
                'graph_optical_change_abs_mean': (base - unary).detach().abs().mean(),
            }
        return base, correction

class SAGECD(nn.Module):
    """Final three-module detector; B x {12,13} x H x W -> B x 1 x H x W."""
    core_modules = ('JDR', 'OAGI', 'LRBP')
    core_module_names = core_modules

    def __init__(self, in_channels: int = 13):
        super().__init__()
        if type(in_channels) is not int or in_channels not in (12, 13):
            raise ValueError('SAGE-CD requires 12 or 13 channels')
        self.in_channels = in_channels
        self.jdr = JointDifferenceRepresentation()
        self.oagi = OpticalAffinityGraphInference()
        _advance_checkpoint_constructor_rng()
        self.napm = LocalRiskBasisPotentials(self.oagi.steps)
        self.last_prior_diagnostics: Dict[str, Tensor] = {}
        self.ablation_metadata = {
            'name': 'sage_cd', 'display_name': 'SAGE-CD',
            'expanded_name': ('Susceptibility-Adaptive Graph Energy Network '
                              'for Landslide Change Detection'),
            'legacy_config_aliases': ['terrain_graph_local_rbf'],
            'core_modules': list(self.core_modules),
            'kind': 'local_nonmonotonic_risk_basis_potentials',
            'local_basis_count': LOCAL_BASIS_COUNT,
            'rbf_centers': list(RBF_CENTERS), 'rbf_bandwidth': RBF_BANDWIDTH,
            'basis_normalization': 'sum divided by eight',
            'neutral_anchor': PRIOR_CENTER,
            'allocated_parameter_count': sum(p.numel() for p in self.parameters()),
            'unchanged_original_optical_initialization': True,
            'limitations': [
                'Relative susceptibility is not a calibrated occurrence probability.',
                'Optical presence is only an absence hint; stored valid masks control loss/evaluation.',
                'Finite four-step graph updates are retained, not an exact energy solve.',
            ],
        }

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] not in (12, 13):
            raise ValueError('Expected BCHW with 12 or 13 channels')
        if min(x.shape[0], *x.shape[-2:]) < 1:
            raise ValueError('Batch and spatial dimensions must be positive')
        original = x.shape[-2:]
        padded = tuple(max(32, ((n+15)//16)*16) for n in original)
        if padded != original:
            x = F.pad(x, (0, padded[1]-original[1], 0, padded[0]-original[0]))
        with torch.autocast(device_type=x.device.type, enabled=False):
            present = x[:, :12].detach().float().abs().sum(1, keepdim=True) > 0
            center = x.new_full((), PRIOR_CENTER).float()
            prior = x[:, 12:13].float() if x.shape[1] == 13 else present.float() * center
            offset = (prior-center) * present
        unary, decoded, descriptor = self.jdr(x[:, :6], x[:, 6:12])
        precision, weights = self.oagi.graph(decoded, descriptor)
        base, correction = self.napm(unary, decoded, precision, weights, offset, present)
        self.last_prior_diagnostics = dict(self.napm.last_diagnostics)
        return (base + correction)[..., :original[0], :original[1]]

# Import compatibility for existing integrations; this is the same class,
# not a second or deprecated model implementation.
TerrainGraphLocalRBF = SAGECD
