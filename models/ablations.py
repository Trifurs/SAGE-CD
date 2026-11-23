"""Three structural deletions of SAGE-CD.

Deleting OAGI removes the graph and disables LRBP precision/edge routes.
For paired initialization, 1,320 allocated output-head parameters are retained
but structurally inactive; metadata reports both active and allocated counts.
"""
from __future__ import annotations
import torch
from torch import Tensor
from torch.nn import functional as F
from .components import PRIOR_CENTER, JointDifferenceRepresentation
from .sage_cd import (SAGECD, LocalRiskBasisPotentials, LOCAL_BASIS_COUNT,
                     STUDY_OPTION_DEFAULTS, canonical_study_options)

class _TemporalBackboneWithoutCommonRegression(JointDifferenceRepresentation):
    """Ordinary source temporal backbone, with the JDR-exclusive branch absent."""
    def forward(self, before: Tensor, after: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        batch = before.shape[0]
        pair = torch.cat((before, after), 0)
        differences = []
        for stage, fusion in zip(self.encoder, self.fusions):
            pair = stage(pair)
            first, second = pair.split(batch, 0)
            delta = second - first
            common = (first + second) * .5
            differences.append(fusion(torch.cat((common, delta, delta.abs()), 1)))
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

class _UnaryOnlyLocalRiskPotentials(LocalRiskBasisPotentials):
    """Dependent OAGI deletion leaves only LRBP's original unary route active."""
    def forward(self, unary: Tensor, decoded: Tensor, offset: Tensor,
                present: Tensor) -> tuple[Tensor, Tensor]:
        basis, potential = self.potential_fields(unary, decoded, offset, present)
        with torch.autocast(device_type=unary.device.type, enabled=False):
            strength = 2 * self.unary_strength_raw.float().sigmoid()
            correction = strength * potential[:, :1].tanh()
            zero = correction.detach().new_zeros(())
            self.last_diagnostics = {
                'prior_local_rbf_basis_abs_mean': basis.detach().abs().mean(),
                'prior_local_potential_abs_mean': potential.detach().abs().mean(),
                'prior_residual_abs_mean': correction.detach().abs().mean(),
                'prior_gate_mean': strength.detach(),
                'prior_basis_abs_mean': basis.detach().abs().mean(),
                'prior_unary_shift_abs_mean': correction.detach().abs().mean(),
                'prior_precision_shift_abs_mean': zero,
                'prior_edge_shift_abs_mean': zero,
                'graph_precision_mean': zero,
                'graph_conductance_mean': zero,
                'graph_optical_change_abs_mean': zero,
            }
        return unary.float(), correction

class SAGECDDeletion(SAGECD):
    """Canonical dependent deletions, constructed from the full LRBP model."""
    def __init__(self, in_channels: int = 13, deleted: str = 'LRBP'):
        if deleted not in ('JDR', 'OAGI', 'LRBP'):
            raise ValueError('deleted must be JDR, OAGI or LRBP')
        super().__init__(in_channels)
        full_count = sum(p.numel() for p in self.parameters())
        self.deleted_core_module = deleted
        self.core_modules = tuple(k for k in ('JDR', 'OAGI', 'LRBP') if k != deleted)
        self.core_module_names = self.core_modules
        if deleted == 'JDR':
            del self.jdr.common_regression
            self.jdr.__class__ = _TemporalBackboneWithoutCommonRegression
            prefixes = ['jdr.common_regression.']
        elif deleted == 'OAGI':
            del self.oagi
            self.napm.__class__ = _UnaryOnlyLocalRiskPotentials
            prefixes = ['oagi.']
        else:
            del self.napm
            prefixes = ['napm.']
        allocated = sum(p.numel() for p in self.parameters())
        inactive = 5 * LOCAL_BASIS_COUNT * 33 if deleted == 'OAGI' else 0
        self.ablation_metadata.update({
            'name': 'sage_cd_delete_' + deleted.lower(),
            'display_name': 'SAGE-CD w/o ' + deleted,
            'legacy_config_aliases': ['terrain_local_rbf_delete_' + deleted.lower()],
            'parent': 'sage_cd', 'kind': 'structural_deletion',
            'core_modules': list(self.core_modules), 'deleted_core_modules': [deleted],
            'removed_state_prefixes': prefixes,
            'same_constructor_rng_as_full': True,
            'retained_weights_identical_to_full': True,
            'removed_parameter_count': full_count - allocated,
            'allocated_parameter_count': allocated,
            'structurally_inactive_parameter_count': inactive,
            'structurally_active_parameter_count': allocated - inactive,
        })
        if deleted == 'JDR':
            self.ablation_metadata['limitations'].append(
                'Only JDR local common-regression branches are deleted; the ordinary temporal backbone is retained.')
        elif deleted == 'OAGI':
            self.ablation_metadata['inactive_parameter_slices'] = [
                {'name': 'napm.coefficients.1.weight', 'output_rows': [8, 48], 'count': 1280},
                {'name': 'napm.coefficients.1.bias', 'output_rows': [8, 48], 'count': 40},
            ]
            self.ablation_metadata['limitations'].append(
                'Dependent graph deletion retains 1320 allocated but inactive precision/edge output parameters for paired initialization.')
        else:
            self.ablation_metadata['limitations'].append(
                'The complete LRBP module is removed; this smaller optical model differs from a capacity-matched neutral intervention.')

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] not in (12, 13):
            raise ValueError('Expected BCHW with 12 or 13 channels')
        if min(x.shape[0], *x.shape[-2:]) < 1:
            raise ValueError('Batch and spatial dimensions must be positive')
        original = x.shape[-2:]
        padded = tuple(max(32, ((n + 15) // 16) * 16) for n in original)
        if padded != original:
            x = F.pad(x, (0, padded[1] - original[1], 0, padded[0] - original[0]))
        unary, decoded, descriptor = self.jdr(x[:, :6], x[:, 6:12])
        if self.deleted_core_module == 'LRBP':
            base, _, _ = self.oagi(unary, decoded, descriptor)
            self.last_prior_diagnostics = {'prior_residual_abs_mean': base.detach().new_zeros(())}
            return base[..., :original[0], :original[1]]
        with torch.autocast(device_type=x.device.type, enabled=False):
            present = x[:, :12].detach().float().abs().sum(1, keepdim=True) > 0
            center = x.new_full((), PRIOR_CENTER).float()
            prior = x[:, 12:13].float() if x.shape[1] == 13 else present.float() * center
            offset = (prior - center) * present
        if self.deleted_core_module == 'OAGI':
            base, correction = self.napm(unary, decoded, offset, present)
        else:
            precision, weights = self.oagi.graph(decoded, descriptor)
            base, correction = self.napm(unary, decoded, precision, weights, offset, present)
        self.last_prior_diagnostics = dict(self.napm.last_diagnostics)
        return (base + correction)[..., :original[0], :original[1]]


class SAGECDStudy(SAGECD):
    """Explicit opt-in factorial/sensitivity variants; no new baseline name.

    Construct the frozen baseline first, then apply declared interventions.
    Shared optical initialization remains paired even when the basis head has
    a different shape. Graph-dependent LRBP routes are disabled together with
    OAGI, not reinterpreted as independent mechanisms.
    """
    def __init__(self, in_channels: int = 13, study_options=None):
        compact = canonical_study_options(study_options or {})
        if not compact:
            raise ValueError('SAGECDStudy requires nondefault explicit study_options')
        effective = dict(STUDY_OPTION_DEFAULTS, **compact)
        super().__init__(in_channels)
        self.study_options = compact
        self.effective_study_options = effective
        for correction in self.jdr.common_regression:
            correction.window = effective['jdr_window']
        self.oagi.steps = effective['graph_steps']
        self.oagi.neighbors = effective['graph_neighbors']
        basis_count = effective['lrbp_basis_count']
        if basis_count != LOCAL_BASIS_COUNT:
            self.napm = LocalRiskBasisPotentials(effective['graph_steps'], basis_count,
                                               effective['lrbp_bandwidth'])
        else:
            self.napm.steps = effective['graph_steps']
            self.napm.bandwidth = effective['lrbp_bandwidth']
        prefixes = []
        if not effective['enable_jdr']:
            del self.jdr.common_regression
            self.jdr.__class__ = _TemporalBackboneWithoutCommonRegression
            prefixes.append('jdr.common_regression.')
        if not effective['enable_oagi']:
            del self.oagi
            self.napm.__class__ = _UnaryOnlyLocalRiskPotentials
            prefixes.append('oagi.')
        if not effective['enable_lrbp']:
            del self.napm
            prefixes.append('napm.')
        self.core_modules = tuple(name for name in ('JDR', 'OAGI', 'LRBP')
                                  if effective['enable_' + name.lower()])
        self.core_module_names = self.core_modules
        allocated = sum(parameter.numel() for parameter in self.parameters())
        inactive = 0
        inactive_slices = []
        graph_active = effective['enable_oagi'] and effective['graph_steps'] > 0
        if effective['enable_oagi']:
            if not graph_active:
                graph_count = sum(parameter.numel() for parameter in self.oagi.parameters())
                inactive += graph_count
                inactive_slices.append({'module': 'oagi', 'count': graph_count,
                                        'reason': 'Zero graph updates cannot affect the output'})
            elif effective['graph_neighbors'] == 4:
                inactive += 4
                inactive_slices.extend([
                    {'name': 'oagi.conductance_raw', 'indices': [2, 3], 'count': 2},
                    {'name': 'oagi.bandwidth_raw', 'indices': [2, 3], 'count': 2}])
        routes = []
        if effective['enable_lrbp']:
            routes = ['unary']
            first_inactive = basis_count
            if graph_active:
                routes += ['precision', 'horizontal_edge', 'vertical_edge']
                first_inactive = 4 * basis_count
                if effective['graph_neighbors'] == 8:
                    routes += ['diagonal_down_edge', 'diagonal_up_edge']
                    first_inactive = 6 * basis_count
            if first_inactive < 6 * basis_count:
                rows = 6 * basis_count - first_inactive
                inactive += rows * 33
                inactive_slices += [
                    {'name': 'napm.coefficients.1.weight',
                     'output_rows': [first_inactive, 6 * basis_count], 'count': rows * 32},
                    {'name': 'napm.coefficients.1.bias',
                     'output_rows': [first_inactive, 6 * basis_count], 'count': rows}]
        self.ablation_metadata.update({
            'name': 'sage_cd', 'display_name': 'SAGE-CD study', 'kind': 'opt_in_study',
            'legacy_config_aliases': [], 'study_options': compact,
            'effective_study_options': effective,
            'core_modules': list(self.core_modules),
            'deleted_core_modules': [name for name in ('JDR', 'OAGI', 'LRBP') if name not in self.core_modules],
            'removed_state_prefixes': prefixes, 'active_lrbp_routes': routes,
            'graph_inference_active': graph_active,
            'local_basis_count': basis_count,
            'rbf_centers': [index / (basis_count - 1) for index in range(basis_count)],
            'rbf_bandwidth': effective['lrbp_bandwidth'],
            'basis_normalization': 'sum divided by the declared basis count',
            'allocated_parameter_count': allocated,
            'structurally_inactive_parameter_count': inactive,
            'structurally_active_parameter_count': allocated - inactive,
            'inactive_parameter_slices': inactive_slices,
            'same_constructor_rng_as_full': basis_count == LOCAL_BASIS_COUNT,
            'unchanged_original_optical_initialization': True,
            'limitations': [
                'Explicit study variant, not the frozen baseline or a legacy checkpoint architecture.',
                'Deleting JDR removes only its local common-regression branch, retaining the temporal backbone.',
                'Removing OAGI disables graph-dependent LRBP precision and edge routes.',
                'Four-neighbor and zero-step settings retain structurally inactive allocated parameters.',
                'Finite graph updates are not an exact energy solve.',
                'Relative susceptibility is not a calibrated occurrence probability.',
            ],
        })

    def forward(self, x: Tensor) -> Tensor:
        if self.effective_study_options['enable_oagi'] and self.effective_study_options['enable_lrbp']:
            return super().forward(x)
        if x.ndim != 4 or x.shape[1] not in (12, 13):
            raise ValueError('Expected BCHW with 12 or 13 channels')
        if min(x.shape[0], *x.shape[-2:]) < 1:
            raise ValueError('Batch and spatial dimensions must be positive')
        original = x.shape[-2:]
        padded = tuple(max(32, ((n + 15) // 16) * 16) for n in original)
        if padded != original:
            x = F.pad(x, (0, padded[1] - original[1], 0, padded[0] - original[0]))
        unary, decoded, descriptor = self.jdr(x[:, :6], x[:, 6:12])
        if not self.effective_study_options['enable_lrbp']:
            output = self.oagi(unary, decoded, descriptor)[0] if hasattr(self, 'oagi') else unary
            self.last_prior_diagnostics = {'prior_residual_abs_mean': output.detach().new_zeros(())}
            return output[..., :original[0], :original[1]]
        with torch.autocast(device_type=x.device.type, enabled=False):
            present = x[:, :12].detach().float().abs().sum(1, keepdim=True) > 0
            center = x.new_full((), PRIOR_CENTER).float()
            prior = x[:, 12:13].float() if x.shape[1] == 13 else present.float() * center
            offset = (prior - center) * present
        base, correction = self.napm(unary, decoded, offset, present)
        self.last_prior_diagnostics = dict(self.napm.last_diagnostics)
        return (base + correction)[..., :original[0], :original[1]]


# Existing checkpoint-facing integrations may use this import alias.
TerrainLocalRBFDeletion = SAGECDDeletion
