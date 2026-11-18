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
from .sage_cd import SAGECD, LocalRiskBasisPotentials, LOCAL_BASIS_COUNT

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


# Existing checkpoint-facing integrations may use this import alias.
TerrainLocalRBFDeletion = SAGECDDeletion
