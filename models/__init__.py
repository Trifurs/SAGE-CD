"""SAGE-CD and its three canonical structural module deletions.

Full name: Susceptibility-Adaptive Graph Energy Network for Landslide Change
Detection. Historical config/import aliases load exactly the same model and
weights; no historical architecture is included.
"""
from .sage_cd import (
    SAGECD, TerrainGraphLocalRBF, LocalRiskBasisPotentials,
    SAGE_CD_MODEL_NAMES, SAGE_CD_DELETION_MODEL_NAMES, LEGACY_MODEL_NAME_MAP,
    LOCAL_RBF_MODEL_NAMES, LOCAL_RBF_DELETION_MODEL_NAMES, LOCAL_BASIS_COUNT,
    RBF_CENTERS, RBF_BANDWIDTH, local_rbf_prior_basis,
)
from .ablations import SAGECDDeletion, TerrainLocalRBFDeletion
from .components import PRIOR_CENTER
from .inference import FastSAGECDInference, FastTerrainGraphInference


def build_model(name: str = 'sage_cd', in_channels: int = 13):
    """Construct SAGE-CD or a declared deletion; accept old checkpoint names."""
    canonical_name = LEGACY_MODEL_NAME_MAP.get(name, name)
    if canonical_name == 'sage_cd':
        return SAGECD(in_channels)
    if canonical_name in SAGE_CD_DELETION_MODEL_NAMES:
        return SAGECDDeletion(in_channels, canonical_name.rsplit('_', 1)[-1].upper())
    raise ValueError('Unknown final model: ' + str(name))


__all__ = [
    'build_model', 'SAGECD', 'SAGECDDeletion',
    'SAGE_CD_MODEL_NAMES', 'SAGE_CD_DELETION_MODEL_NAMES',
    'LocalRiskBasisPotentials', 'FastSAGECDInference', 'PRIOR_CENTER',
    'LOCAL_BASIS_COUNT', 'RBF_CENTERS', 'RBF_BANDWIDTH', 'local_rbf_prior_basis',
    'LEGACY_MODEL_NAME_MAP', 'TerrainGraphLocalRBF', 'TerrainLocalRBFDeletion',
    'FastTerrainGraphInference',
    'LOCAL_RBF_MODEL_NAMES', 'LOCAL_RBF_DELETION_MODEL_NAMES',
]
