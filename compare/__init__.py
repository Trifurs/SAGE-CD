"""Lazy registry for the eleven published comparison architectures.

Importing this package never imports optional CUDA/Mamba dependencies.
"""
from importlib import import_module

MODEL_NAMES = ("fc_ef", "fc_siam_conc", "fc_siam_diff", "snunet_cd", "bit",
               "ussfcnet", "cfnet", "changevit", "smow_net", "dmlcdnet", "cdmamba")
_CTORS = {
    "fc_ef": ("fc_siamese", "FCEarlyFusion", {}),
    "fc_siam_conc": ("fc_siamese", "FCSiamese", {"fusion": "conc"}),
    "fc_siam_diff": ("fc_siamese", "FCSiamese", {"fusion": "diff"}),
    "snunet_cd": ("snunet", "SNUNetCD", {}),
    "bit": ("bit", "BIT", {}),
    "ussfcnet": ("ussfcnet", "USSFCNetBaseline", {}),
    "cfnet": ("cfnet", "CFNetBaseline", {}),
    "changevit": ("changevit", "ChangeViT", {}),
    "smow_net": ("smow_net", "SMOWNet", {}),
    "dmlcdnet": ("dmlcdnet", "DMLCDNetBaseline", {}),
    "cdmamba": ("cdmamba", "CDMambaBaseline", {}),
}


def build_model(name, in_channels=13):
    """Build a fixed published architecture, with no pretrained downloads.

    See METHOD_REFERENCES.md for dataset/interface adaptations and license scope.
    DMLCDNet and CDMamba require the genuine compiled Mamba CUDA backend.
    """
    if not isinstance(name, str) or name not in _CTORS:
        raise ValueError(f"Unknown comparison model {name!r}; choose from {MODEL_NAMES}")
    module_name, class_name, kwargs = _CTORS[name]
    constructor = getattr(import_module(f".deep_learning.{module_name}", __name__), class_name)
    return constructor(in_channels=in_channels, **kwargs)


__all__ = ["MODEL_NAMES", "build_model"]
