"""Portable defaults with optional private machine paths, independent of CWD.

Only filesystem locations belong in ``local/runtime_paths.json``. Experiment
parameters remain in explicit experiment configs and checkpoint identities.
Environment variables override the private defaults, never an explicit config.
"""
import json
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PORTABLE_DATA_ROOT = 'data/dataset'
PORTABLE_OUTPUT_ROOT = 'outputs'
_PATH_DEFAULTS = {
    'data_root': (PORTABLE_DATA_ROOT, 'SAGE_CD_DATA_ROOT'),
    'output_root': (PORTABLE_OUTPUT_ROOT, 'SAGE_CD_OUTPUT_ROOT'),
    'checkpoint': ('weights/seed42.pt', 'SAGE_CD_CHECKPOINT'),
    'trust_manifest': ('weights/manifest.json', 'SAGE_CD_TRUST_MANIFEST'),
}


def resolve_runtime_paths(project_root=None, environ=None):
    """Read path-only private defaults without requiring data or weights.

    Relative locations in both the private file and the environment are rooted
    at the project. Unknown fields are rejected so this file cannot silently
    change training or evaluation mathematics.
    """
    root = Path(project_root or PROJECT_ROOT).resolve()
    environment = os.environ if environ is None else environ
    path = root / 'local/runtime_paths.json'
    private = json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}
    if not isinstance(private, dict) or set(private) - set(_PATH_DEFAULTS):
        raise ValueError('local/runtime_paths.json must contain only data_root, output_root, checkpoint and trust_manifest paths')
    result = {}
    for key, (default, variable) in _PATH_DEFAULTS.items():
        value = environment.get(variable) or private.get(key, default)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f'Runtime path {key} must be a nonempty string')
        result[key] = (root / Path(value).expanduser()).resolve()
    return result


RUNTIME_PATHS = resolve_runtime_paths()
DEFAULT_DATA_ROOT = RUNTIME_PATHS['data_root']
DEFAULT_OUTPUT_ROOT = RUNTIME_PATHS['output_root']
DEFAULT_CONFIG = PROJECT_ROOT / 'configs/default.json'
DEFAULT_CHECKPOINT = RUNTIME_PATHS['checkpoint']
DEFAULT_TRUST_MANIFEST = RUNTIME_PATHS['trust_manifest']
