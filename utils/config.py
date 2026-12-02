"""Configuration loading and reproducibility."""
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

from .paths import (PROJECT_ROOT, DEFAULT_DATA_ROOT, DEFAULT_OUTPUT_ROOT,
                    PORTABLE_DATA_ROOT, PORTABLE_OUTPUT_ROOT)

EXPERIMENT_CATALOG = 'experiments.json'
EXPERIMENT_GROUPS = ('compare', 'ablation', 'prior')


def _merge(base, extra):
    result = dict(base)
    for key, value in extra.items():
        result[key] = _merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else value
    return result


def _config_source(path):
    filename, separator, variant = str(path).partition('#')
    path = Path(path).expanduser().resolve()
    if path.is_file():
        return path, None
    if separator and Path(filename).name == EXPERIMENT_CATALOG:
        return Path(filename).expanduser().resolve(), variant
    if path.suffix == '.json' and path.parent.name in EXPERIMENT_GROUPS:
        catalog = path.parent.parent / EXPERIMENT_CATALOG
        if catalog.is_file():
            return catalog, f'{path.parent.name}/{path.stem}'
    return path, None


def _read_json_config(path):
    cfg = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(cfg, dict):
        raise ValueError(f'Configuration must be a JSON object: {path}')
    return cfg


def experiment_config_paths(directory, group):
    """Return experiment names and config selectors including local overrides."""
    directory = Path(directory)
    paths = {path.stem: path for path in (directory / group).glob('*.json')}
    catalog = directory / EXPERIMENT_CATALOG
    if catalog.is_file():
        for name in _read_json_config(catalog)['variants'][group]:
            paths.setdefault(name, Path(f'{catalog}#{group}/{name}'))
    return sorted(paths.items())


def _read_config(path, seen):
    path, variant = _config_source(path)
    identity = (path, variant)
    seen = set(seen)
    if identity in seen:
        raise ValueError('Circular configuration inheritance')
    seen.add(identity)
    cfg = _read_json_config(path)
    if variant is not None or (path.name == EXPERIMENT_CATALOG and 'variants' in cfg):
        group, _, name = (variant or '').partition('/')
        variants = cfg.pop('variants', {})
        group_entries = variants.get(group) if isinstance(variants, dict) else None
        entry = group_entries.get(name) if isinstance(group_entries, dict) else None
        if not isinstance(entry, dict):
            raise ValueError(f'Unknown experiment {variant!r} in {path}; select #group/name')
        cfg = _merge(cfg, entry)
    parent = cfg.pop('extends', None)
    if parent:
        if not isinstance(parent, str):
            raise ValueError('extends must be a configuration filename')
        cfg = _merge(_read_config(path.parent / parent, seen), cfg)
    return cfg


def load_config(path):
    cfg = _read_config(path, set())
    # All relative runtime paths are rooted at this project, regardless of CWD.
    # Private/environment defaults replace only the published placeholder paths.
    # Explicit custom locations, including saved run configs, remain untouched.
    for block, key in (('data', 'root'), ('data', 'split_dir')):
        value = cfg.get(block, {}).get(key)
        if value:
            location = (DEFAULT_DATA_ROOT if (block, key) == ('data', 'root')
                        and value == PORTABLE_DATA_ROOT else PROJECT_ROOT / Path(value).expanduser())
            cfg[block][key] = str(location.resolve())
    if cfg.get('output_root'):
        value = cfg['output_root']
        location = DEFAULT_OUTPUT_ROOT if value == PORTABLE_OUTPUT_ROOT else PROJECT_ROOT / Path(value).expanduser()
        cfg['output_root'] = str(location.resolve())
    if cfg.get('output_dir'):
        result_root = Path(cfg.get('output_root', PROJECT_ROOT))
        cfg['output_dir'] = str((result_root / Path(cfg['output_dir']).expanduser()).resolve())
    if isinstance(cfg.get('model', {}).get('name'), str):
        from .checkpoint import canonical_architecture
        cfg['model'] = canonical_architecture(cfg['model'])
    return cfg


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                         prefix='.' + path.name + '.', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def config_hash(cfg):
    return hashlib.sha256(json.dumps(cfg, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


def seed_everything(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(name='auto'):
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; use --device cpu')
    return device
