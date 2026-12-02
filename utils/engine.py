"""Frozen common training math and strict new-engine/legacy inference contracts."""
import copy
import hashlib
import importlib.metadata
import itertools
import json
import math
import platform
import random
import time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from datasets import LandslideDataset
from losses import build_loss, validate_loss_config
from .paths import PROJECT_ROOT
from .config import resolve_device
from .checkpoint import (load_checkpoint, load_model_weights, canonical_architecture,
    save_native_checkpoint, validate_resume_checkpoint, capture_rng, restore_rng)
CHECKPOINT_VERSION = 1
SELECTION_THRESHOLD = .5

def objective_config(config):
    """Resolve the shared output objective, including every effective weight."""
    loss = config.get('loss')
    legacy_weight = config.get('training', {}).get('pos_weight', 1.0)
    weight = loss.get('pos_weight', legacy_weight) if isinstance(loss, dict) else legacy_weight
    return validate_loss_config(loss, pos_weight=weight)


def stable_hash(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def data_identity(config):
    """Verify actual core bytes, then bind normalization and split membership.

    Hashing only DATASET_HASHES.json does not detect a changed TIFF. This check
    deliberately runs once per entry point, with the returned signature reused
    when validating a resumed checkpoint.
    """
    from datasets.integrity import verify_dataset_snapshot

    data = copy.deepcopy(config["data"])
    data.setdefault('normalization', 'per_patch_minmax')
    root = Path(data["root"]).expanduser().resolve()
    data["root"] = str(root)
    split_dir = Path(data["split_dir"]).expanduser().resolve() if data.get("split_dir") else root / "splits/joint"
    data["split_dir"] = str(split_dir)
    snapshot = root / "DATASET_HASHES.json"
    split_hashes = {}
    if split_dir.exists():
        for path in sorted(split_dir.rglob("*")):
            if path.is_file():
                split_hashes[str(path.relative_to(split_dir))] = _file_hash(path)
    return {
        "data": data,
        "snapshot_sha256": _file_hash(snapshot) if snapshot.exists() else None,
        "verified_core": verify_dataset_snapshot(root),
        "split_files": split_hashes,
    }


def split_protocol(config):
    from datasets.integrity import audit_split

    root = Path(config["data"]["root"]).expanduser().resolve()
    configured = config["data"].get("split_dir")
    directory = Path(configured).expanduser().resolve() if configured else root / "splits/joint"
    audit = audit_split(root, directory,
                        require_disjoint_patches=config['data'].get('require_disjoint_patches', False))
    audit.pop('memberships', None)
    if audit['metadata'] is not None:
        return {"source": str(directory / "protocol.json"), **audit}
    if audit['disjoint_footprints_verified']:
        return {**audit, "name": "nonoverlapping_patch_split"}
    historical = directory == root / "splits/joint" or root / "splits/events" in directory.parents
    if historical:
        return {
            **audit, "name": "historical_patch_split",
            "limitation": ("Overlapping patches cross split boundaries; these scores do not establish spatial or event generalization."
                           if not audit['spatially_independent'] else
                           "Historical patch-level splits do not establish generalization to independent events."),
        }
    return {**audit, "name": "custom_split_without_protocol_metadata",
            "limitation": "Split independence has not been documented in protocol.json."}


def backend_identity(model_name):
    """Software versions that affect math; CUDA availability is not a dependency."""
    packages = ['torch', 'numpy', 'rasterio']
    if model_name == 'dmlcdnet':
        packages.extend(['mamba-ssm', 'causal-conv1d', 'einops', 'timm'])
    if model_name == 'cdmamba':
        packages.extend(['mamba-ssm', 'einops', 'monai'])
    if model_name in ('cfnet', 'smow_net'):
        packages.extend(['torchvision', 'pillow'])
    if model_name in ('changevit', 'smow_net'):
        packages.append('einops')
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    versions['python'] = platform.python_version()
    return versions


def execution_identity(device, amp, *, amp_dtype=None, grad_scaler_enabled=None):
    """Execution precision/device is checked for exact resume, not inference."""
    device = torch.device(device)
    dtype = (amp_dtype or torch.float16) if amp else torch.float32
    dtype_name = str(dtype).removeprefix('torch.')
    if dtype_name not in ('float32', 'float16', 'bfloat16') or (amp and dtype_name == 'float32'):
        raise ValueError('AMP execution must use float16 or bfloat16')
    if grad_scaler_enabled is None:
        grad_scaler_enabled = bool(amp and dtype_name == 'float16')
    if bool(grad_scaler_enabled) != bool(amp and dtype_name == 'float16'):
        raise ValueError('GradScaler is required only for float16 AMP')
    result = {'device_type': device.type, 'amp_enabled': bool(amp),
              'amp_dtype': dtype_name, 'grad_scaler_enabled': bool(grad_scaler_enabled),
              'torch': str(torch.__version__), 'cuda_build': str(torch.version.cuda) if torch.version.cuda is not None else None,
              'cudnn': torch.backends.cudnn.version(),
              'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
              'deterministic_warn_only': torch.is_deterministic_algorithms_warn_only_enabled(),
              'matmul_precision': torch.get_float32_matmul_precision(),
              'num_threads': torch.get_num_threads(),
              'num_interop_threads': torch.get_num_interop_threads(),
              'cudnn_deterministic': torch.backends.cudnn.deterministic,
              'cudnn_benchmark': torch.backends.cudnn.benchmark,
              'cuda_matmul_tf32': torch.backends.cuda.matmul.allow_tf32,
              'cudnn_tf32': torch.backends.cudnn.allow_tf32}
    if device.type == 'cuda':
        index = torch.cuda.current_device() if device.index is None else device.index
        result.update(device_index=index, cuda_device_count=torch.cuda.device_count(),
                      device_name=torch.cuda.get_device_name(index),
                      device_capability=list(torch.cuda.get_device_capability(index)))
    return result


def make_dataset(config, split, augment=False):
    data = config["data"]
    source_channels = int(config["model"]["in_channels"])
    if source_channels != 13:
        raise ValueError('Release experiments use 13 tensor slots; choose neutral exposure to remove susceptibility information')
    dataset = LandslideDataset(
        data["root"], split=split, split_dir=data.get("split_dir"),
        in_channels=source_channels, augment=augment,
        seed=int(config["training"]["seed"]),
        normalization=data.get("normalization", "per_patch_minmax"),
        prior_mode='observed',
        neutral_susceptibility_value=data.get('neutral_susceptibility_value', 0.27659374797433367),
        susceptibility_exposure=data.get('susceptibility_exposure'),
        training_prior_dropout_probability=data.get('training_prior_dropout_probability', 0.0),
        require_disjoint_patches=data.get('require_disjoint_patches', False),
    )
    dataset.susceptibility_diagnostics = split == 'test' and data.get('susceptibility_control') == 'mask_matched_neutral'
    return dataset


def seed_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def make_loader(config, dataset, shuffle=False, generator=None):
    training = config["training"]
    workers = training['num_workers']
    if type(workers) is not int or workers < 0:
        raise ValueError('num_workers must be a nonnegative integer')
    batch_size = training['batch_size']
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    device = torch.device(resolve_device(training.get('device', 'auto')))
    options = {}
    if workers:
        prefetch = training.get('performance', {}).get('prefetch_factor', 2)
        if type(prefetch) is not int or prefetch < 1:
            raise ValueError('training.performance.prefetch_factor must be a positive integer')
        options['prefetch_factor'] = prefetch
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=workers, pin_memory=device.type == 'cuda',
        # Workers are recreated per epoch so dataset.set_epoch is visible in every worker.
        persistent_workers=False, worker_init_fn=seed_worker, generator=generator,
        drop_last=False, **options,
    )


def make_scaler(enabled):
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def validate_resume_history(state):
    """A truncated or altered history cannot silently reset model selection."""
    history = state.get('history')
    epoch = state['epoch']
    if not isinstance(history, list) or len(history) != epoch:
        raise ValueError('Resume history must contain exactly one row per completed epoch')
    best_iou, best_epoch, stale_epochs, patience_best = None, 0, 0, None
    minimum_delta = float(state.get('config', {}).get('training', {}).get('min_delta', 0.0))
    for index, row in enumerate(history, 1):
        if row.get('epoch') != index:
            raise ValueError('Resume history epochs must be contiguous from 1')
        losses = row.get('train_loss', {})
        steps = losses.get('optimizer_steps')
        if type(steps) is not int or steps < 0 or row.get('stalled') != (steps == 0):
            raise ValueError('Resume history has invalid optimizer-step/stalled accounting')
        score = validation_iou(row.get('validation', {}))
        improved = steps > 0 and (best_iou is None or score > best_iou)
        if type(row.get('best')) is not bool or row['best'] != improved:
            raise ValueError('Resume history best flags disagree with validation scores')
        if improved:
            best_iou, best_epoch = score, index
        meaningful = steps > 0 and (patience_best is None or score > patience_best + minimum_delta)
        if 'meaningful_improvement' in row and row['meaningful_improvement'] != meaningful:
            raise ValueError('Resume patience flags disagree with validation scores/min_delta')
        if meaningful:
            patience_best, stale_epochs = score, 0
        elif steps:
            stale_epochs += 1
    if (state.get('best_epoch') != best_epoch or state.get('best_val_unique_iou') != best_iou
            or state.get('stale_epochs') != stale_epochs):
        raise ValueError('Resume best/stale state disagrees with its history')
    if 'patience_best' in state and state['patience_best'] != patience_best:
        raise ValueError('Resume meaningful-improvement state disagrees with its history')
    return {'best_epoch': best_epoch, 'best_val_unique_iou': best_iou,
            'stale_epochs': stale_epochs, 'patience_best': patience_best}


def validate_evaluation(metrics, expected_samples, allow_partial=False):
    if metrics.get('threshold') != SELECTION_THRESHOLD:
        raise ValueError('Evaluation must use the fixed threshold 0.5')
    count = metrics.get('evaluated_samples')
    if type(count) is not int or count < 1 or count > expected_samples:
        raise RuntimeError('Evaluation returned invalid sample coverage')
    if not allow_partial and (metrics.get('complete') is not True or count != expected_samples):
        raise RuntimeError('Formal evaluation did not cover every sample exactly once')
    if metrics.get('complete') is True and count != expected_samples:
        raise RuntimeError('Evaluation completeness and sample coverage disagree')
    if metrics.get('unique_pixel', {}).get('valid_pixels', 0) <= 0:
        raise RuntimeError('Evaluation contains no valid labeled pixels')


def _is_finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def validation_iou(metrics):
    unique = metrics.get("unique_pixel", {})
    value = unique.get("iou", unique.get("IoU"))
    if not _is_finite(value):
        raise RuntimeError("Validation unique_pixel.iou must be finite; cannot select a best checkpoint")
    return float(value)


def train_epoch(model, loader, optimizer, criterion, device, scaler, amp, grad_clip, max_batches=None,
                amp_dtype=None):
    model.train()
    device = torch.device(device)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    totals = {}
    prior_totals = {}
    batches = samples = valid_pixels = optimizer_steps = skipped_optimizer_steps = 0
    batches_to_run = loader if max_batches is None else itertools.islice(loader, max_batches)
    bar = tqdm(batches_to_run, total=len(loader) if max_batches is None else min(len(loader), max_batches),
               desc='train batches', dynamic_ncols=True, mininterval=.5)
    for index, batch in enumerate(bar):
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        valid = batch["valid"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp, dtype=amp_dtype):
            logits = model(image)
            losses = criterion(logits, label, valid)
        if not isinstance(losses, dict) or 'total' not in losses:
            raise ValueError('The shared criterion must return a dictionary containing total')
        if any(not isinstance(value, torch.Tensor) or value.numel() != 1 for value in losses.values()):
            raise ValueError('Every criterion component must be a scalar tensor')
        if not totals:
            totals = {key: value.detach().new_zeros(()) for key, value in losses.items()}
        elif totals.keys() != losses.keys():
            raise ValueError('Criterion component names changed within an epoch')
        if not torch.isfinite(losses["total"]):
            raise FloatingPointError(f"Non-finite loss in training batch {index}")
        count = int(((label != -100) & valid).sum().item())
        if count:
            previous_scale = scaler.get_scale()
            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optimizer)
            if grad_clip is not None and float(grad_clip) > 0:
                # AMP overflow is handled by GradScaler: skip this update and
                # reduce the scale. Raising here prevents its normal recovery.
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip),
                                               error_if_nonfinite=not scaler.is_enabled())
            elif not scaler.is_enabled():
                if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                       for parameter in model.parameters()):
                    raise FloatingPointError(f'Non-finite gradient in training batch {index}')
            scaler.step(optimizer)
            scaler.update()
            if scaler.is_enabled() and scaler.get_scale() < previous_scale:
                skipped_optimizer_steps += 1
            else:
                optimizer_steps += 1
        batch_size = image.shape[0]
        diagnostics = getattr(model, 'last_prior_diagnostics', {})
        for key, value in diagnostics.items():
            if not isinstance(value, torch.Tensor) or value.numel() != 1:
                raise ValueError('Prior diagnostics must be detached scalar tensors')
            if key not in prior_totals:
                prior_totals[key] = value.detach().new_zeros(())
            prior_totals[key].add_(value.detach(), alpha=batch_size)
        for key in totals:
            totals[key].add_(losses[key].detach(), alpha=batch_size)
        samples += batch_size
        batches += 1
        valid_pixels += count
        bar.set_postfix(loss=f'{losses["total"].item():.5f}', lr=f'{optimizer.param_groups[0]["lr"]:.2g}', samples=samples)
    if not batches or not valid_pixels:
        raise RuntimeError("Training epoch contains no batches with valid labeled pixels")
    # One transfer for all component totals avoids synchronizing separately for
    # every displayed loss. Timing includes data loading and completed GPU work.
    values = torch.stack(list(totals.values())).cpu().tolist()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elapsed = max(time.perf_counter() - started, 1e-12)
    diagnostic_report = {}
    if prior_totals:
        diagnostic_values = torch.stack(list(prior_totals.values())).cpu().tolist()
        diagnostic_report = {'prior_diagnostics': {key: value / samples
                            for key, value in zip(prior_totals, diagnostic_values)}}
    return {**{key: value / samples for key, value in zip(totals, values)},
            **diagnostic_report,
            "batches": batches, "samples": samples, "valid_pixels": valid_pixels,
            "optimizer_steps": optimizer_steps, "skipped_optimizer_steps": skipped_optimizer_steps,
            "elapsed_seconds": elapsed, "samples_per_second": samples / elapsed,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else 0,
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else 0}


def make_criterion(config, device):
    objective = objective_config(config)
    return build_loss(objective, pos_weight=objective['pos_weight']).to(device)


def make_model(config, device):
    architecture = canonical_architecture(config['model'])
    name = architecture['name']
    if name.startswith('sage_cd'):
        from models import build_model
        return build_model(name, in_channels=architecture['in_channels'],
                           study_options=architecture.get('study_options')).to(device)
    else:
        from compare import build_model
    return build_model(name, in_channels=architecture['in_channels']).to(device)


def source_identity():
    # All math, adapters and entry points are bound to native training resumes.
    files = [p for folder in ('models','datasets','losses','metrics','utils','compare','third_party')
             for p in (PROJECT_ROOT / folder).rglob('*.py')]
    files += [PROJECT_ROOT / p for p in ('train.py', 'evaluate.py', 'predict.py',
                                        'tools/data_preparation/_raster.py')]
    return {p.relative_to(PROJECT_ROOT).as_posix(): _file_hash(p) for p in sorted(files)}


def compatibility_signature(config, datasets=None):
    training = copy.deepcopy(config['training'])
    for key in ('epochs','device','num_workers'):
        training.pop(key, None)
    result = dict(architecture=canonical_architecture(config['model']),
                  implementation=source_identity(), data_identity=data_identity(config),
                  training=training, objective=objective_config(config),
                  backend=backend_identity(config['model']['name']))
    if datasets:
        result['rows'] = {name: stable_hash(ds.rows) for name, ds in datasets.items()}
    return result


def experiment_identity(config, signature, execution=None):
    return dict(model=config['model'], seed=config['training']['seed'],
                signature_digest=stable_hash(signature), execution_digest=stable_hash(execution),
                epochs_budget=config['training']['epochs'])


def read_checkpoint(path, device='cpu', *, return_digest=False, for_resume=False):
    state = load_checkpoint(path, device=device, for_resume=for_resume)
    return (state, state['_checkpoint_sha256']) if return_digest else state


save_checkpoint = save_native_checkpoint
rng_state = capture_rng


def validate_checkpoint(state, config, datasets=None, *, resume=False,
                        expected_signature=None, execution=None, verify_data=True):
    if canonical_architecture(state['architecture']) != canonical_architecture(config['model']):
        raise ValueError('Checkpoint architecture/input channels differ from requested model')
    if resume:
        validate_resume_checkpoint(state, expected_signature, execution=execution)
        validate_resume_history(state)
        return
    if state.get('_checkpoint_format') != 'legacy_v5' and state['signature']['implementation'] != source_identity():
        raise ValueError('Native checkpoint implementation differs from current release')
    # Runtime path relocation is allowed; mathematical preprocessing is not.
    defaults = dict(normalization='per_patch_minmax',
                    neutral_susceptibility_value=.27659374797433367,
                    susceptibility_control=None, susceptibility_exposure=None)
    for key, default in defaults.items():
        if config['data'].get(key, default) != state['config']['data'].get(key, default):
            raise ValueError('Checkpoint input protocol mismatch: '+key)
    if config['training']['seed'] != state['config']['training']['seed']:
        raise ValueError('Use the checkpoint seed for reproducible prior exposure and worker initialization')
    if verify_data:
        current = data_identity(config)
        recorded = state['signature']['data_identity']
        if (current['verified_core'] != recorded['verified_core'] or
                current['split_files'] != recorded['split_files']):
            raise ValueError('Dataset bytes or split membership differ from trained checkpoint')


def inference_config(checkpoint, config_path=None):
    from .config import load_config
    from .paths import DEFAULT_DATA_ROOT, DEFAULT_OUTPUT_ROOT, PROJECT_ROOT
    config = load_config(config_path) if config_path else copy.deepcopy(checkpoint['config'])
    if not config_path:
        # Relocate runtime inputs without editing the recorded config/hash or
        # weakening validate_checkpoint's data-byte and preprocessing checks.
        # An accessible checkpoint location remains preferable to an unrelated
        # machine default. Explicit --config always supplies its own location.
        recorded = Path(config['data']['root']).expanduser()
        recorded = (PROJECT_ROOT / recorded).resolve()
        if not recorded.is_dir():
            target = DEFAULT_DATA_ROOT
            split = config['data'].get('split_dir')
            if split:
                split_path = (PROJECT_ROOT / Path(split).expanduser()).resolve()
                if split_path.is_relative_to(recorded):
                    config['data']['split_dir'] = str(target / split_path.relative_to(recorded))
            config['data']['root'] = str(target)
        else:
            config['data']['root'] = str(recorded)
    config['model'] = canonical_architecture(config['model'])
    output_root = Path(config.get('output_root', DEFAULT_OUTPUT_ROOT)) if config_path else DEFAULT_OUTPUT_ROOT
    config['output_root'] = str(output_root)
    config['output_dir'] = str(output_root / 'runs' / config['model']['name'] /
                               f"seed{config['training']['seed']}")
    return config
