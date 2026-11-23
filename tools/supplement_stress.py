"""Fixed-checkpoint input interventions and device-forward resource measurements.

The default stress mode never fits weights, searches thresholds, or defines new
geographic splits. Every stress condition uses the original patch context and
fixed observed valid mask. The ordinary evaluator averages overlapping
probabilities by event before the unchanged 0.5 threshold. Resource cases use
synthetic inputs. The separate opt-in training profile performs and discards
temporary in-memory optimizer updates solely to measure timing.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datasets.landslide_dataset import normalize_optical
from datasets.prior_exposure import TRAIN_NEUTRAL_SUSCEPTIBILITY, expose_prior
from metrics import evaluate
from utils import resolve_device, save_json, seed_everything
from utils.checkpoint import canonical_architecture, load_checkpoint, load_model_weights
from utils.engine import (data_identity, execution_identity, inference_config,
                          make_criterion, make_dataset, make_loader, make_model, read_checkpoint,
                          source_identity, stable_hash, validate_checkpoint)
from utils.optim import build_optimizer, build_scheduler, configure_runtime

THRESHOLD = 0.5
MISSING_BAND_ORDER = (4, 5, 3)  # B11, B12, then B8, in both dates.
RESOURCE_CASES = tuple((batch, size) for batch in (1, 2, 4, 8) for size in (256, 512, 1024))
CORRUPTION_SEED = 20261118


def condition_catalog():
    """Return the preregistered 23-condition suite, without metric-based choices."""
    result = [
        dict(name='observed', kind='observed', value=None,
             definition='Original observed optical/P inputs; no intervention.'),
        dict(name='prior_neutral', kind='prior_neutral', value=None,
             definition='Replace P on original valid support by the fixed train-only mean.'),
        dict(name='prior_patch_shuffle', kind='prior_patch_shuffle', value=None,
             definition='Existing deterministic expose_prior shuffled permutation on original valid pixels.'),
    ]
    for pixels in (1, 2, 4, 8):
        result.append(dict(name=f'prior_shift_x{pixels}', kind='prior_shift', value=pixels,
                           definition='Shift P right in prepared-grid pixels; clamp source columns at patch borders; source-invalid pixels receive the train mean. Original valid support is unchanged; marginal distribution is not preserved.'))
    for block in (32, 64):
        result.append(dict(name=f'prior_block_shuffle_{block}', kind='prior_block_shuffle', value=block,
                           definition='Permute blocks only within groups having identical shape and valid-mask bit pattern; exact valid P marginal is preserved. Within-block texture remains; seams and long-range autocorrelation change.'))
    result.append(dict(name='prior_iaaft64', kind='prior_iaaft', value=64,
                       definition='64 IAAFT iterations with fixed original mask and neutral fill outside it. Exact valid P empirical distribution; approximate full-canvas Fourier amplitude. Spectral error and valid-neighbour semivariance are reported; this is not an exact isolation of spatial alignment.'))
    for pixels in (1, 2, 3):
        result.append(dict(name=f'optical_shift_x{pixels}', kind='optical_shift', value=pixels,
                           definition='Shift the normalized after-date optical bands right; clamp source columns; source-invalid pixels receive 0.5. Original before date/P/valid/labels remain fixed.'))
    for count in (1, 2, 3):
        result.append(dict(name=f'optical_missing_{count}', kind='optical_missing', value=count,
                           definition='Set B11/B12/B8, in that fixed cumulative order, to 0.5 on valid pixels in both dates. Other bands, P and valid support are unchanged.'))
    for sigma in (.01, .03, .05):
        result.append(dict(name=f'optical_noise_{sigma:g}', kind='optical_noise', value=sigma,
                           definition='Independent Gaussian noise on all normalized optical bands/dates, valid pixels only, without clipping. Samples are keyed by sample ID, condition and the common corruption seed.'))
    for sigma in (.5, 1., 2.):
        result.append(dict(name=f'optical_blur_{sigma:g}', kind='optical_blur', value=sigma,
                           definition='Separable Gaussian blur of normalized optical bands, sigma in pixels and radius ceil(3*sigma), normalized by the filtered original valid mask. No invalid pixel becomes valid.'))
    result.append(dict(name='raw_positive_affine', kind='raw_affine', value=None,
                       definition='Before normalization, apply before=0.5*raw+16 and after=2*raw-8 in real-valued arithmetic without clipping or UInt8 recasting. Positive affine transforms cancel under per-patch min-max; constants remain 0.5. Actual normalized max error is recorded.'))
    return result


def resolve_conditions(names=None):
    catalog = {row['name']: row for row in condition_catalog()}
    names = list(catalog) if names is None else list(names)
    if not names or len(names) != len(set(names)) or any(n not in catalog for n in names):
        raise ValueError('Conditions must be nonempty, unique registered condition names')
    return [copy.deepcopy(catalog[n]) for n in names]


def corruption_rng(sample_id, condition, seed=CORRUPTION_SEED):
    """Pair identical corruptions across models, checkpoint seeds and batch order."""
    payload = json.dumps(['supplement-stress-v1', int(seed), str(sample_id), str(condition)],
                         separators=(',', ':')).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big'))


def shift_right(array, valid, pixels, fill):
    source_col = np.maximum(np.arange(valid.shape[1]) - int(pixels), 0)
    source_valid = valid[:, source_col]
    out = np.asarray(array)[..., source_col].copy()
    out[..., ~source_valid] = fill
    out[..., ~valid] = 0
    return out, int(np.count_nonzero(valid & ~source_valid))


def block_shuffle(prior, valid, block_size, rng):
    """Mask-matched block permutation, including valid P=0 in the marginal."""
    source = np.asarray(prior)
    out = source.copy()
    groups = {}
    for r in range(0, valid.shape[0], block_size):
        for c in range(0, valid.shape[1], block_size):
            mask = valid[r:r+block_size, c:c+block_size]
            key = (mask.shape, np.packbits(mask).tobytes())
            groups.setdefault(key, []).append((r, c, mask.shape[0], mask.shape[1]))
    eligible = moved = 0
    for group in groups.values():
        if len(group) < 2:
            continue
        order = rng.permutation(len(group))
        for i, dest_i in enumerate(order):
            r, c, h, w = group[dest_i]
            rr, cc, _, _ = group[order[(i+1) % len(order)]]
            out[r:r+h, c:c+w] = source[rr:rr+h, cc:cc+w]
            eligible += int(valid[r:r+h, c:c+w].sum())
            moved += int(np.count_nonzero(valid[r:r+h, c:c+w] &
                                         (out[r:r+h, c:c+w] != source[r:r+h, c:c+w])))
    out[~valid] = 0
    return out, {'block_eligible_valid_pixels': eligible, 'block_changed_valid_pixels': moved}


def semivariance(prior, valid):
    total = 0.
    count = 0
    for axis in (0, 1):
        left = [slice(None), slice(None)]
        right = left.copy()
        left[axis], right[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(left), tuple(right)
        pairs = valid[a] & valid[b]
        delta = np.asarray(prior, dtype=np.float64)[a] - np.asarray(prior, dtype=np.float64)[b]
        total += float(np.square(delta[pairs]).sum())
        count += int(pairs.sum())
    return total / (2*count) if count else 0.


def iaaft_surrogate(prior, valid, iterations, rng):
    values = np.asarray(prior)[valid]
    ordered = np.sort(values)
    original = np.where(valid, prior, TRAIN_NEUTRAL_SUSCEPTIBILITY).astype(np.float64)
    target = np.abs(np.fft.rfft2(original-original.mean()))
    state = np.full(valid.shape, TRAIN_NEUTRAL_SUSCEPTIBILITY, dtype=np.float64)
    state[valid] = rng.permutation(values)
    for _ in range(iterations):
        spectrum = np.fft.rfft2(state-state.mean())
        phase = np.divide(spectrum, np.abs(spectrum), out=np.ones_like(spectrum),
                          where=np.abs(spectrum) > 1e-15)
        projected = np.fft.irfft2(target*phase, s=valid.shape)
        order = np.argsort(projected[valid], kind='stable')
        ranked = np.empty_like(ordered)
        ranked[order] = ordered
        state[valid] = ranked
    amplitude = np.abs(np.fft.rfft2(state-state.mean()))
    denominator = float(np.linalg.norm(target))
    error = float(np.linalg.norm(amplitude-target)/denominator) if denominator else 0.
    output = np.where(valid, state, 0).astype(np.float32)
    source_sv, output_sv = semivariance(prior, valid), semivariance(output, valid)
    return output, dict(iaaft_spectral_relative_error=error,
                        iaaft_spectral_error_le_005=float(error <= .05),
                        observed_semivariance=source_sv, surrogate_semivariance=output_sv)


def masked_blur(optical, valid, sigma):
    """Filter values and their support together, excluding invalid observations."""
    radius = int(math.ceil(3*float(sigma)))
    grid = torch.arange(-radius, radius+1, dtype=torch.float32)
    kernel = torch.exp(-.5*(grid/float(sigma)).square())
    kernel /= kernel.sum()
    x = torch.as_tensor(np.asarray(optical).copy())[None]
    mask = torch.as_tensor(valid.astype(np.float32))[None, None]
    numerator = x*mask
    denominator = mask
    for horizontal in (True, False):
        weight = kernel.reshape(1, 1, 1, -1) if horizontal else kernel.reshape(1, 1, -1, 1)
        padding = (radius, radius, 0, 0) if horizontal else (0, 0, radius, radius)
        numerator = F.conv2d(F.pad(numerator, padding, mode='replicate'),
                             weight.expand(x.shape[1], 1, *weight.shape[-2:]), groups=x.shape[1])
        denominator = F.conv2d(F.pad(denominator, padding, mode='replicate'), weight)
    result = (numerator/denominator.clamp_min(1e-12))[0].numpy()
    result[:, ~valid] = 0
    return result


def transform_sample(sample, condition, *, seed=CORRUPTION_SEED, raw_reader=None,
                     normalization='per_patch_minmax'):
    """Return a fresh input with labels, observed P and validity kept unchanged."""
    image = sample['image'].detach().cpu().numpy().copy()
    valid = sample['valid'].detach().cpu().numpy().astype(bool)
    if image.shape != (13, *valid.shape) or not valid.any():
        raise ValueError('Stress inputs require 13 channels and nonempty original valid support')
    original = image.copy()
    kind, value = condition['kind'], condition['value']
    rng = corruption_rng(sample['id'], condition['name'], seed)
    stats = {}
    if kind in ('prior_neutral', 'prior_patch_shuffle'):
        image[12:] = expose_prior(image[12:], valid,
                                 'neutral' if kind == 'prior_neutral' else 'shuffled')
    elif kind == 'prior_shift':
        image[12:], missing = shift_right(image[12:], valid, value, TRAIN_NEUTRAL_SUSCEPTIBILITY)
        stats['source_invalid_fallback_pixels'] = missing
    elif kind == 'prior_block_shuffle':
        image[12], extra = block_shuffle(image[12], valid, value, rng)
        stats.update(extra)
    elif kind == 'prior_iaaft':
        image[12], extra = iaaft_surrogate(image[12], valid, value, rng)
        stats.update(extra)
    elif kind == 'optical_shift':
        image[6:12], missing = shift_right(image[6:12], valid, value, .5)
        stats['source_invalid_fallback_pixels'] = missing
    elif kind == 'optical_missing':
        for band in MISSING_BAND_ORDER[:value]:
            image[band, valid] = image[band+6, valid] = .5
    elif kind == 'optical_noise':
        noise = rng.normal(0, value, image[:12].shape).astype(np.float32)
        image[:12, valid] += noise[:, valid]
    elif kind == 'optical_blur':
        image[:12] = masked_blur(image[:12], valid, value)
    elif kind == 'raw_affine':
        if raw_reader is None:
            raise ValueError('Raw affine control requires original unnormalized optical rasters')
        for offset, role, gain, bias in ((0, 'before', .5, 16.), (6, 'after', 2., -8.)):
            raw = np.asarray(raw_reader(role), dtype=np.float64)
            image[offset:offset+6] = normalize_optical(gain*raw+bias, valid, normalization)
        stats['raw_affine_max_normalized_error'] = float(np.max(np.abs(image[:12]-original[:12])))
    elif kind != 'observed':
        raise ValueError('Unknown intervention kind')
    image[:, ~valid] = 0
    if not np.isfinite(image[:, valid]).all():
        raise ValueError('Nonfinite intervened input on original valid support')
    result = dict(sample)
    result['image'] = torch.from_numpy(np.ascontiguousarray(image))
    result['stress_stats'] = {**stats, 'valid_pixels': int(valid.sum()),
                              'max_input_change': float(np.max(np.abs(image-original)))}
    return result


class StressDataset(Dataset):
    """Delegate geographic metadata/raw diagnostic reads to the original dataset."""
    def __init__(self, base, condition, seed=CORRUPTION_SEED, cache=None):
        self.base, self.condition, self.corruption_seed = base, condition, int(seed)
        self.cache = cache

    def __len__(self):
        return len(self.base)

    def __getattr__(self, name):
        if name == 'base':
            raise AttributeError(name)
        return getattr(self.base, name)

    def __getitem__(self, index):
        if self.cache is not None and index in self.cache:
            sample = self.cache[index]
        else:
            sample = self.base[index]
            if self.cache is not None:
                self.cache[index] = sample
        row = self.base.rows[index]
        return transform_sample(sample, self.condition, seed=self.corruption_seed,
                                raw_reader=lambda role: self.base.read(row, role),
                                normalization=self.base.normalization)


class StatsLoader:
    def __init__(self, loader):
        self.loader, self.dataset = loader, loader.dataset
        self.statistics = {}
        self.samples = 0

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        for batch in self.loader:
            self.samples += len(batch['id'])
            for key, values in batch['stress_stats'].items():
                numbers = torch.as_tensor(values, dtype=torch.float64)
                row = self.statistics.setdefault(key, dict(sum=0., max=None, count=0))
                row['sum'] += float(numbers.sum())
                row['count'] += numbers.numel()
                value = float(numbers.max())
                row['max'] = value if row['max'] is None else max(row['max'], value)
            yield batch

    def summary(self):
        return {key: {**row, 'mean': row['sum']/row['count']} for key, row in self.statistics.items()}


def _prepare(checkpoint, data=None, split_dir=None, device='auto', verify_data=True,
             trust_manifest=None):
    state = (read_checkpoint(checkpoint) if trust_manifest is None else
             load_checkpoint(checkpoint, trust_manifest=trust_manifest))
    config = inference_config(state)
    if data is not None:
        config['data']['root'] = str(Path(data).expanduser().resolve())
        config['data']['split_dir'] = None
    if split_dir is not None:
        config['data']['split_dir'] = str(Path(split_dir).expanduser().resolve())
    if state['selection_run']['status'] != 'complete' or state.get('incomplete_smoke'):
        raise ValueError('Only completed validation-selected checkpoints are accepted')
    device = resolve_device(device)
    config['training']['device'] = str(device)
    seed_everything(config['training']['seed'])
    configure_runtime(config, device)
    validate_checkpoint(state, config, verify_data=False)
    identity = data_identity(config) if verify_data else None
    if identity is not None:
        recorded = state['signature']['data_identity']
        if identity['verified_core'] != recorded['verified_core'] or identity['split_files'] != recorded['split_files']:
            raise ValueError('Stress data bytes or split membership differ from trained checkpoint')
    return state, config, device, identity


def _reuse_observed(directory, state, config, split, identity, implementation):
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    expected = dict(kind='supplement_evidence_export', status='complete',
                    checkpoint_sha256=state['_checkpoint_sha256'], split=split, threshold=THRESHOLD,
                    model=canonical_architecture(config['model']), seed=config['training']['seed'],
                    exposure='observed', prediction_backend='original', implementation=implementation,
                    dataset_core_sha256=identity['verified_core']['core_sha256'],
                    split_files=identity['split_files'])
    if any(manifest.get(k) != v for k, v in expected.items()):
        raise ValueError('Observed export does not match checkpoint/data/source/split identity')
    if manifest.get('input_protocol', {}).get('normalization') != config['data']['normalization']:
        raise ValueError('Observed export normalization differs')
    precision = manifest.get('execution', {})
    if precision.get('amp_enabled') is not False or precision.get('amp_dtype') != 'float32':
        raise ValueError('Observed export must use the original FP32 evaluation policy')
    metrics_path = (directory/manifest['metrics_file']).resolve()
    if not metrics_path.is_relative_to(directory.resolve()):
        raise ValueError('Observed metrics file must remain inside its export directory')
    if manifest.get('metrics_sha256') != hashlib.sha256(metrics_path.read_bytes()).hexdigest():
        raise ValueError('Observed metrics bytes differ from their completed export receipt')
    metrics = json.loads(metrics_path.read_text())
    if not isinstance(metrics.get('unique_pixel'), dict) or not isinstance(metrics.get('events'), dict):
        raise ValueError('Observed export lacks geographic confusion metrics')
    return metrics


def run_stress(checkpoint, data, split, out, *, conditions=None, device='auto',
               batch_size=8, num_workers=0, corruption_seed=CORRUPTION_SEED,
               cache_base=False, observed_export=None, split_dir=None, resume=False,
               trust_manifest=None):
    if split not in ('train', 'val', 'test'):
        raise ValueError('Use one existing train/val/test split')
    if cache_base and num_workers:
        raise ValueError('The reusable in-memory observed cache requires num_workers=0')
    suite = resolve_conditions(conditions)
    state, config, device, identity = _prepare(checkpoint, data, split_dir, device,
                                              trust_manifest=trust_manifest)
    config['training'].update(batch_size=int(batch_size), num_workers=int(num_workers))
    base_config = copy.deepcopy(config)
    # This intentional input intervention is separate from the checkpoint's
    # recorded training exposure, which is preserved in every result.
    base_config['data']['susceptibility_exposure'] = 'observed'
    base = make_dataset(base_config, split)
    if base.crop_size != 256:
        raise ValueError('Supplemental stress evaluation must retain original 256-pixel patches')
    implementation = source_identity()
    binding = dict(checkpoint_sha256=state['_checkpoint_sha256'], model=config['model'],
                   selected_epoch=state['epoch'], checkpoint_seed=config['training']['seed'],
                   training_exposure=config['data']['susceptibility_exposure'], split=split,
                   threshold=THRESHOLD, corruption_seed=int(corruption_seed),
                   data_identity=identity, implementation=implementation,
                   worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   input_protocol=base_config['data'])
    model = None
    cache = {} if cache_base else None
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    reports = []
    for index, condition in enumerate(suite):
        fingerprint = stable_hash(dict(binding=binding, condition=condition))
        destination = out/(condition['name']+'.json')
        if destination.exists():
            saved = json.loads(destination.read_text())
            if not resume or saved.get('fingerprint') != fingerprint or saved.get('status') != 'complete':
                raise ValueError('Existing result requires --resume and an exact complete identity match')
            reports.append(saved)
            print(json.dumps(dict(kind='stress_progress', condition=condition['name'], phase='reused',
                                  completed=index+1, total=len(suite))), flush=True)
            continue
        print(json.dumps(dict(kind='stress_progress', condition=condition['name'], phase='started',
                              completed=index, total=len(suite))), flush=True)
        started = time.perf_counter()
        if condition['name'] == 'observed' and observed_export is not None:
            metrics = _reuse_observed(observed_export, state, config, split, identity, implementation)
            stats, origin = {}, 'matched_observed_export'
        else:
            if model is None:
                model = load_model_weights(make_model(config, device), state).float().eval()
            dataset = StressDataset(base, condition, corruption_seed, cache)
            loader = StatsLoader(make_loader(config, dataset))
            metrics = evaluate(model, loader, device, threshold=THRESHOLD)
            stats, origin = loader.summary(), 'original_full_patch_forward'
        report = dict(kind='supplement_stress', status='complete', fingerprint=fingerprint,
                      condition=condition, binding=binding, metrics=metrics,
                      intervention_statistics=stats, metrics_source=origin,
                      elapsed_seconds=time.perf_counter()-started,
                      execution=execution_identity(device, False),
                      threshold_selected=False, training_performed=False,
                      protocol='Original 256-pixel normalized context; original fixed valid support; mean event-pixel probability then threshold 0.5; original observed P strata.')
        save_json(destination, report)
        reports.append(report)
        save_json(out/'manifest.json', dict(kind='supplement_stress_suite',
                  status='complete' if index+1 == len(suite) else 'running',
                  checkpoint_sha256=state['_checkpoint_sha256'],
                  binding=binding, conditions=[c['name'] for c in suite],
                  completed_conditions=[r['condition']['name'] for r in reports]))
        print(json.dumps(dict(kind='stress_progress', condition=condition['name'], phase='complete',
                              completed=index+1, total=len(suite),
                              iou=metrics['unique_pixel'].get('iou'))), flush=True)
    save_json(out/'manifest.json', dict(kind='supplement_stress_suite', status='complete',
              checkpoint_sha256=state['_checkpoint_sha256'], binding=binding,
              conditions=[c['name'] for c in suite],
              completed_conditions=[r['condition']['name'] for r in reports]))
    return reports


def _oom(error):
    return isinstance(error, torch.cuda.OutOfMemoryError) or (
        isinstance(error, RuntimeError) and 'out of memory' in str(error).lower())


@torch.inference_mode()
def benchmark_model(model, device, *, cases=RESOURCE_CASES, warmup=10, repeats=30,
                    input_seed=CORRUPTION_SEED, on_case=None):
    """FP32 model-forward only; CPU timing exists for tests, not GPU rankings."""
    if type(warmup) is not int or warmup < 1 or type(repeats) is not int or repeats < 1:
        raise ValueError('warmup and repeats must be positive; warmup validates output outside timing')
    device = torch.device(device)
    was_training = model.training
    model.eval()
    records = []
    try:
        for batch, size in cases:
            if (batch, size) not in RESOURCE_CASES:
                raise ValueError('Resource cases are fixed at B1/B2/B4/B8 and 256/512/1024')
            image = output = host = None
            record = dict(batch_size=batch, spatial_size=size, shape=[batch, 13, size, size],
                          input_seed=int(input_seed), warmup=warmup, repeats=repeats,
                          dtype='float32', autocast=False,
                          timing_domain='device model forward only; excludes I/O, preprocessing, transfer, and mosaic',
                          memory_domain='PyTorch allocated/reserved; same-checkpoint sequential-case worker, pre-case baseline recorded')
            try:
                gc.collect()
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize(device)
                    record['pre_case_allocated_bytes'] = torch.cuda.memory_allocated(device)
                generator = torch.Generator(device='cpu').manual_seed(int(input_seed))
                host = torch.rand(batch, 13, size, size, generator=generator, dtype=torch.float32)
                record['input_sha256'] = hashlib.sha256(memoryview(host.numpy()).cast('B')).hexdigest()
                image = host.to(device)
                for _ in range(warmup):
                    output = model(image)
                    if tuple(output.shape) != (batch, 1, size, size) or not torch.isfinite(output).all():
                        raise ValueError('Invalid benchmark model output')
                    del output
                    output = None
                if device.type == 'cuda':
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                    record['timed_start_allocated_bytes'] = torch.cuda.memory_allocated(device)
                times = []
                for _ in range(repeats):
                    if device.type == 'cuda':
                        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        start.record()
                        output = model(image)
                        end.record()
                        end.synchronize()
                        times.append(float(start.elapsed_time(end)))
                    else:
                        started = time.perf_counter()
                        output = model(image)
                        times.append((time.perf_counter()-started)*1000.)
                    del output
                    output = None
                record.update(status='complete', latency_ms=times,
                              median_latency_ms=float(np.median(times)), p95_latency_ms=float(np.quantile(times, .95)),
                              samples_per_second=batch*1000/float(np.median(times)),
                              timer='cuda_events' if device.type == 'cuda' else 'cpu_perf_counter',
                              peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                              peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None)
            except RuntimeError as error:
                if not _oom(error):
                    raise
                record.update(status='oom', latency_ms=None, median_latency_ms=None,
                              p95_latency_ms=None, samples_per_second=None,
                              peak_allocated_bytes=None, peak_reserved_bytes=None)
            finally:
                del image, output, host
                gc.collect()
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
            records.append(record)
            if on_case is not None:
                on_case(record)
    finally:
        model.train(was_training)
    return records


def benchmark_checkpoint(checkpoint, out, *, device='auto', cases=RESOURCE_CASES,
                         warmup=10, repeats=30, input_seed=CORRUPTION_SEED,
                         trust_manifest=None):
    state, config, device, _ = _prepare(checkpoint, device=device, verify_data=False,
                                       trust_manifest=trust_manifest)
    if device.type == 'cuda':
        gc.collect()
        torch.cuda.empty_cache()
        if torch.cuda.memory_allocated(device) != 0:
            raise ValueError('Launch a fresh efficiency worker with no live CUDA model tensors')
    model = load_model_weights(make_model(config, device), state).float().eval()
    report = dict(kind='supplement_efficiency', status='running', checkpoint_sha256=state['_checkpoint_sha256'],
                  model=config['model'], checkpoint_seed=config['training']['seed'],
                  parameters=sum(p.numel() for p in model.parameters()),
                  execution=execution_identity(device, False), cases=[],
                  training_performed=False, test_evaluated=False,
                  protocol='Synthetic FP32 input; default 10 warmup +30 timed forwards; one checkpoint per fresh worker; sequential fixed cases; no end-to-end or training speed claim.')
    destination = Path(out)/'efficiency.json'
    def save_case(record):
        report['cases'].append(record)
        save_json(destination, report)
        save_json(Path(out)/'manifest.json', dict(kind='supplement_efficiency_suite',
                  status='running', checkpoint_sha256=state['_checkpoint_sha256'],
                  model=config['model'], completed_cases=len(report['cases']),
                  expected_cases=len(cases), metrics_file='efficiency.json'))
        print(json.dumps(dict(kind='efficiency_progress', model=config['model']['name'],
                              shape=record['shape'], status=record['status'],
                              median_latency_ms=record.get('median_latency_ms'))), flush=True)
    benchmark_model(model, device, cases=cases, warmup=warmup, repeats=repeats,
                    input_seed=input_seed, on_case=save_case)
    report['status'] = 'complete'
    save_json(destination, report)
    save_json(Path(out)/'manifest.json', dict(kind='supplement_efficiency_suite', status='complete',
              checkpoint_sha256=state['_checkpoint_sha256'], model=config['model'],
              completed_cases=len(report['cases']), expected_cases=len(cases),
              metrics_file='efficiency.json'))
    return report


def _synchronize(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)


def profile_updates(model, loader, optimizer, criterion, device, *, warmup=2, steps=10,
                    amp=False, amp_dtype=torch.bfloat16, grad_clip=1., on_step=None):
    """Time real temporary optimizer updates with explicit synchronized stages.

    Synchronization removes normal pipeline overlap. These are stage wall times,
    not an epoch-speed extrapolation or formal continued training.
    """
    if type(warmup) is not int or warmup < 0 or type(steps) is not int or steps < 1:
        raise ValueError('Use nonnegative warmup and positive measured update counts')
    device = torch.device(device)
    if amp and (device.type != 'cuda' or amp_dtype != torch.bfloat16):
        raise ValueError('The training timing policy uses BF16 on CUDA without a GradScaler')
    if not len(loader):
        raise ValueError('Cannot profile an empty training loader')
    was_training = model.training
    model.train()
    started = time.perf_counter()
    iterator_started = time.perf_counter()
    iterator = iter(loader)
    iterator_seconds = time.perf_counter()-iterator_started
    records, warmup_records = [], []
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    try:
        for index in range(warmup+steps):
            _synchronize(device)
            step_started = time.perf_counter()
            stage = time.perf_counter()
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            row = dict(loader_wait_seconds=time.perf_counter()-stage,
                       phase='warmup' if index < warmup else 'measured',
                       update=index+1, batch_size=len(batch['image']))
            stage = time.perf_counter()
            image = batch['image'].to(device, non_blocking=True)
            label = batch['label'].to(device, non_blocking=True)
            valid = batch['valid'].to(device, non_blocking=True)
            _synchronize(device)
            row['h2d_seconds'] = time.perf_counter()-stage
            stage = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            _synchronize(device)
            row['zero_grad_seconds'] = time.perf_counter()-stage
            stage = time.perf_counter()
            with torch.autocast(device_type=device.type, enabled=amp, dtype=amp_dtype):
                logits = model(image)
                losses = criterion(logits, label, valid)
            loss = losses['total']
            if not torch.isfinite(loss) or not torch.any((label != -100) & valid):
                raise ValueError('Timing updates require finite BCE and a nonempty valid labeled domain')
            _synchronize(device)
            row['forward_loss_seconds'] = time.perf_counter()-stage
            stage = time.perf_counter()
            loss.backward()
            if grad_clip is not None and float(grad_clip) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip), error_if_nonfinite=True)
            _synchronize(device)
            row['backward_clip_seconds'] = time.perf_counter()-stage
            stage = time.perf_counter()
            optimizer.step()
            _synchronize(device)
            row['optimizer_seconds'] = time.perf_counter()-stage
            row['step_wall_seconds'] = time.perf_counter()-step_started
            row['loss'] = float(loss.detach())
            measured_sum = sum(row[k] for k in ('loader_wait_seconds', 'h2d_seconds',
                'zero_grad_seconds', 'forward_loss_seconds', 'backward_clip_seconds', 'optimizer_seconds'))
            row['other_step_wall_seconds'] = max(0., row['step_wall_seconds']-measured_sum)
            (warmup_records if index < warmup else records).append(row)
            if on_step is not None:
                on_step(row)
            del image, label, valid, logits, losses, loss, batch
    finally:
        model.train(was_training)
        del iterator
    elapsed = time.perf_counter()-started
    keys = [k for k in records[0] if k.endswith('_seconds')]
    summary = {k: dict(mean=float(np.mean([r[k] for r in records])),
                      median=float(np.median([r[k] for r in records])),
                      total=float(sum(r[k] for r in records))) for k in keys}
    return dict(warmup_updates=warmup, measured_updates=steps, warmup_records=warmup_records,
                records=records, summary=summary, total_wall_seconds=elapsed,
                initial_iterator_creation_seconds=iterator_seconds,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                timing_domain='synchronized stage wall times; warmup/startup recorded separately; prefetch wait is observed wait, not total loader CPU work')


def profile_checkpoint_save(model, optimizer, directory):
    """Measure weight/optimizer serialization and fsync, then remove the artifact."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix='.timing-', suffix='.pt', delete=False) as stream:
            name = Path(stream.name)
            started = time.perf_counter()
            torch.save(dict(kind='temporary_timing_artifact_not_a_training_checkpoint',
                            model_state=model.state_dict(), optimizer_state=optimizer.state_dict()), stream)
            stream.flush()
            os.fsync(stream.fileno())
            elapsed = time.perf_counter()-started
        byte_count = name.stat().st_size
    finally:
        if name is not None:
            name.unlink(missing_ok=True)
    return dict(seconds=elapsed, bytes=byte_count, artifact_removed=True,
                scope='GPU-to-host serialization if applicable, weight and fresh-optimizer state writing, flush and fsync; not a reusable formal checkpoint')


class ValidationForwardTimer(torch.nn.Module):
    def __init__(self, model, device):
        super().__init__()
        self.model, self.device = model, torch.device(device)
        self.forward_seconds = 0.
        self.batches = 0

    def forward(self, image):
        _synchronize(self.device)
        started = time.perf_counter()
        result = self.model(image)
        _synchronize(self.device)
        self.forward_seconds += time.perf_counter()-started
        self.batches += 1
        return result


def profile_training(checkpoint, data, out, *, device='auto', trust_manifest=None,
                     num_workers=None, warmup=2, steps=10):
    """Opt-in timing only: temporary B8 updates, restored weights, complete val."""
    overall_started = time.perf_counter()
    state, config, device, identity = _prepare(checkpoint, data=data, device=device,
                                              trust_manifest=trust_manifest)
    config['training']['batch_size'] = 8
    if num_workers is not None:
        config['training']['num_workers'] = int(num_workers)
    runtime = configure_runtime(config, device)
    if device.type == 'cuda' and (not runtime['amp_enabled'] or runtime['amp_dtype'] != torch.bfloat16):
        raise ValueError('CUDA timing updates require the frozen BF16 training policy')
    model = load_model_weights(make_model(config, device), state).float()
    optimizer = build_optimizer(config, model, device)
    scheduler = build_scheduler(config, optimizer)  # Applies the recorded epoch-one warmup LR only.
    criterion = make_criterion(config, device)
    train = make_dataset(config, 'train', augment=True)
    val = make_dataset(config, 'val')
    if train.crop_size != 256 or val.crop_size != 256:
        raise ValueError('Timing must retain original 256-pixel training and validation contexts')
    train.set_epoch(1)
    generator = torch.Generator().manual_seed(int(config['training']['seed']))
    train_loader = make_loader(config, train, shuffle=True, generator=generator)
    setup_seconds = time.perf_counter()-overall_started
    out = Path(out)
    report = dict(kind='supplement_training_profile', status='running', checkpoint_sha256=state['_checkpoint_sha256'],
                  model=config['model'], checkpoint_seed=config['training']['seed'],
                  formal_training_performed=False, timing_optimizer_updates_performed=True,
                  optimizer_state_resumed=False, test_evaluated=False,
                  protocol='Temporary B8 timing updates only; original BF16/BCE/AdamW/clip controls; restore original validation-selected weights before full validation timing. No model selection.',
                  setup_seconds=setup_seconds, data_identity=identity,
                  training_config=config['training'], objective=config.get('loss'),
                  initial_learning_rates=scheduler.get_last_lr(),
                  execution=execution_identity(device, runtime['amp_enabled'], amp_dtype=runtime['amp_dtype']))
    save_json(out/'manifest.json', report)
    def progress(row):
        print(json.dumps(dict(kind='training_profile_progress', phase=row['phase'], update=row['update'],
                              step_wall_seconds=row['step_wall_seconds'])), flush=True)
    report['updates'] = profile_updates(model, train_loader, optimizer, criterion, device,
        warmup=warmup, steps=steps, amp=runtime['amp_enabled'], amp_dtype=runtime['amp_dtype'],
        grad_clip=config['training'].get('grad_clip', 1.), on_step=progress)
    _synchronize(device)
    report['checkpoint_save'] = profile_checkpoint_save(model, optimizer, out)
    optimizer.zero_grad(set_to_none=True)
    load_model_weights(model, state)
    model.eval()
    timer = ValidationForwardTimer(model, device)
    _synchronize(device)
    started = time.perf_counter()
    metrics = evaluate(timer, make_loader(config, val), device, threshold=THRESHOLD)
    _synchronize(device)
    elapsed = time.perf_counter()-started
    if not metrics['complete'] or metrics['evaluated_samples'] != len(val):
        raise ValueError('Validation timing must cover the entire original validation split')
    report['validation'] = dict(complete=True, samples=len(val), batches=timer.batches,
        full_validation_and_mosaic_wall_seconds=elapsed,
        synchronized_model_forward_seconds=timer.forward_seconds,
        nonforward_wall_seconds=max(0., elapsed-timer.forward_seconds), threshold=THRESHOLD,
        weights_restored_before_validation=True,
        scope='Complete original FP32 validation including loader, transfer, event probability fusion and metrics. Nonforward remainder includes I/O/transfer/metrics/synchronization, not isolated mosaic CPU time.')
    report['total_wall_seconds'] = time.perf_counter()-overall_started
    report['cache_scope'] = 'One fresh optimizer/worker; two default warmup updates; measured wait reflects OS cache and DataLoader prefetch. Disk cache is not flushed. Synchronized stages inhibit normal overlap.'
    report['status'] = 'complete'
    save_json(out/'training_profile.json', report)
    save_json(out/'manifest.json', report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('stress', 'efficiency'), default='stress')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--resources-only', action='store_true', help='Run the twelve resource cases instead of input stress evaluations')
    modes.add_argument('--profile-training', action='store_true', help='Opt-in temporary B8 update/validation/save timing; never formal continued training')
    parser.add_argument('--checkpoint')
    parser.add_argument('--trust-manifest', help='Explicit trusted SHA manifest; unknown pickle files remain rejected')
    parser.add_argument('--data', '--data-root', dest='data', help='Prepared dataset root; runtime relocation preserves verified bytes/splits')
    parser.add_argument('--split-dir')
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='test')
    parser.add_argument('--out', '--output', dest='out', help='External output directory; atomic per-condition JSON receipts')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--conditions', nargs='+', help='Registered condition names; default all 23')
    parser.add_argument('--list-conditions', action='store_true')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--num-workers', type=int, default=0)
    parser.add_argument('--corruption-seed', type=int, default=CORRUPTION_SEED)
    parser.add_argument('--cache-base', action='store_true', help='Reuse normalized observed patches in RAM; requires zero workers')
    parser.add_argument('--observed-export', help='Matching supplement_evidence export directory; avoids repeated observed inference')
    parser.add_argument('--resume', action='store_true', help='Reuse only exact complete condition receipts')
    parser.add_argument('--resource-cases', nargs='+', help='Fixed case strings, e.g. 1x256 8x1024; default all twelve')
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--repeats', type=int, default=30)
    parser.add_argument('--profile-num-workers', type=int, help='Training timing workers; default keeps the recorded training value')
    parser.add_argument('--profile-warmup', type=int, default=2)
    parser.add_argument('--profile-steps', type=int, default=10)
    args = parser.parse_args(argv)
    if args.list_conditions:
        print(json.dumps(condition_catalog(), indent=2))
        return
    if not args.checkpoint or not args.out:
        parser.error('--checkpoint and --out are required')
    if args.profile_training:
        if args.mode != 'stress':
            parser.error('--profile-training cannot be combined with --mode efficiency')
        if not args.data:
            parser.error('--data-root is required for training timing')
        return profile_training(args.checkpoint, args.data, args.out, device=args.device,
            trust_manifest=args.trust_manifest, num_workers=args.profile_num_workers,
            warmup=args.profile_warmup, steps=args.profile_steps)
    if args.mode == 'stress' and not args.resources_only:
        if not args.data:
            parser.error('--data is required for stress evaluation')
        return run_stress(args.checkpoint, args.data, args.split, args.out,
                          conditions=args.conditions, device=args.device, batch_size=args.batch_size,
                          num_workers=args.num_workers, corruption_seed=args.corruption_seed,
                          cache_base=args.cache_base, observed_export=args.observed_export,
                          split_dir=args.split_dir, resume=args.resume, trust_manifest=args.trust_manifest)
    try:
        cases = tuple(tuple(map(int, x.split('x'))) for x in args.resource_cases) if args.resource_cases else RESOURCE_CASES
    except ValueError:
        parser.error('--resource-cases must use batchxsize, e.g. 1x256')
    return benchmark_checkpoint(args.checkpoint, args.out, device=args.device,
                                cases=cases, warmup=args.warmup, repeats=args.repeats,
                                input_seed=args.corruption_seed, trust_manifest=args.trust_manifest)


if __name__ == '__main__':
    main()
