"""Atomic georeferenced export for prepared patches or new unlabeled rasters."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from itertools import islice
import os
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4

import numpy as np
import rasterio
from rasterio.transform import Affine
import torch

from utils.engine import (make_dataset, make_loader, make_model, read_checkpoint, validate_checkpoint,
                    execution_identity, backend_identity)
from metrics import MosaicAccumulator
from utils.raster_inference import predict_rasters, file_sha256
from utils import load_config, resolve_device, save_json, config_hash, seed_everything
from metrics import BinaryMetrics
from utils.engine import inference_config
from utils.checkpoint import load_model_weights
from utils.optim import configure_runtime
from utils.progress import ProgressLoader
from utils.paths import PROJECT_ROOT, DEFAULT_CHECKPOINT, DEFAULT_OUTPUT_ROOT
from datasets.prior_exposure import TRAIN_NEUTRAL_SUSCEPTIBILITY


def prediction_implementation(fast=False):
    files = ('predict.py','utils/raster_inference.py','models/sage_cd.py','models/components.py')
    if fast:
        files += ('models/inference.py',)
    return {name: file_sha256(PROJECT_ROOT / name) for name in files}


def prediction_output_path(checkpoint, output=None):
    if output is not None:
        return Path(output).expanduser().resolve()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ') + '-' + uuid4().hex[:8]
    return DEFAULT_OUTPUT_ROOT / 'predictions' / stamp


def raw_input_control(config):
    """Match make_dataset's tensor/exposure mapping for label-free deployment."""
    data = config['data']
    source_channels = int(config['model']['in_channels'])
    if source_channels != 13:
        raise ValueError('Final release uses 13 tensor slots and explicit prior exposure')
    exposure = data.get('susceptibility_exposure') or 'observed'
    return dict(in_channels=source_channels,
                susceptibility_exposure=exposure,
                neutral_susceptibility_value=data.get('neutral_susceptibility_value',
                                                      TRAIN_NEUTRAL_SUSCEPTIBILITY))


@contextmanager
def atomic_output_directory(output):
    """Publish only a complete run, preserving existing nonempty directories."""
    output = Path(output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f'Prediction directory is not empty: {output}; choose a fresh directory')
    staging = Path(tempfile.mkdtemp(prefix='.' + output.name + '.pending-', dir=output.parent))
    try:
        yield staging
        # POSIX directory rename also refuses a target concurrently made nonempty.
        os.rename(staging, output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def export(path, probability, valid, profile, threshold):
    path = Path(path)
    probability = np.asarray(probability)
    valid = np.asarray(valid, dtype=bool)
    BinaryMetrics(threshold).update(probability, np.where(valid, 0, -100))
    if probability.shape != valid.shape:
        raise ValueError('Prediction and valid mask shapes differ')
    path.parent.mkdir(parents=True, exist_ok=True)
    base = dict(driver='GTiff', count=1, height=probability.shape[0], width=probability.shape[1],
                crs=profile['crs'], transform=profile['transform'], compress='deflate', BIGTIFF='IF_SAFER')
    with rasterio.open(path, 'w', **base, dtype='float32', nodata=-9999.0) as dst:
        dst.write(np.where(valid, probability, -9999).astype(np.float32), 1)
    with rasterio.open(path.with_name(path.stem + '_binary.tif'), 'w', **base, dtype='uint8', nodata=255) as dst:
        dst.write(np.where(valid, probability >= threshold, 255).astype(np.uint8), 1)


@torch.inference_mode()
def predict_prepared(model, dataset, loader, device, output, threshold, max_batches=None, mosaic_enabled=True):
    if max_batches is not None and (type(max_batches) is not int or max_batches < 1):
        raise ValueError('max_batches must be a positive integer')
    output = Path(output)
    mosaic = MosaicAccumulator(dataset, threshold) if mosaic_enabled else None
    seen = set()
    observed = ProgressLoader(loader, desc='predict', max_batches=max_batches)
    batches = observed if max_batches is None else islice(observed, max_batches)
    for batch in batches:
        images = batch['image'].to(device)
        logits = model(images)
        if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (images.shape[0], 1, *images.shape[-2:]):
            raise ValueError('Model output shape differs from input patch grid')
        valid, labels = batch['valid'].numpy(), batch['label'].numpy()
        if valid.shape != (images.shape[0], *images.shape[-2:]) or labels.shape != valid.shape or len(batch['id']) != len(images):
            raise ValueError('Prediction sample IDs, masks and labels must match the image batch grid')
        if not np.array_equal(valid, labels != -100):
            raise ValueError('Prediction valid mask and ignored label domain disagree')
        if not torch.isfinite(logits[:, 0][torch.as_tensor(valid, dtype=torch.bool, device=logits.device)]).all():
            raise ValueError('Model returned nonfinite logits on valid pixels')
        probabilities = logits.float().sigmoid()[:, 0].cpu().numpy()
        for sample_id, probability, valid, label in zip(batch['id'], probabilities, valid, labels):
            if sample_id not in dataset.by_id or sample_id in seen:
                raise ValueError(f'Unknown or duplicate prediction ID: {sample_id}')
            seen.add(sample_id)
            row = dataset.by_id[sample_id]
            with rasterio.open(dataset.path(row, 'before')) as src:
                profile = src.profile
            export(output / 'patches' / f'{sample_id}.tif', probability, valid, profile, threshold)
            if mosaic is not None:
                mosaic.update(sample_id, probability, label)
    complete = seen == set(dataset.by_id)
    if max_batches is None and not complete:
        raise RuntimeError('Full prediction omitted selected dataset patches')
    if mosaic is not None:
        summaries = {r['event']: r for r in json.loads((dataset.root / 'event_summary.json').read_text())}
        for event, probability, label, covered in mosaic.probabilities():
            if covered.any():
                origin_r, origin_c, _, _ = mosaic.extents[event]
                profile = dict(crs=summaries[event]['crs'], transform=Affine(*summaries[event]['transform'][:6]) * Affine.translation(origin_c, origin_r))
                export(output / 'mosaics' / f'{event}.tif', probability, covered, profile, threshold)
    return dict(mode='prepared_patches', predicted_samples=len(seen), total_samples=len(dataset),
                complete=complete, labels_used=True, probability_nodata=-9999, binary_nodata=255,
                domain='valid union of selected prepared patches', mosaic_aggregation='mean probability before threshold')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--checkpoint', default=str(DEFAULT_CHECKPOINT))
    parser.add_argument('--split', choices=['train', 'val', 'test', 'full'], default='test')
    parser.add_argument('--output', help='Destination; default: a unique predictions directory under the external SAGE-CD result root')
    parser.add_argument('--device')
    parser.add_argument('--no-mosaic', action='store_true')
    parser.add_argument('--max-batches', type=int)
    parser.add_argument('--allow-incomplete-checkpoint', action='store_true')
    parser.add_argument('--fast-inference', action='store_true',
                        help='Opt in to the audited direct-Jacobi backend for the full SAGE-CD model; evaluation only')
    parser.add_argument('--before', help='New unlabeled six-band before GeoTIFF')
    parser.add_argument('--after', help='Matching after GeoTIFF')
    parser.add_argument('--valid', help='Explicit joint 0/1 observation mask for new imagery')
    parser.add_argument('--susceptibility', help='Matching Float32 prior; optional for a configured neutral exposure')
    parser.add_argument('--stride', type=int, default=96)
    parser.add_argument('--assume-band-order', action='store_true', help='Only allow missing band descriptions, assuming B2/B3/B4/B8/B11/B12')
    args = parser.parse_args(argv)
    raw = any((args.before, args.after, args.valid, args.susceptibility))
    if raw and not all((args.before, args.after, args.valid)):
        parser.error('New imagery requires --before, --after and --valid together')
    if raw and (args.max_batches is not None or args.no_mosaic):
        parser.error('Raw raster inference writes complete scenes; --max-batches/--no-mosaic are for prepared data')
    if args.max_batches is not None and args.max_batches < 1:
        parser.error('--max-batches must be positive')
    return args, raw


@torch.inference_mode()
def main(argv=None):
    args, raw = parse_args(argv)
    checkpoint, checkpoint_sha256 = read_checkpoint(args.checkpoint, return_digest=True)
    config = inference_config(checkpoint, args.config)
    seed_everything(config['training']['seed'])
    training_complete = checkpoint['selection_run']['status'] == 'complete'
    if (checkpoint.get('incomplete_smoke') or not training_complete) and not args.allow_incomplete_checkpoint:
        raise ValueError('Checkpoint training/model selection is incomplete; explicitly allow only for pipeline verification')
    validate_checkpoint(checkpoint, config, verify_data=not raw)
    threshold = float(checkpoint['threshold'])
    BinaryMetrics(threshold)
    device = resolve_device(args.device or config['training']['device'])
    config['training']['device'] = str(device)
    configure_runtime(config,device)
    model = make_model(config, device)
    load_model_weights(model, checkpoint)
    model.eval()
    inference_backend = ('original_coupled' if config['model']['name'] == 'sage_cd'
                         else 'original_model')
    if args.fast_inference:
        from models import FastSAGECDInference
        # The adapter's exact-type and eval guards reject ablations, unrelated
        # models and training use. We retain the checkpoint's original weights.
        model = FastSAGECDInference(model)
        inference_backend = 'direct_jacobi'
    output = prediction_output_path(args.checkpoint, args.output)
    print(f'Prediction output: {output}', flush=True)
    incomplete = bool(checkpoint.get('incomplete_smoke')) or not training_complete or args.max_batches is not None
    with atomic_output_directory(output) as staging:
        if raw:
            report = predict_rasters(
                model, device, before=args.before, after=args.after, valid=args.valid,
                susceptibility=args.susceptibility, **raw_input_control(config),
                normalization=config['data'].get('normalization', 'per_patch_minmax'),
                output=staging, stride=args.stride, batch_size=config['training']['batch_size'],
                threshold=threshold, assume_band_order=args.assume_band_order)
        else:
            dataset = make_dataset(config, args.split)
            loader = make_loader(config, dataset)
            report = predict_prepared(model, dataset, loader, device, staging, threshold,
                                      max_batches=args.max_batches, mosaic_enabled=not args.no_mosaic)
        report.update(checkpoint=str(Path(args.checkpoint).resolve()), checkpoint_sha256=checkpoint_sha256,
                      threshold=threshold, checkpoint_epoch=checkpoint['epoch'],
                      complete=report['complete'] and not incomplete, incomplete_smoke=incomplete,
                      source_complete=report['complete'], split=None if raw else args.split,
                      source_training_signature_digest=config_hash(checkpoint['signature']),
                      selection_run=checkpoint['selection_run'], model=config['model'],
                      prediction_implementation=prediction_implementation(args.fast_inference),
                      inference_backend=inference_backend,
                      prior_diagnostics_available=(not args.fast_inference
                                                   and hasattr(model, 'last_prior_diagnostics')),
                      device=str(device), execution=execution_identity(device, False),
                      backend=backend_identity(config['model']['name']))
        if args.fast_inference:
            report['prior_diagnostics_note'] = ('Unavailable in the direct-Jacobi backend: '
                                                'the separate optical and prior-difference states are not computed.')
        save_json(staging / 'prediction.json', report)
    return report


if __name__ == '__main__':
    main()
