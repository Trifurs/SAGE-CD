"""Label-free, windowed inference with disk-backed overlap averaging."""
from contextlib import ExitStack
import hashlib
import math
from pathlib import Path
import shutil
import tempfile

import numpy as np
import rasterio
from rasterio.windows import Window
import torch

from datasets.integrity import OPTICAL_BANDS
from datasets.landslide_dataset import normalize_optical
from datasets.prior_exposure import (
    PRIOR_EXPOSURES, TRAIN_NEUTRAL_SUSCEPTIBILITY, expose_prior,
)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def axis_starts(length, tile_size, stride):
    if not 1 <= stride <= tile_size:
        raise ValueError('stride must be between 1 and tile_size')
    if length <= tile_size:
        return [0]
    steps = math.ceil((length - tile_size) / stride)
    return np.rint(np.linspace(0, length - tile_size, steps + 1)).astype(int).tolist()


def output_profile(source, dtype, nodata):
    return dict(driver='GTiff', width=source.width, height=source.height, count=1,
                dtype=dtype, nodata=nodata, crs=source.crs, transform=source.transform,
                compress='deflate', BIGTIFF='IF_SAFER', tiled=True,
                blockxsize=256, blockysize=256)


@torch.inference_mode()
def predict_rasters(model, device, *, before, after, valid, susceptibility=None,
                    in_channels=13, normalization='per_patch_minmax', output,
                    tile_size=256, stride=96, batch_size=1, threshold=0.5,
                    assume_band_order=False, susceptibility_exposure='observed',
                    neutral_susceptibility_value=TRAIN_NEUTRAL_SUSCEPTIBILITY):
    """Predict new aligned UInt8 imagery without any labels or training root.

    The explicit valid raster is authoritative, as in training; byte 0/255 are
    never inferred to mean missing. Overlap sums/counts are temporary memmaps,
    and final writes use fixed-size windows rather than scene-sized arrays.
    """
    if tile_size != 256:
        raise ValueError('Use the trained 256-pixel patch size; arbitrary context sizes are not equivalent')
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError('threshold must be finite in [0,1]')
    if in_channels not in (12, 13):
        raise ValueError('in_channels must be 12 or 13')
    if normalization not in ('per_patch_minmax', 'uint8_scale'):
        raise ValueError('normalization must be per_patch_minmax or uint8_scale')
    if susceptibility_exposure not in PRIOR_EXPOSURES:
        raise ValueError('susceptibility_exposure must be observed, neutral or shuffled')
    if in_channels == 12 and susceptibility_exposure != 'observed':
        raise ValueError('Susceptibility exposure controls require a 13-channel tensor')
    if (susceptibility_exposure == 'neutral'
            and (not math.isfinite(neutral_susceptibility_value)
                 or neutral_susceptibility_value != TRAIN_NEUTRAL_SUSCEPTIBILITY)):
        raise ValueError('Neutral exposure uses the fixed train-only susceptibility mean')
    if in_channels == 13 and susceptibility_exposure != 'neutral' and not susceptibility:
        raise ValueError('13-channel inference requires --susceptibility')
    if in_channels == 12 and susceptibility:
        raise ValueError('12-channel inference does not consume susceptibility; provide only the shared valid raster')
    paths = {name: Path(path).expanduser().resolve() for name, path in
             dict(before=before, after=after, valid=valid, susceptibility=susceptibility).items() if path}
    before_stats = {name: (path.stat().st_size, path.stat().st_mtime_ns) for name, path in paths.items()}
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        sources = {name: stack.enter_context(rasterio.open(path)) for name, path in paths.items()}
        reference = sources['before']
        if reference.crs is None or abs(reference.transform.determinant) == 0:
            raise ValueError('Input imagery requires a valid CRS and nonsingular transform')
        for name, src in sources.items():
            count = 6 if name in ('before', 'after') else 1
            dtype = 'float32' if name == 'susceptibility' else 'uint8'
            if src.count != count or any(d != dtype for d in src.dtypes):
                raise ValueError(f'Expected {count} {dtype} bands in {name}')
            if src.shape != reference.shape or src.crs != reference.crs or not np.allclose(tuple(src.transform), tuple(reference.transform), rtol=0, atol=1e-6):
                raise ValueError(f'{name} raster grid is not aligned with before imagery')
            if name in ('before', 'after') and src.descriptions != OPTICAL_BANDS:
                if not (assume_band_order and all(value is None for value in src.descriptions)):
                    raise ValueError(f'{name} must declare B2/B3/B4/B8/B11/B12; --assume-band-order permits missing descriptions only')
        height, width = reference.shape
        # Reserve sum/count plus worst-case uncompressed probability/binary TIFF.
        required_bytes = height * width * 14 + 1024 * 1024
        if shutil.disk_usage(output).free < required_bytes:
            raise OSError(f'Insufficient scratch/output disk space; need at least {required_bytes} bytes')
        input_receipt = {name: dict(path=str(path), sha256=file_sha256(path)) for name, path in paths.items()}
        starts_r, starts_c = axis_starts(height, tile_size, stride), axis_starts(width, tile_size, stride)
        attempted = predicted = skipped_invalid = 0
        model.eval()
        with tempfile.TemporaryDirectory(prefix='.overlap-', dir=output) as scratch, ExitStack() as mappings:
            sums = np.memmap(Path(scratch) / 'sum.bin', mode='w+', dtype='float32', shape=(height, width))
            counts = np.memmap(Path(scratch) / 'count.bin', mode='w+', dtype='uint32', shape=(height, width))
            mappings.callback(sums._mmap.close)
            mappings.callback(counts._mmap.close)
            pending = []

            def flush():
                nonlocal predicted
                if not pending:
                    return
                images = torch.from_numpy(np.stack([row[0] for row in pending])).to(device)
                logits = model(images)
                expected = (len(pending), 1, tile_size, tile_size)
                if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != expected:
                    raise ValueError(f'Model output must be a logits Tensor with shape {expected}')
                for logit, (_, _, _, mask) in zip(logits[:, 0], pending):
                    h, w = mask.shape
                    observed = logit[:h, :w][torch.as_tensor(mask, device=logit.device)]
                    if not torch.isfinite(observed).all():
                        raise ValueError('Model returned nonfinite logits on valid pixels')
                probabilities = logits.float().sigmoid()[:, 0].cpu().numpy()
                for probability, (_, r, c, mask) in zip(probabilities, pending):
                    h, w = mask.shape
                    probability = probability[:h, :w]
                    if not np.isfinite(probability[mask]).all():
                        raise ValueError('Model returned nonfinite valid probabilities')
                    area = np.s_[r:r+h, c:c+w]
                    sums[area] += np.where(mask, probability, 0)
                    counts[area] += mask.astype(np.uint32)
                    predicted += 1
                pending.clear()

            for r in starts_r:
                for c in starts_c:
                    attempted += 1
                    h, w = min(tile_size, height-r), min(tile_size, width-c)
                    window = Window(c, r, w, h)
                    raw_valid = sources['valid'].read(1, window=window)
                    if not np.isin(raw_valid, (0, 1)).all():
                        raise ValueError('valid raster must contain only 0/1')
                    mask = raw_valid.astype(bool)
                    if not mask.any():
                        skipped_invalid += 1
                        continue
                    inputs = [normalize_optical(sources[name].read(window=window), mask, normalization)
                              for name in ('before', 'after')]
                    if in_channels == 13:
                        if susceptibility_exposure == 'neutral':
                            # A neutral deployment needs only the same external
                            # observation domain, never actual prior values.
                            prior = expose_prior(np.zeros((1, h, w), np.float32), mask,
                                                 'neutral', neutral_susceptibility_value)
                        else:
                            prior = sources['susceptibility'].read(window=window)
                            if not np.isfinite(prior[:, mask]).all() or ((prior[:, mask] < 0) | (prior[:, mask] > 1)).any():
                                raise ValueError('Susceptibility must lie in [0,1] on the supplied valid domain')
                            prior[:, ~mask] = 0
                            if susceptibility_exposure == 'shuffled':
                                prior = expose_prior(prior, mask, 'shuffled',
                                                     neutral_susceptibility_value)
                        inputs.append(prior)
                    image = np.concatenate(inputs)
                    if h < tile_size or w < tile_size:
                        image = np.pad(image, ((0,0), (0,tile_size-h), (0,tile_size-w)), mode='edge')
                    pending.append((np.ascontiguousarray(image), r, c, mask))
                    if len(pending) == batch_size:
                        flush()
            flush()
            if not predicted:
                raise ValueError('The supplied valid raster contains no observed pixels; no prediction was produced')
            probability_path, binary_path = output / 'probability.tif', output / 'binary.tif'
            total_valid = 0
            with rasterio.open(probability_path, 'w', **output_profile(reference, 'float32', -9999)) as prob_dst, \
                    rasterio.open(binary_path, 'w', **output_profile(reference, 'uint8', 255)) as binary_dst:
                for r in range(0, height, tile_size):
                    for c in range(0, width, tile_size):
                        h, w = min(tile_size, height-r), min(tile_size, width-c)
                        area = np.s_[r:r+h, c:c+w]
                        covered = counts[area] > 0
                        total_valid += int(covered.sum())
                        probability = np.divide(sums[area], counts[area],
                                                out=np.full((h,w), -9999, dtype=np.float32), where=covered)
                        window = Window(c, r, w, h)
                        prob_dst.write(probability, 1, window=window)
                        binary_dst.write(np.where(covered, probability >= threshold, 255).astype('uint8'), 1, window=window)
            # Explicitly close mappings before scratch cleanup (also portable to Windows).
            sums.flush()
            counts.flush()
        after_stats = {name: (path.stat().st_size, path.stat().st_mtime_ns) for name, path in paths.items()}
        if after_stats != before_stats:
            raise RuntimeError('An input raster changed during prediction; output is not publishable')
        return dict(mode='unlabeled_rasters', inputs=input_receipt, shape=[height,width],
                    source_channels=in_channels, tile_size=tile_size, maximum_stride=stride,
                    windows=attempted, predicted_windows=predicted, skipped_invalid_windows=skipped_invalid,
                    valid_pixels=total_valid, probability_nodata=-9999, binary_nodata=255,
                    normalization=normalization, overlap_aggregation='mean probabilities before threshold',
                    edge_policy='anchor both ends, evenly distribute starts; replicate context only for scenes smaller than 256',
                    susceptibility_exposure=susceptibility_exposure,
                    susceptibility_values_used=in_channels == 13 and susceptibility_exposure != 'neutral',
                    neutral_susceptibility_value=(neutral_susceptibility_value
                                                 if susceptibility_exposure == 'neutral' else None),
                    training_prior_dropout_applied=False,
                    threshold=threshold, complete=True, labels_used=False)
