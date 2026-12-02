"""Paired Sentinel-2 patches with one shared, explicit observation mask."""
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine
import torch
from torch.utils.data import Dataset

from .integrity import OPTICAL_BANDS, ROLES, audit_split, dataset_path, validate_manifest
from .prior_exposure import (PRIOR_EXPOSURES, TRAIN_NEUTRAL_SUSCEPTIBILITY,
                             drop_training_prior, expose_prior,
                             validate_training_prior_dropout_probability)


def normalize_optical(image, valid, normalization='per_patch_minmax'):
    """Keep byte 0/255 observations and use only the supplied valid domain."""
    image = np.asarray(image).astype(np.float32)
    valid = np.asarray(valid, dtype=bool)
    if image.shape != (6, *valid.shape) or not np.isfinite(image[:, valid]).all():
        raise ValueError('Expected six aligned finite optical bands')
    if normalization == 'uint8_scale':
        image /= 255.0
    elif normalization == 'per_patch_minmax':
        for band in image:
            values = band[valid]
            if values.size:
                low, high = values.min(), values.max()
                if high > low:
                    band -= low
                    band /= high - low
                else:
                    band.fill(0.5)
    else:
        raise ValueError('normalization must be per_patch_minmax or uint8_scale')
    image[:, ~valid] = 0
    return image


class LandslideDataset(Dataset):
    def __init__(self, root, split='train', split_dir=None, in_channels=13,
                 augment=False, seed=42, normalization='per_patch_minmax',
                 prior_mode='observed', neutral_susceptibility_value=0.27659374797433367,
                 susceptibility_exposure=None, training_prior_dropout_probability=0.0,
                 require_disjoint_patches=False):
        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.in_channels = int(in_channels)
        self.augment = bool(augment)
        self.seed, self.epoch = int(seed), 0
        self.normalization = normalization
        self.prior_mode = prior_mode
        self.training_prior_dropout_probability = validate_training_prior_dropout_probability(
            training_prior_dropout_probability)
        if susceptibility_exposure is not None and susceptibility_exposure not in PRIOR_EXPOSURES:
            raise ValueError('susceptibility_exposure must be observed, neutral or shuffled')
        if prior_mode == 'neutral' and susceptibility_exposure not in (None, 'observed', 'neutral'):
            raise ValueError('Neutral prior_mode cannot be combined with shuffled exposure')
        self.prior_exposure = (susceptibility_exposure or 'observed') if prior_mode == 'observed' else 'neutral'
        self.susceptibility_exposure = self.prior_exposure
        self._explicit_prior_exposure = susceptibility_exposure is not None
        self.neutral_susceptibility_value = float(neutral_susceptibility_value)
        if prior_mode not in ('observed', 'neutral'):
            raise ValueError('prior_mode must be observed or neutral')
        if prior_mode == 'neutral' and in_channels != 13:
            raise ValueError('A neutral placeholder requires a 13-channel tensor')
        if self.prior_exposure != 'observed' and in_channels != 13:
            raise ValueError('Susceptibility exposure controls require the same 13-channel tensor')
        if not np.isfinite(self.neutral_susceptibility_value) or not 0 <= self.neutral_susceptibility_value <= 1:
            raise ValueError('neutral_susceptibility_value must be finite in 0..1')
        if (self.training_prior_dropout_probability > 0
                and self.neutral_susceptibility_value != TRAIN_NEUTRAL_SUSCEPTIBILITY):
            raise ValueError('Training prior dropout uses the fixed train-only susceptibility mean')
        if split not in ('train', 'val', 'test', 'full'):
            raise ValueError(f'Unknown split: {split}')
        if in_channels not in (12, 13):
            raise ValueError('Use 12 optical channels or 13 optical + susceptibility channels')
        if augment and split != 'train':
            raise ValueError('Augmentation is restricted to training')
        if normalization not in ('per_patch_minmax', 'uint8_scale'):
            raise ValueError('normalization must be per_patch_minmax or uint8_scale')
        manifest = json.loads((self.root / 'manifest.json').read_text(encoding='utf-8'))
        lookup = validate_manifest(manifest)
        self.crop_size = manifest['crop_size']
        summaries = json.loads((self.root / 'event_summary.json').read_text(encoding='utf-8'))
        self.event_summaries = {row['event']: row for row in summaries}
        if len(self.event_summaries) != len(summaries) or set(self.event_summaries) != {r['event'] for r in lookup.values()}:
            raise ValueError('event_summary.json events differ from manifest')
        for row in lookup.values():
            summary = self.event_summaries[row['event']]
            if row['row'] + self.crop_size > summary['height'] or row['col'] + self.crop_size > summary['width']:
                raise ValueError(f'Patch is outside event bounds: {row["id"]}')
            for role in ROLES:
                self.path(row, role)
        lists = Path(split_dir).expanduser().resolve() if split_dir else self.root / 'splits/joint'
        self.split_dir = lists
        self.split_audit = None
        if split == 'full':
            self.rows = list(lookup.values())
        else:
            self.split_audit = audit_split(self.root, lists, manifest,
                                           require_disjoint_patches=require_disjoint_patches)
            memberships = self.split_audit.pop('memberships')
            self.rows = [lookup[x] for x in memberships[split]]
        self.by_id = {r['id']: r for r in self.rows}

    def __len__(self):
        return len(self.rows)

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def path(self, row, role):
        return dataset_path(self.root, row['paths'][role])

    def read(self, row, role):
        with rasterio.open(self.path(row, role)) as src:
            expected_count = 6 if role in ('before', 'after') else 1
            expected_dtype = 'float32' if role == 'susceptibility' else 'uint8'
            expected_bands = OPTICAL_BANDS if expected_count == 6 else (role,)
            if src.shape != (self.crop_size, self.crop_size) or src.count != expected_count:
                raise ValueError(f'Unexpected {role} shape or band count: {row["id"]}')
            if any(dtype != expected_dtype for dtype in src.dtypes):
                raise ValueError(f'Unexpected {role} dtype: {row["id"]}; expected {expected_dtype}')
            if src.descriptions != expected_bands:
                raise ValueError(f'Unexpected {role} band order/descriptions: {row["id"]}')
            summary = self.event_summaries[row['event']]
            expected_transform = Affine(*summary['transform'][:6]) * Affine.translation(row['col'], row['row'])
            if src.crs != CRS.from_user_input(summary['crs']) or not np.allclose(tuple(src.transform), tuple(expected_transform), rtol=0, atol=1e-6):
                raise ValueError(f'Misaligned {role} CRS or transform: {row["id"]}')
            return src.read()

    def _normalize(self, image, valid):
        return normalize_optical(image, valid, self.normalization)

    def __getitem__(self, index):
        row = self.rows[index]
        raw_valid = self.read(row, 'valid')[0]
        if not np.isin(raw_valid, (0, 1)).all():
            raise ValueError(f'Non-binary valid mask: {row["id"]}')
        valid = raw_valid.astype(bool)
        if not valid.any():
            raise ValueError(f'No valid pixels: {row["id"]}')
        if 'valid_pixels' in row and int(valid.sum()) != row['valid_pixels']:
            raise ValueError(f'Manifest valid_pixels differs from raster: {row["id"]}')
        inputs = [self._normalize(self.read(row, role), valid) for role in ('before', 'after')]
        observed_prior = None
        if self.in_channels == 13:
            # The neutral placeholder preserves missing-data geometry without
            # reading observed prior values. Explicit exposure controls retain
            # observed P separately for diagnostics below.
            prior = (np.full((1, *valid.shape), self.neutral_susceptibility_value, dtype=np.float32)
                     if self.prior_mode == 'neutral' else
                     self.read(row, 'susceptibility').astype(np.float32))
            if prior.shape != (1, *valid.shape):
                raise ValueError('Expected one susceptibility channel')
            values = prior[:, valid]
            if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
                raise ValueError('Susceptibility must lie in 0..1 on valid pixels')
            prior[:, ~valid] = 0
            if self._explicit_prior_exposure and self.prior_mode == 'observed':
                # Keep the observed prior separate from the selected model input.
                # Evaluation's read(..., 'susceptibility') remains raw and thus
                # independent of neutral/shuffled exposure.
                observed_prior = prior.copy()
                prior = expose_prior(prior, valid, self.prior_exposure,
                                     self.neutral_susceptibility_value)
            if (self.augment and self.split == 'train'
                    and self.training_prior_dropout_probability > 0
                    and drop_training_prior(row['id'], self.seed, self.epoch,
                                            self.training_prior_dropout_probability)):
                # Preserve the separately retained observed P and the external
                # valid mask. This is a training intervention, not a relabeling
                # of the observed/neutral/shuffled experimental exposure.
                prior = expose_prior(prior, valid, 'neutral', self.neutral_susceptibility_value)
            inputs.append(prior)
        image = np.concatenate(inputs)
        raw_label = self.read(row, 'label')[0]
        if not np.isin(raw_label, (0, 1)).all() or raw_label.shape != valid.shape:
            raise ValueError('Expected aligned binary labels')
        label = raw_label.astype(np.int64)
        # Stored positive counts use the full crop, rather than the valid-only
        # denominator. Preserve that source convention while checking truth.
        if 'positive_pixels' in row and int(raw_label.sum()) != row['positive_pixels']:
            raise ValueError(f'Manifest positive_pixels differs from raster: {row["id"]}')
        label[~valid] = -100
        if self.augment:
            rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.epoch, index]))
            rotations, flip = int(rng.integers(4)), bool(rng.integers(2))
            def geometry(a):
                a = np.rot90(a, rotations, axes=(-2, -1))
                return np.flip(a, axis=-1) if flip else a
            image, label, valid = map(geometry, (image, label, valid))
            if observed_prior is not None:
                observed_prior = geometry(observed_prior)
        result = {
            'image': torch.from_numpy(np.ascontiguousarray(image)),
            'label': torch.from_numpy(np.ascontiguousarray(label)),
            'valid': torch.from_numpy(np.ascontiguousarray(valid)),
            'id': row['id'], 'event': row['event'],
            'origin_rc': torch.tensor([row['row'], row['col']], dtype=torch.int64),
        }
        if observed_prior is not None:
            result['observed_susceptibility'] = torch.from_numpy(np.ascontiguousarray(observed_prior))
        return result
