"""Regression checks for final data, masks, normalization and input controls."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.warp import transform as project_coordinates
import torch

from datasets.integrity import OPTICAL_BANDS, audit_split, verify_dataset_snapshot
from datasets import LandslideDataset, normalize_optical
from datasets.prior_exposure import (TRAIN_NEUTRAL_SUSCEPTIBILITY, expose_prior,
    drop_training_prior, validate_training_prior_dropout_probability)
from metrics import MosaicAccumulator, susceptibility_strata
from tools.data_preparation.crop_patches import main as crop_patches
from utils.config import load_config
from utils.engine import split_protocol
from utils.paths import DEFAULT_CONFIG


class PriorPermutationTests(unittest.TestCase):
    def test_bijection_preserves_zero_and_valid_multiset_for_many_domain_sizes(self):
        for size in (1, 2, 3, 7, 31, 13007, 104729):
            prior = np.linspace(0, 1, size, dtype=np.float32).reshape(1, 1, size)
            valid = np.ones((1, size), bool)
            first = expose_prior(prior, valid, 'shuffled')
            second = expose_prior(prior, valid, 'shuffled')
            np.testing.assert_array_equal(first, second)
            np.testing.assert_array_equal(np.sort(first.ravel()), prior.ravel())
            self.assertEqual(np.count_nonzero(first == 0), 1)
            if size > 1:
                self.assertFalse(np.array_equal(first, prior), str(size))

    def test_partial_mask_keeps_missing_geometry_and_valid_zero(self):
        prior = np.array([[[0, np.nan, .2], [.3, -9999, 1]]], np.float32)
        valid = np.array([[1, 0, 1], [1, 0, 1]], bool)
        original = prior.copy()
        for mode in ('observed', 'neutral', 'shuffled'):
            actual = expose_prior(prior, valid, mode)
            self.assertEqual(actual.dtype, np.float32)
            self.assertTrue(np.all(actual[0, ~valid] == 0))
            if mode == 'neutral':
                np.testing.assert_array_equal(actual[0, valid], np.float32(TRAIN_NEUTRAL_SUSCEPTIBILITY))
            else:
                np.testing.assert_array_equal(np.sort(actual[0, valid]), np.sort(prior[0, valid]))
        np.testing.assert_array_equal(prior, original)

    def test_no_rng_consumption_and_invalid_modes_or_values_rejected(self):
        prior = np.arange(6, dtype=np.float32).reshape(1, 2, 3) / 5
        valid = np.ones((2, 3), bool)
        before_numpy = np.random.get_state()
        before_torch = torch.get_rng_state().clone()
        expose_prior(prior, valid, 'shuffled')
        after_numpy = np.random.get_state()
        self.assertEqual(before_numpy[0], after_numpy[0])
        np.testing.assert_array_equal(before_numpy[1], after_numpy[1])
        self.assertEqual(before_numpy[2:], after_numpy[2:])
        self.assertTrue(torch.equal(before_torch, torch.get_rng_state()))
        for mode in ('random', '', None):
            with self.assertRaisesRegex(ValueError, 'susceptibility_exposure'):
                expose_prior(prior, valid, mode)
        with self.assertRaisesRegex(ValueError, 'fixed train-only'):
            expose_prior(prior, valid, 'neutral', neutral_value=.5)
        for bad in (np.nan, -.1, 1.1):
            broken = prior.copy()
            broken[0, 0, 0] = bad
            with self.assertRaisesRegex(ValueError, '0..1'):
                expose_prior(broken, valid, 'neutral')


class PriorExposureDatasetTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='landslide_prior_exposure_')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        splits = self.root / 'splits/joint'
        splits.mkdir(parents=True)
        valid = np.array([[1, 1, 0, 1], [1, 0, 1, 1],
                          [1, 1, 1, 0], [1, 1, 1, 1]], np.uint8)
        label = np.zeros((4, 4), np.uint8)
        label[0, 0] = label[3, 3] = 1
        prior = np.linspace(0, 1, 16, dtype=np.float32).reshape(4, 4)
        prior[valid == 0] = -9999
        self.raw_prior, self.valid = prior, valid.astype(bool)
        rows, events = [], []
        for index, split in enumerate(('train', 'val', 'test')):
            sample_id, event = f'sample{index}', f'event{index}'
            paths = {role: f'{role}/{sample_id}.tif'
                     for role in ('before', 'after', 'susceptibility', 'label', 'valid')}
            rows.append(dict(id=sample_id, event=event, row=0, col=0,
                             valid_pixels=int(valid.sum()), positive_pixels=int(label.sum()), paths=paths))
            transform = Affine(10, 0, index * 100, 0, -10, 100)
            events.append(dict(event=event, height=4, width=4, crs='EPSG:32632',
                               transform=list(transform)[:6]))
            for role, relative in paths.items():
                if role in ('before', 'after'):
                    array = np.arange(96, dtype=np.uint8).reshape(6, 4, 4)
                    if role == 'after':
                        array = array + np.uint8(20)
                else:
                    array = {'valid': valid, 'label': label, 'susceptibility': prior}[role][None]
                destination = self.root / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with rasterio.open(destination, 'w', driver='GTiff', height=4, width=4,
                                   count=len(array), dtype=str(array.dtype),
                                   crs='EPSG:32632', transform=transform) as target:
                    target.write(array)
                    target.descriptions = OPTICAL_BANDS if role in ('before', 'after') else (role,)
            (splits / f'{split}.txt').write_text(sample_id + '\n')
        (self.root / 'manifest.json').write_text(json.dumps(dict(
            complete=True, crop_size=4, total_samples=3,
            bands=list(OPTICAL_BANDS), patches=rows)))
        (self.root / 'event_summary.json').write_text(json.dumps(events))

    def dataset(self, mode, **kwargs):
        return LandslideDataset(self.root, susceptibility_exposure=mode, **kwargs)

    def test_three_exposures_have_equal_capacity_optical_bytes_labels_and_masks(self):
        samples = {mode: self.dataset(mode)[0] for mode in ('observed', 'neutral', 'shuffled')}
        baseline = samples['observed']
        for mode, sample in samples.items():
            self.assertEqual(sample['image'].shape, (13, 4, 4))
            self.assertEqual(sample['image'][:12].numpy().tobytes(), baseline['image'][:12].numpy().tobytes())
            for key in ('label', 'valid', 'origin_rc', 'observed_susceptibility'):
                self.assertTrue(torch.equal(sample[key], baseline[key]), (mode, key))
            for key in ('id', 'event'):
                self.assertEqual(sample[key], baseline[key])
            self.assertTrue(torch.all(sample['image'][:, ~sample['valid']] == 0))
            self.assertTrue(torch.all(sample['label'][~sample['valid']] == -100))
        expected = torch.from_numpy(np.where(self.valid, self.raw_prior, 0)[None])
        self.assertTrue(torch.equal(baseline['observed_susceptibility'], expected))
        self.assertTrue(torch.all(samples['neutral']['image'][12, self.valid]
                                  == np.float32(TRAIN_NEUTRAL_SUSCEPTIBILITY)))
        self.assertTrue(torch.equal(torch.sort(samples['shuffled']['image'][12, self.valid]).values,
                                    torch.sort(baseline['image'][12, self.valid]).values))
        # A susceptibility of zero inside the mask is still an observation.
        self.assertTrue(baseline['valid'][0, 0])
        self.assertEqual(baseline['image'][12, 0, 0].item(), 0)

    def test_default_and_explicit_observed_input_are_bitwise_identical(self):
        legacy = LandslideDataset(self.root)[0]
        explicit = self.dataset('observed')[0]
        self.assertNotIn('observed_susceptibility', legacy)
        for key in ('image', 'label', 'valid', 'origin_rc'):
            self.assertTrue(torch.equal(legacy[key], explicit[key]), key)
        self.assertEqual(LandslideDataset(self.root).prior_exposure, 'observed')

    def test_old_mask_matched_neutral_path_stays_compatible_without_reading_prior(self):
        legacy = LandslideDataset(self.root, prior_mode='neutral')
        read = legacy.read
        def reject_prior(row, role):
            self.assertNotEqual(role, 'susceptibility')
            return read(row, role)
        with patch.object(legacy, 'read', side_effect=reject_prior):
            sample = legacy[0]
        self.assertNotIn('observed_susceptibility', sample)
        self.assertEqual(legacy.prior_exposure, 'neutral')
        self.assertTrue(torch.all(sample['image'][12, self.valid]
                                  == np.float32(TRAIN_NEUTRAL_SUSCEPTIBILITY)))

    def test_augmented_observed_prior_shares_exact_image_mask_label_geometry(self):
        plain = self.dataset('observed')[0]
        for mode in ('observed', 'neutral', 'shuffled'):
            data = self.dataset(mode, augment=True, seed=42)
            data.set_epoch(3)
            a, repeat = data[0], data[0]
            for key in ('image', 'label', 'valid', 'observed_susceptibility'):
                self.assertTrue(torch.equal(a[key], repeat[key]))
            matches = []
            for k in range(4):
                for flip in (False, True):
                    expected = {key: torch.rot90(plain[key], k, (-2, -1))
                                for key in ('label', 'valid', 'observed_susceptibility')}
                    if flip:
                        expected = {key: torch.flip(value, (-1,)) for key, value in expected.items()}
                    matches.append(all(torch.equal(a[key], value) for key, value in expected.items()))
            self.assertTrue(any(matches), mode)

    def test_test_stratification_always_uses_the_same_observed_prior(self):
        diagnostics = []
        for mode in ('observed', 'neutral', 'shuffled'):
            dataset = self.dataset(mode, split='test')
            sample = dataset[0]
            mosaic = MosaicAccumulator(dataset)
            probability = np.linspace(.1, .9, 16, dtype=np.float32).reshape(4, 4)
            mosaic.update(sample['id'], probability, sample['label'].numpy())
            diagnostics.append(susceptibility_strata(mosaic))
            np.testing.assert_array_equal(dataset.read(dataset.rows[0], 'susceptibility')[0], self.raw_prior)
        self.assertEqual(diagnostics[0], diagnostics[1])
        self.assertEqual(diagnostics[0], diagnostics[2])
        self.assertGreater(diagnostics[0]['low_prior']['valid_pixels'], 0)


    def test_unknown_exposure_and_capacity_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, 'susceptibility_exposure'):
            self.dataset('incorrect')
        for mode in ('neutral', 'shuffled'):
            with self.assertRaisesRegex(ValueError, '13-channel'):
                self.dataset(mode, in_channels=12)
        with self.assertRaisesRegex(ValueError, 'cannot be combined'):
            self.dataset('shuffled', prior_mode='neutral')
        with self.assertRaisesRegex(ValueError, 'fixed train-only'):
            self.dataset('neutral', neutral_susceptibility_value=.5)[0]


class DataIntegrityAndNormalizationTests(unittest.TestCase):
    setUp = PriorExposureDatasetTests.setUp
    dataset = PriorExposureDatasetTests.dataset
    # Reuse real georeferenced rasters, exercising the complete on-disk contract.
    def test_read_only_snapshot_detects_same_size_core_changes(self):
        core = {'manifest.json', 'event_summary.json'}
        manifest = json.loads((self.root / 'manifest.json').read_text())
        core.update(relative for row in manifest['patches'] for relative in row['paths'].values())
        files = {relative: {'bytes': (self.root / relative).stat().st_size,
                    'sha256': hashlib.sha256((self.root / relative).read_bytes()).hexdigest()}
                 for relative in core}
        (self.root / 'DATASET_HASHES.json').write_text(json.dumps({'algorithm': 'sha256', 'files': files}))
        before = {relative: (self.root / relative).read_bytes() for relative in core}
        receipt = verify_dataset_snapshot(self.root)
        self.assertEqual(set(receipt['files']), core)
        self.assertEqual(len(receipt['core_sha256']), 64)
        self.assertEqual(before, {relative: (self.root / relative).read_bytes() for relative in core})
        target = self.root / 'event_summary.json'
        target.write_bytes(target.read_bytes().replace(b'100', b'101', 1))
        with self.assertRaisesRegex(ValueError, 'SHA256'):
            verify_dataset_snapshot(self.root)

    def test_split_coverage_cannot_change_or_duplicate_silently(self):
        audit = audit_split(self.root)
        self.assertEqual(audit['counts'], {'train': 1, 'val': 1, 'test': 1})
        self.assertTrue(audit['complete_manifest_coverage'])
        split = self.root / 'splits/joint/train.txt'
        split.write_text('sample0\nsample0\n')
        with self.assertRaisesRegex(ValueError, 'Duplicate IDs'):
            audit_split(self.root)

    def test_manifest_path_traversal_is_rejected(self):
        target = self.root / 'manifest.json'
        data = json.loads(target.read_text())
        data['patches'][0]['paths']['before'] = '../outside.tif'
        target.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'escapes dataset root'):
            LandslideDataset(self.root)

    def test_train_prior_dropout_is_stateless_and_only_changes_prior_input(self):
        original = self.dataset('observed', augment=True, training_prior_dropout_probability=0.)
        dropped = self.dataset('observed', augment=True, training_prior_dropout_probability=1.)
        original.set_epoch(4)
        dropped.set_epoch(4)
        first, second = original[0], dropped[0]
        for key in ('label', 'valid', 'observed_susceptibility', 'origin_rc'):
            self.assertTrue(torch.equal(first[key], second[key]), key)
        self.assertTrue(torch.equal(first['image'][:12], second['image'][:12]))
        self.assertTrue(torch.all(second['image'][12, second['valid']] == np.float32(TRAIN_NEUTRAL_SUSCEPTIBILITY)))
        self.assertTrue(torch.all(second['image'][12, ~second['valid']] == 0))
        for split in ('train', 'val', 'test', 'full'):
            baseline = self.dataset('observed', split=split)
            configured = self.dataset('observed', split=split, training_prior_dropout_probability=1.)
            self.assertTrue(torch.equal(baseline[0]['image'], configured[0]['image']))
        self.assertTrue(drop_training_prior('a', 42, 1, 1))
        self.assertFalse(drop_training_prior('a', 42, 1, 0))
        decisions = [drop_training_prior(str(i), 42, 3, .25) for i in range(100)]
        self.assertEqual(decisions, [drop_training_prior(str(i), 42, 3, .25) for i in range(100)])
        self.assertNotEqual(decisions, [drop_training_prior(str(i), 42, 4, .25) for i in range(100)])
        for bad in (True, False, '0.5', np.nan, np.inf, -.1, 1.1):
            with self.assertRaises(ValueError):
                validate_training_prior_dropout_probability(bad)

    def test_per_patch_normalization_includes_valid_zero_and_255(self):
        valid = np.array([[True, True], [True, False]])
        image = np.tile(np.array([[0, 255], [128, 99]], np.uint8), (6, 1, 1))
        actual = normalize_optical(image, valid)
        self.assertEqual(actual.dtype, np.float32)
        self.assertTrue(np.all(actual[:, 0, 0] == 0))
        self.assertTrue(np.all(actual[:, 0, 1] == 1))
        self.assertTrue(np.all(actual[:, ~valid] == 0))
        np.testing.assert_array_equal(normalize_optical(image, valid, 'uint8_scale'), actual)
        constant = normalize_optical(np.full((6, 2, 2), 27, np.float32), valid)
        self.assertTrue(np.all(constant[:, valid] == .5))
        self.assertTrue(np.all(constant[:, ~valid] == 0))


class DatasetPreparationTests(unittest.TestCase):
    crs = 'EPSG:32632'

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='landslide_preparation_')
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.scenes = self.root / 'scenes.json'
        self.write_scenes(((500000, 4800000, self.crs), (501000, 4800000, self.crs),
                           (502000, 4800000, self.crs)))

    def write_scenes(self, origins):
        rows = []
        shape = (10, 11)
        optical = np.arange(6 * np.prod(shape), dtype=np.uint8).reshape(6, *shape)
        arrays = {'before': optical, 'after': optical + np.uint8(20),
                  'label': np.ones((1, *shape), np.uint8),
                  'susceptibility': np.full((1, *shape), .25, np.float32)}
        for index, (easting, northing, crs) in enumerate(origins):
            event = f'event{index}'
            transform = Affine(10, 0, easting, 0, -10, northing)
            paths = {role: f'{event}-{role}.tif' for role in arrays}
            rows.append(dict(event=event, **paths))
            for role, array in arrays.items():
                with rasterio.open(self.root / paths[role], 'w', driver='GTiff',
                                   height=shape[0], width=shape[1], count=len(array),
                                   dtype=array.dtype, crs=crs, transform=transform) as target:
                    target.write(array)
                    target.descriptions = OPTICAL_BANDS if role in ('before', 'after') else (role,)
        self.scenes.write_text(json.dumps({'scenes': rows}))

    def run_crop(self, output, *options):
        with redirect_stdout(StringIO()):
            crop_patches(['--scenes', str(self.scenes), '--output', str(output), *options])

    def test_default_crop_keeps_disjoint_patches_in_every_event_split(self):
        output = self.root / 'dataset'
        self.run_crop(output, '--crop-size', '4')
        audit = audit_split(output, require_disjoint_patches=True)
        self.assertFalse(audit['event_independent'])
        self.assertTrue(audit['spatially_independent'])
        self.assertEqual(audit['counts'], {'train': 6, 'val': 3, 'test': 3})
        self.assertEqual(set(audit['overlap_patch_pairs'].values()), {0})
        manifest = json.loads((output / 'manifest.json').read_text())
        self.assertEqual(manifest['total_samples'], 12)
        self.assertEqual(manifest['split_policy'], 'event_random_nonoverlapping_grid')
        self.assertEqual(audit['metadata']['name'], manifest['split_policy'])
        self.assertEqual(audit['metadata']['events'], audit['events'])
        events = ['event0', 'event1', 'event2']
        self.assertEqual(audit['events'], {split: events for split in ('train', 'val', 'test')})
        for event in events:
            rows = [row for row in manifest['patches'] if row['event'] == event]
            self.assertEqual({(row['row'], row['col']) for row in rows},
                             {(0, 0), (0, 4), (4, 0), (4, 4)})
            event_audit = audit_split(output, output / 'splits/events' / event, require_disjoint_patches=True)
            self.assertTrue(event_audit['spatially_independent'])
            self.assertEqual(event_audit['counts'], {'train': 2, 'val': 1, 'test': 1})
            for split, ids in event_audit['memberships'].items():
                self.assertEqual(set(ids), {row['id'] for row in rows if row['split'] == split})
                self.assertTrue(set(ids).issubset(audit['memberships'][split]))
        verify_dataset_snapshot(output)

    def test_single_scene_requires_enough_patches_for_all_splits(self):
        self.write_scenes(((500000, 4800000, self.crs),))
        output = self.root / 'single-event'
        self.run_crop(output, '--crop-size', '4')
        self.assertEqual(audit_split(output)['counts'], {'train': 2, 'val': 1, 'test': 1})
        config = load_config(DEFAULT_CONFIG)
        config['data'].update(root=str(output), split_dir=str(output / 'splits/events/event0'))
        self.assertEqual(split_protocol(config)['name'], 'nonoverlapping_patch_split')

        insufficient = self.root / 'insufficient-patches'
        with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit) as stopped:
            self.run_crop(insufficient, '--crop-size', '4', '--stride', '7')
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn('At least three eligible patches', stderr.getvalue())
        self.assertFalse(insufficient.exists())

    def test_build_rejects_overlapping_scenes_in_different_projections(self):
        adjacent_crs = 'EPSG:32633'
        (other_easting,), (other_northing,) = project_coordinates(self.crs, adjacent_crs, [500000], [4800000])
        self.write_scenes(((500000, 4800000, self.crs), (other_easting, other_northing, adjacent_crs),
                           (502000, 4800000, self.crs)))
        output = self.root / 'unsafe-dataset'
        with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit) as stopped:
            self.run_crop(output, '--crop-size', '4')
        self.assertEqual(stopped.exception.code, 2)
        self.assertRegex(stderr.getvalue().lower(), 'overlap|independen|disjoint')
        self.assertFalse(output.exists())

    def test_default_training_audit_rejects_overlapping_patch_coordinates(self):
        output = self.root / 'dataset'
        self.run_crop(output, '--crop-size', '4')
        config = load_config(DEFAULT_CONFIG)
        config['data']['root'] = str(output)
        self.assertTrue(split_protocol(config)['spatially_independent'])
        (output / 'splits/joint/protocol.json').unlink()
        manifest_path = output / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        del manifest['split_policy']
        rows = [row for row in manifest['patches'] if row['event'] == 'event0']
        training = next(row for row in rows if row['split'] == 'train')
        validation = next(row for row in rows if row['split'] == 'val')
        validation.update(row=training['row'] + 1, col=training['col'])
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, 'overlap'):
            split_protocol(config)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            audit_split(output, output / 'splits/events/event0', require_disjoint_patches=True)

    def test_legacy_overlap_requires_explicit_opt_in(self):
        selection = self.root / 'selection.json'
        patches = [dict(id=f'{event}-{split}', event=event, row=row, col=col, split=split)
                   for event in ('event0', 'event1', 'event2')
                   for split, row, col in (('train', 0, 0), ('val', 0, 4), ('test', 4, 4))]
        patches[1]['col'] = 1
        selection.write_text(json.dumps(dict(complete=True, crop_size=4, patches=patches)))
        output = self.root / 'replay'
        with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit) as stopped:
            self.run_crop(output, '--selection', str(selection))
        self.assertEqual(stopped.exception.code, 2)
        self.assertRegex(stderr.getvalue(), 'overlap')
        self.assertFalse(output.exists())
        self.run_crop(output, '--selection', str(selection), '--allow-legacy-overlap')
        audit = audit_split(output)
        self.assertFalse(audit['event_independent'])
        self.assertFalse(audit['spatially_independent'])
        self.assertEqual(audit['overlap_patch_pairs'], {'train_val': 1, 'train_test': 0, 'val_test': 0})
        self.assertEqual(audit['memberships'], {
            split: [patch['id'] for patch in patches if patch['split'] == split]
            for split in ('train', 'val', 'test')})
        config = load_config(DEFAULT_CONFIG)
        config['data']['root'] = str(output)
        with self.assertRaisesRegex(ValueError, 'overlap'):
            split_protocol(config)


if __name__ == '__main__':
    unittest.main()
