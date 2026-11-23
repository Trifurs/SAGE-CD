"""Scientific regression checks for reusable supplemental evidence workers."""
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np
import rasterio
from rasterio.transform import Affine
import torch
from torch.utils.data import Dataset, DataLoader

from datasets.landslide_dataset import normalize_optical
from tools.supplement_evidence import (
    probability_metrics, save_display_curve, component_properties, match_components,
    spatial_metrics, boundary_metrics, metric_pixel_size, write_geotiff, build_assets,
    export_predictions, checked_manifest, artifact_hashes, write_json, sha256_file,
    aggregate_exports, parse_args,
)


class ProbabilityEvidenceTests(unittest.TestCase):
    def test_exact_tied_score_ap_and_inclusive_threshold(self):
        p = np.array([.9, .8, .8, .1])
        y = np.array([1, 0, 1, 0])
        report, curve = probability_metrics(p, y, thresholds=[.5, .8, 1.])
        self.assertAlmostEqual(report['average_precision'], 5 / 6)
        self.assertEqual(len(curve['threshold']), 3)
        self.assertEqual(report['threshold_response'][1]['tp'], 2)
        self.assertEqual(report['threshold_response'][1]['fp'], 1)
        self.assertIsNone(report['threshold_response'][-1]['precision'])
        self.assertEqual(sum(x['count'] for x in report['ece_bins']), 4)

    def test_calibration_includes_zero_one_and_clips_only_log_loss(self):
        report, _ = probability_metrics(np.array([0., 1.]), np.array([0, 1]), log_epsilon=1e-7)
        self.assertEqual(report['brier_score'], 0.)
        self.assertEqual(report['ece'], 0.)
        self.assertGreater(report['negative_log_likelihood'], 0.)
        self.assertEqual(report['ece_bins'][0]['count'], 1)
        self.assertEqual(report['ece_bins'][-1]['count'], 1)
        self.assertAlmostEqual(report['negative_log_likelihood'], -np.log1p(-1e-7))

    def test_no_foreground_is_undefined_ap_not_invented_zero(self):
        report, curve = probability_metrics(np.array([.1, .8]), np.array([0, 0]))
        self.assertIsNone(report['average_precision'])
        self.assertTrue(np.isnan(curve['recall']).all())
        self.assertIsNone(report['threshold_response'][0]['recall'])
        json.dumps(report, allow_nan=False)

    def test_invalid_outside_support_is_ignored_but_valid_errors_rejected(self):
        p = np.array([[.8, np.nan], [.2, np.inf]])
        y = np.array([[1, -100], [0, -100]])
        report, _ = probability_metrics(p, y)
        self.assertEqual(report['valid_pixels'], 2)
        with self.assertRaises(ValueError):
            probability_metrics(p, np.zeros((2, 2)))
        with self.assertRaises(ValueError):
            probability_metrics(np.array([.2]), np.array([-100]))

    def test_stored_curve_thinning_preserves_fixed_point_and_exact_ap(self):
        p = np.linspace(0, 1, 5001)
        y = (np.arange(len(p)) % 7 == 0).astype(int)
        report, exact = probability_metrics(p, y)
        before = report['average_precision']
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / 'curve.npz'
            save_display_curve(file, report, exact)
            with np.load(file) as saved:
                self.assertLessEqual(len(saved['threshold']), 2001)
                self.assertEqual(np.count_nonzero(saved['threshold'] == .5), 1)
                index = np.flatnonzero(saved['threshold'] == .5)[0]
                self.assertEqual(saved['tp'][index], np.count_nonzero((p >= .5) & (y == 1)))
        self.assertEqual(report['average_precision'], before)
        self.assertEqual(report['exact_distinct_score_points'], 5001)


class SpatialEvidenceTests(unittest.TestCase):
    def test_component_area_truncation_and_physical_shape(self):
        valid = np.ones((8, 9), bool)
        valid[4, 6] = False
        mask = np.zeros_like(valid)
        mask[1:3, 1:3] = True
        mask[4:6, 5] = True
        mask[7, 8] = True
        _, rows = component_properties(mask, valid, pixel_size=(20., 10.))
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[0]['area_m2'], 800.)
        self.assertEqual(rows[0]['perimeter_m'], 120.)
        self.assertFalse(rows[0]['truncated'])
        self.assertTrue(rows[1]['truncated'])
        self.assertTrue(rows[2]['truncated'])
        self.assertGreater(rows[0]['elongation'], 1.)

    def test_diagonal_pixels_are_one_proxy_object(self):
        mask = np.eye(3, dtype=bool)
        _, objects = component_properties(mask, np.ones_like(mask))
        self.assertEqual(len(objects), 1)
        self.assertEqual(objects[0]['pixels'], 3)

    def test_one_to_one_matching_and_fragment_merge_are_distinct(self):
        gt = np.array([[1, 1, 1, 1], [0, 0, 0, 0]])
        pred = np.array([[1, 1, 2, 2], [0, 0, 0, 0]])
        result = match_components(gt, pred, threshold=.5)
        self.assertEqual(len(result['matches']), 1)
        self.assertEqual(result['fragmented_gt'], 1)
        self.assertEqual(result['merged_predictions'], 0)
        reverse = match_components(pred, gt, threshold=.5)
        self.assertEqual(len(reverse['matches']), 1)
        self.assertEqual(reverse['merged_predictions'], 1)

    def test_assignment_maximizes_cardinality_before_iou(self):
        # Synthetic component IDs expose a candidate graph with two possible matches.
        gt = np.array([[1, 1, 1, 1, 2, 2, 2, 2]])
        pred = np.array([[1, 1, 1, 2, 1, 1, 0, 0]])
        result = match_components(gt, pred, threshold=.1)
        self.assertEqual(len(result['matches']), 2)
        self.assertEqual(len({x['gt_id'] for x in result['matches']}), 2)
        self.assertEqual(len({x['pred_id'] for x in result['matches']}), 2)

    def test_boundary_tolerance_uses_metres_and_excludes_missing_support(self):
        valid = np.ones((30, 30), bool)
        gt = np.zeros_like(valid)
        pred = np.zeros_like(valid)
        gt[10:15, 10:15] = True
        pred[10:15, 11:16] = True
        result = boundary_metrics(pred, gt, valid, pixel_size=(20., 10.), tolerances=(10.,))
        self.assertEqual(result[0]['f1'], 1.)
        gt[:] = False
        gt[0:2, :] = True
        excluded = boundary_metrics(gt, gt, valid, tolerances=(30.,))[0]
        self.assertGreater(excluded['excluded_gt_boundary_pixels'], 0)
        self.assertIsNone(excluded['f1'])

    def test_no_predicted_boundary_has_zero_f1_when_truth_exists(self):
        gt = np.zeros((20, 20), bool)
        gt[8:12, 8:12] = True
        report = boundary_metrics(np.zeros_like(gt), gt, np.ones_like(gt), tolerances=(10.,))[0]
        self.assertEqual(report['f1'], 0.)
        self.assertIsNone(report['precision'])
        self.assertEqual(report['recall'], 0.)

    def test_spatial_bins_cover_objects_and_include_raw_properties(self):
        valid = np.ones((20, 20), bool)
        label = np.zeros((20, 20), np.int8)
        label[7:10, 7:10] = 1
        result = spatial_metrics(label.astype(float), label, valid,
                                 spectral_contrast=np.full(valid.shape, .15), prior=np.full(valid.shape, .2))
        self.assertEqual(result['objects']['tp'], 1)
        self.assertEqual(sum(x['gt_objects'] for x in result['object_bins']['area_m2']), 1)
        self.assertEqual(sum(x['gt_objects'] for x in result['object_bins']['spectral_contrast']), 1)
        self.assertAlmostEqual(result['gt_object_properties'][0]['prior_mean'], .2)

    def test_projected_resolution_rejects_degrees_and_shear(self):
        self.assertEqual(metric_pixel_size('EPSG:32650', Affine(10, 0, 1, 0, -20, 1)), (20., 10.))
        with self.assertRaises(ValueError):
            metric_pixel_size('EPSG:4326', Affine(.001, 0, 1, 0, -.001, 1))
        with self.assertRaises(ValueError):
            metric_pixel_size('EPSG:32650', Affine(10, 2, 1, 0, -10, 1))


class TinyPrepared(Dataset):
    crop_size = 2
    def __init__(self):
        self.rows = [dict(id='a', event='event', row=0, col=0), dict(id='b', event='event', row=0, col=1)]
        self.by_id = {x['id']: x for x in self.rows}
        self.event_summaries = {'event': dict(crs='EPSG:32650', transform=[10, 0, 100, 0, -10, 200])}
        self.target = np.array([[1, 0, 1], [0, 0, 0]], np.uint8)
        base = np.arange(1, 7, dtype=np.uint8).reshape(2, 3)
        self.before = np.stack([base * (i + 1) for i in range(6)])
        self.after = self.before[:, :, ::-1].copy()
        self.prior = np.array([[0, .1, .2], [.05, .6, .8]], np.float32)
        self.probabilities = [np.array([[.8, .8], [.2, .1]], np.float32),
                              np.array([[.1, .9], [.1, .2]], np.float32)]
    def __len__(self):
        return 2
    def read(self, row, role):
        col = row['col']
        if role == 'valid':return np.ones((1, 2, 2), np.uint8)
        if role == 'label':return self.target[None, :, col:col + 2].copy()
        if role == 'susceptibility':return self.prior[None, :, col:col + 2].copy()
        if role == 'before':return self.before[:, :, col:col + 2].copy()
        if role == 'after':return self.after[:, :, col:col + 2].copy()
        raise KeyError(role)
    def _normalize(self, image, valid):
        return normalize_optical(image, valid)
    def __getitem__(self, index):
        row = self.rows[index]
        return dict(id=row['id'], image=torch.logit(torch.from_numpy(self.probabilities[index]))[None],
                    label=torch.from_numpy(self.read(row, 'label')[0].astype(np.int64)),
                    valid=torch.ones(2, 2, dtype=torch.bool))


class ExportEvidenceTests(unittest.TestCase):
    def test_shared_assets_and_original_patch_probability_average(self):
        data = TinyPrepared()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            assets, receipt = build_assets(data, root / 'shared', dataset_core_sha256='a' * 64,
                                           normalization='per_patch_minmax')
            self.assertFalse(receipt['_cache_hit'])
            again, warm = build_assets(data, root / 'shared', dataset_core_sha256='a' * 64,
                                       normalization='per_patch_minmax')
            self.assertEqual(again, assets)
            self.assertTrue(warm['_cache_hit'])
            with np.load(assets / receipt['events']['event']['file']) as saved:
                self.assertEqual(saved['prior'][0, 0], 0.)
                np.testing.assert_array_equal(saved['overlap_count'], [[1, 2, 1], [1, 2, 1]])
                np.testing.assert_array_equal(saved['before'], data.before)
            model = torch.nn.Identity().train()
            records, report = export_predictions(model, data, DataLoader(data, batch_size=2), 'cpu',
                root / 'export', assets, receipt, include_spatial=False)
            self.assertTrue(model.training)
            self.assertEqual(report['unique_pixel']['valid_pixels'], 6)
            self.assertEqual(report['unique_pixel']['iou'], 1.)
            self.assertEqual(sum(x['metrics']['valid_pixels'] for x in report['prior_bins']), 6)
            with np.load(root / 'export' / records['event']['file']) as saved:
                self.assertAlmostEqual(float(saved['probability'][0, 1]), .45, places=6)
            with rasterio.open(root / 'export/events/event/probability.tif') as saved:
                self.assertEqual(saved.crs.to_epsg(), 32650)
                self.assertEqual(saved.transform, Affine(10, 0, 100, 0, -10, 200))

    def test_missing_loader_samples_are_rejected(self):
        data = TinyPrepared()
        with tempfile.TemporaryDirectory() as temporary:
            assets, receipt = build_assets(data, Path(temporary) / 'shared', dataset_core_sha256='a' * 64,
                                           normalization='per_patch_minmax')
            with self.assertRaisesRegex(ValueError, 'omitted'):
                export_predictions(torch.nn.Identity(), data, DataLoader(data, sampler=[0]), 'cpu',
                    Path(temporary) / 'export', assets, receipt, include_spatial=False)

    def test_asset_hash_tampering_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = TinyPrepared()
            assets, receipt = build_assets(data, temporary, dataset_core_sha256='a' * 64,
                                           normalization='per_patch_minmax')
            file = assets / receipt['events']['event']['file']
            file.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'differs'):
                checked_manifest(assets)

    def test_uint8_zero_remains_valid_in_geotiff(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'input.tif'
            valid = np.array([[1, 0], [1, 1]], bool)
            write_geotiff(path, np.zeros((2, 2), np.uint8), 'EPSG:32650', Affine(10, 0, 100, 0, -10, 200), valid=valid)
            with rasterio.open(path) as saved:
                self.assertIsNone(saved.nodata)
                np.testing.assert_array_equal(saved.dataset_mask() > 0, valid)

    def test_cli_validates_matching_threshold(self):
        with self.assertRaises(SystemExit):
            parse_args(['export', '--checkpoint', 'x', '--output', 'y', '--match-iou', '0'])


class AggregateEvidenceTests(unittest.TestCase):
    def fixture(self, root):
        assets = root / 'assets'
        assets.mkdir()
        label = np.array([[0, 1], [0, 1]], np.int8)
        valid = np.ones((2, 2), bool)
        np.savez_compressed(assets / 'assets.npz', label=label, valid=valid)
        geometry = dict(file='assets.npz', shape=[2, 2], crs='EPSG:32650',
                        transform=[10, 0, 100, 0, -10, 200])
        write_json(assets / 'manifest.json', dict(kind='supplement_evidence_assets', status='complete',
            identity='same-assets', events={'event': geometry}, files=artifact_hashes(assets)))
        inputs = []
        arrays = [np.array([[.2, .6], [.3, .8]], np.float32), np.array([[.4, .8], [.3, .2]], np.float32)]
        for seed, probability in zip([42, 123], arrays):
            destination = root / str(seed)
            destination.mkdir()
            np.savez_compressed(destination / 'p.npz', probability=probability)
            receipt = dict(kind='supplement_evidence_export', status='complete', seed=seed,
                group_identity='same-group', assets_identity='same-assets', model={'name': 'sage_cd'},
                exposure='observed', split='test', threshold=.5, implementation={'source': 'same'},
                assets_directory=str(assets), assets_manifest_sha256=sha256_file(assets / 'manifest.json'),
                events={'event': {'file': 'p.npz'}}, files=artifact_hashes(destination))
            write_json(destination / 'manifest.json', receipt)
            inputs.append(destination)
        return inputs, arrays

    def test_sample_sd_votes_ensemble_and_seed_coverage(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, arrays = self.fixture(root)
            report = aggregate_exports(inputs, root / 'aggregate', expected_seeds=[42, 123])
            with np.load(root / 'aggregate/events/event/aggregate.npz') as saved:
                np.testing.assert_allclose(saved['probability'], np.mean(arrays, axis=0), atol=1e-7)
                np.testing.assert_allclose(saved['sample_sd'], np.std(arrays, axis=0, ddof=1), atol=1e-7)
                np.testing.assert_array_equal(saved['positive_votes'], [[0, 2], [0, 1]])
            self.assertEqual(report['n'], 2)
            self.assertEqual(report['summaries']['event']['disagreeing_binary_pixels'], 1)
            with self.assertRaisesRegex(ValueError, 'seed'):
                aggregate_exports(inputs, root / 'bad', expected_seeds=[42, 123, 2026])

    def test_changed_probability_artifact_is_not_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            inputs, _ = self.fixture(root)
            np.savez_compressed(inputs[0] / 'p.npz', probability=np.ones((2, 2)))
            with self.assertRaisesRegex(ValueError, 'differs'):
                aggregate_exports(inputs, root / 'aggregate', expected_seeds=[42, 123])


if __name__ == '__main__':
    unittest.main()
