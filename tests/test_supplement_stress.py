"""CPU checks for fixed-support interventions, cache identities and timing labels."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from datasets.landslide_dataset import normalize_optical
from datasets.prior_exposure import expose_prior, TRAIN_NEUTRAL_SUSCEPTIBILITY
from metrics import evaluate
from losses import build_loss
from tools import supplement_stress as stress


def sample(size=16):
    rng = np.random.default_rng(9)
    valid = np.ones((size, size), bool)
    valid[0, 0] = valid[size//2, size//2] = False
    image = rng.random((13, size, size), dtype=np.float32)
    image[12, 0, 1] = 0  # Valid P=0 must participate in permutations.
    image[:, ~valid] = 0
    label = np.zeros(valid.shape, np.int64)
    label[1:3, 1:3] = 1
    label[~valid] = -100
    return dict(image=torch.from_numpy(image), valid=torch.from_numpy(valid),
                label=torch.from_numpy(label), id='example', event='event')


class TinyOverlapDataset(Dataset):
    crop_size = 2
    normalization = 'per_patch_minmax'
    susceptibility_diagnostics = False

    def __init__(self):
        self.rows = [dict(id='a', event='event', row=0, col=0),
                     dict(id='b', event='event', row=0, col=1)]
        self.by_id = {r['id']: r for r in self.rows}
        self.calls = 0

    def __len__(self):
        return 2

    def __getitem__(self, index):
        self.calls += 1
        label = np.array([[1, 0, 1], [0, 1, 0]], np.int64)[:, index:index+2].copy()
        image = torch.zeros(13, 2, 2)
        image[12] = .2
        return dict(image=image, label=torch.from_numpy(label), valid=torch.ones(2, 2, dtype=torch.bool),
                    id=self.rows[index]['id'], event='event')

    def read(self, row, role):
        return np.ones((1, 2, 2), dtype=np.float32)*.2


class StressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def test_catalog_is_complete_unique_and_has_no_geographic_splits(self):
        rows = stress.resolve_conditions()
        self.assertEqual(len(rows), 23)
        self.assertEqual(len({r['name'] for r in rows}), 23)
        self.assertEqual(stress.RESOURCE_CASES, tuple((b, s) for b in (1, 2, 4, 8)
                                                    for s in (256, 512, 1024)))
        self.assertFalse(any('held' in r['name'] or 'spatial_split' in r['name'] for r in rows))
        with self.assertRaises(ValueError):
            stress.resolve_conditions(['observed', 'observed'])
        with self.assertRaises(ValueError):
            stress.resolve_conditions(['unregistered'])

    def test_every_condition_preserves_labels_valid_and_base_sample(self):
        original = sample()
        saved = original['image'].clone()
        raw = np.random.default_rng(3).integers(0, 256, (6, 16, 16), dtype=np.uint8)
        for condition in stress.resolve_conditions():
            with self.subTest(condition=condition['name']):
                result = stress.transform_sample(original, condition, raw_reader=lambda _: raw)
                self.assertTrue(torch.equal(result['valid'], original['valid']))
                self.assertTrue(torch.equal(result['label'], original['label']))
                self.assertTrue(torch.equal(original['image'], saved))
                self.assertTrue(torch.isfinite(result['image']).all())
                self.assertTrue(torch.all(result['image'][:, ~original['valid']] == 0))

    def test_patch_shuffle_is_the_existing_bijection_including_valid_zero(self):
        x = sample()
        result = stress.transform_sample(x, stress.resolve_conditions(['prior_patch_shuffle'])[0])
        expected = expose_prior(x['image'][12:].numpy(), x['valid'].numpy(), 'shuffled')
        np.testing.assert_array_equal(result['image'][12:].numpy(), expected)
        np.testing.assert_array_equal(np.sort(expected[0, x['valid']]),
                                      np.sort(x['image'][12, x['valid']].numpy()))

    def test_mask_matched_blocks_preserve_distribution_and_do_move(self):
        valid = np.ones((8, 8), bool)
        valid[::2, ::2] = False
        prior = np.arange(64, dtype=np.float32).reshape(8, 8)/64
        out, stats = stress.block_shuffle(prior, valid, 2, np.random.default_rng(2))
        np.testing.assert_array_equal(np.sort(out[valid]), np.sort(prior[valid]))
        self.assertGreater(stats['block_changed_valid_pixels'], 0)
        self.assertTrue(np.all(out[~valid] == 0))

    def test_iaaft_exact_marginal_and_honest_approximation_diagnostics(self):
        x = sample()
        out, stats = stress.iaaft_surrogate(x['image'][12].numpy(), x['valid'].numpy(), 8,
                                           np.random.default_rng(4))
        np.testing.assert_array_equal(np.sort(out[x['valid']]),
                                      np.sort(x['image'][12, x['valid']].numpy()))
        self.assertTrue(np.isfinite(stats['iaaft_spectral_relative_error']))
        self.assertIn('surrogate_semivariance', stats)

    def test_shift_has_no_wrap_and_invalid_source_uses_declared_fill(self):
        array = np.array([[[1, 2, 3], [4, 5, 6]]], np.float32)
        valid = np.array([[True, False, True], [True, True, True]])
        out, count = stress.shift_right(array, valid, 1, .25)
        np.testing.assert_array_equal(out, [[[1, 0, .25], [4, 4, 5]]])
        self.assertEqual(count, 1)

    def test_corruption_is_batch_and_global_rng_independent(self):
        x = sample()
        condition = stress.resolve_conditions(['optical_noise_0.05'])[0]
        old = np.random.get_state()
        self.addCleanup(np.random.set_state, old)
        a = stress.transform_sample(x, condition)['image']
        current = np.random.get_state()
        self.assertTrue(np.array_equal(old[1], current[1]))
        np.random.random(17)
        b = stress.transform_sample(x, condition)['image']
        self.assertTrue(torch.equal(a, b))
        changed = dict(x, id='other')
        self.assertFalse(torch.equal(a, stress.transform_sample(changed, condition)['image']))

    def test_missing_band_order_affects_both_dates_only(self):
        x = sample()
        c = stress.resolve_conditions(['optical_missing_2'])[0]
        out = stress.transform_sample(x, c)['image']
        for band in (4, 5, 10, 11):
            self.assertTrue(torch.all(out[band, x['valid']] == .5))
        for band in (0, 1, 2, 3, 6, 7, 8, 9, 12):
            self.assertTrue(torch.equal(out[band], x['image'][band]))

    def test_blur_does_not_use_invalid_extreme_values(self):
        valid = np.ones((8, 8), bool)
        valid[3, 3] = False
        image = np.full((12, 8, 8), .3, np.float32)
        image[:, ~valid] = 1e7
        result = stress.masked_blur(image, valid, 1.)
        np.testing.assert_allclose(result[:, valid], .3, atol=2e-7)
        self.assertTrue(np.all(result[:, ~valid] == 0))

    def test_raw_positive_affine_cancels_without_clipping(self):
        x = sample()
        valid = x['valid'].numpy()
        rng = np.random.default_rng(20)
        raw = {role: rng.integers(0, 256, (6, 16, 16), dtype=np.uint8)
               for role in ('before', 'after')}
        raw['before'][0] = 77  # Constant bands must remain 0.5.
        for offset, role in ((0, 'before'), (6, 'after')):
            x['image'][offset:offset+6] = torch.from_numpy(normalize_optical(raw[role], valid))
        result = stress.transform_sample(x, stress.resolve_conditions(['raw_positive_affine'])[0],
                                         raw_reader=lambda role: raw[role])
        self.assertTrue(torch.equal(result['image'], x['image']))
        self.assertEqual(result['stress_stats']['raw_affine_max_normalized_error'], 0.)

    def test_reusable_base_cache_and_event_probability_aggregation(self):
        base = TinyOverlapDataset()
        cache = {}
        class FirstChannel(torch.nn.Module):
            def forward(self, x):
                return x[:, :1]
        for name in ('observed', 'prior_neutral'):
            wrapped = stress.StressDataset(base, stress.resolve_conditions([name])[0], cache=cache)
            loader = stress.StatsLoader(DataLoader(wrapped, batch_size=2))
            metrics = evaluate(FirstChannel(), loader, torch.device('cpu'), threshold=.5)
            self.assertEqual(metrics['unique_pixel']['valid_pixels'], 6)
            self.assertEqual(metrics['patch']['valid_pixels'], 8)
            self.assertEqual(metrics['threshold'], .5)
            self.assertEqual(loader.samples, 2)
        self.assertEqual(base.calls, 2)
        self.assertTrue(torch.all(cache[0]['image'][12] == .2))

    def test_observed_cache_identity_is_not_accepted_by_filename_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            state = {'_checkpoint_sha256': 'a'*64}
            config = {'model': {'name': 'sage_cd', 'in_channels': 13},
                      'training': {'seed': 42}, 'data': {'normalization': 'per_patch_minmax'}}
            identity = {'verified_core': {'core_sha256': 'data'}, 'split_files': {'test.txt': 'split'}}
            manifest = dict(kind='supplement_evidence_export', status='complete',
                            checkpoint_sha256='a'*64, model=config['model'], seed=42,
                            split='test', threshold=.5, exposure='observed', prediction_backend='original',
                            implementation={'source': 'sha'}, dataset_core_sha256='data',
                            split_files=identity['split_files'], input_protocol=config['data'], metrics_file='metrics.json')
            (root/'metrics.json').write_text(json.dumps({'unique_pixel': {'iou': .7}, 'events': {}}))
            manifest['metrics_sha256'] = hashlib.sha256((root/'metrics.json').read_bytes()).hexdigest()
            manifest['execution'] = {'amp_enabled': False, 'amp_dtype': 'float32'}
            (root/'manifest.json').write_text(json.dumps(manifest))
            self.assertEqual(stress._reuse_observed(root, state, config, 'test', identity,
                                                  {'source': 'sha'})['unique_pixel']['iou'], .7)
            manifest['threshold'] = .4
            (root/'manifest.json').write_text(json.dumps(manifest))
            with self.assertRaises(ValueError):
                stress._reuse_observed(root, state, config, 'test', identity, {'source': 'sha'})

    def test_cpu_forward_timing_is_labeled_and_oom_is_not_fabricated(self):
        model = torch.nn.Conv2d(13, 1, 1).train()
        results = stress.benchmark_model(model, 'cpu', cases=((1, 256),), warmup=1, repeats=2)
        self.assertTrue(model.training)
        self.assertEqual(results[0]['timer'], 'cpu_perf_counter')
        self.assertEqual(len(results[0]['latency_ms']), 2)
        self.assertIsNone(results[0]['peak_allocated_bytes'])
        class OOM(torch.nn.Module):
            def forward(self, _):
                raise torch.cuda.OutOfMemoryError('deliberate test OOM')
        result = stress.benchmark_model(OOM(), 'cpu', cases=((1, 256),), warmup=1, repeats=1)[0]
        self.assertEqual(result['status'], 'oom')
        self.assertIsNone(result['median_latency_ms'])

    def test_orchestrator_cli_aliases(self):
        with patch.object(stress, 'run_stress', return_value=[]) as run:
            stress.main(['--checkpoint', 'model.pt', '--data-root', 'data', '--output', 'result',
                         '--trust-manifest', 'trusted.json'])
        self.assertEqual(run.call_args.args[:4], ('model.pt', 'data', 'test', 'result'))
        self.assertEqual(run.call_args.kwargs['trust_manifest'], 'trusted.json')
        with patch.object(stress, 'benchmark_checkpoint', return_value={}) as run:
            stress.main(['--checkpoint', 'model.pt', '--data-root', 'data', '--output', 'result',
                         '--resources-only'])
        self.assertEqual(run.call_args.kwargs['cases'], stress.RESOURCE_CASES)
        with patch.object(stress, 'profile_training', return_value={}) as run:
            stress.main(['--checkpoint', 'model.pt', '--data-root', 'data', '--output', 'result',
                         '--profile-training'])
        self.assertEqual(run.call_args.kwargs['warmup'], 2)
        self.assertEqual(run.call_args.kwargs['steps'], 10)
        with self.assertRaises(SystemExit):
            stress.main(['--resources-only', '--profile-training'])

    def test_temporary_training_updates_measure_stages_and_remove_save_artifact(self):
        loader = DataLoader(TinyOverlapDataset(), batch_size=2)
        model = torch.nn.Conv2d(13, 1, 1).eval()
        old_weights = model.weight.detach().clone()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        result = stress.profile_updates(model, loader, optimizer, build_loss(), 'cpu',
                                        warmup=2, steps=3, amp=False)
        self.assertFalse(model.training)
        self.assertFalse(torch.equal(old_weights, model.weight))
        self.assertEqual(len(result['warmup_records']), 2)
        self.assertEqual(len(result['records']), 3)
        self.assertTrue(optimizer.state)
        for row in result['records']:
            components = [row[k] for k in ('loader_wait_seconds', 'h2d_seconds', 'zero_grad_seconds',
                          'forward_loss_seconds', 'backward_clip_seconds', 'optimizer_seconds')]
            self.assertTrue(all(x >= 0 for x in components))
            self.assertLessEqual(sum(components), row['step_wall_seconds']+1e-8)
        with tempfile.TemporaryDirectory() as tmp:
            saved = stress.profile_checkpoint_save(model, optimizer, tmp)
            self.assertGreater(saved['bytes'], 0)
            self.assertTrue(saved['artifact_removed'])
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_suite_completion_and_exact_resume_do_not_repeat_forward(self):
        class Prepared(TinyOverlapDataset):
            crop_size = 256
            def __init__(self):
                super().__init__()
                self.rows = [dict(id='a', event='event', row=0, col=0)]
                self.by_id = {'a': self.rows[0]}
            def __len__(self):
                return 1
            def __getitem__(self, _):
                self.calls += 1
                return dict(image=torch.zeros(13, 256, 256), label=torch.zeros(256, 256, dtype=torch.int64),
                            valid=torch.ones(256, 256, dtype=torch.bool), id='a', event='event')
        class Model(torch.nn.Module):
            def forward(self, x):
                return x[:, :1]-1
        state = {'_checkpoint_sha256': 'a'*64, 'epoch': 3}
        config = {'model': {'name': 'sage_cd', 'in_channels': 13},
                  'training': {'seed': 42, 'device': 'cpu', 'batch_size': 1, 'num_workers': 0},
                  'data': {'susceptibility_exposure': 'observed', 'normalization': 'per_patch_minmax'}}
        identity = {'verified_core': {'core_sha256': 'data'}, 'split_files': {}}
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(stress, '_prepare', return_value=(state, config, torch.device('cpu'), identity)), \
                patch.object(stress, 'make_dataset', return_value=Prepared()), \
                patch.object(stress, 'source_identity', return_value={'source': 'sha'}), \
                patch.object(stress, 'load_model_weights', side_effect=lambda model, _: model), \
                patch.object(stress, 'make_model', return_value=Model()) as construct:
            stress.run_stress('model.pt', 'data', 'test', tmp, conditions=['observed'], batch_size=1)
            manifest = json.loads((Path(tmp)/'manifest.json').read_text())
            self.assertEqual(manifest['status'], 'complete')
            self.assertEqual(manifest['checkpoint_sha256'], 'a'*64)
            construct.reset_mock()
            stress.run_stress('model.pt', 'data', 'test', tmp, conditions=['observed'], batch_size=1, resume=True)
            construct.assert_not_called()


if __name__ == '__main__':
    unittest.main()
