"""Regression checks for loader coverage and geographic aggregation failures."""
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from metrics import BinaryMetrics, MosaicAccumulator, evaluate, susceptibility_strata


class EvaluationDataset(Dataset):
    crop_size = 2

    def __init__(self):
        self.rows = [dict(id='a', event='first', row=0, col=0),
                     dict(id='b', event='second', row=10, col=0)]
        self.by_id = {row['id']: row for row in self.rows}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return dict(id=self.rows[index]['id'], image=torch.zeros(1, 2, 2),
                    label=torch.tensor([[1, 0], [0, -100]]))


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.data = EvaluationDataset()

    def test_duplicate_unknown_and_wrong_shape_are_rejected_without_reweighting(self):
        mosaic = MosaicAccumulator(self.data)
        p, y = np.ones((2, 2)) / 2, np.zeros((2, 2), dtype=np.int64)
        mosaic.update('a', p, y)
        for sample, probability, label in [('a', p, y), ('missing', p, y),
                                           ('b', p.ravel(), y), ('b', p, y[:1])]:
            with self.subTest(sample=sample, shape=probability.shape), self.assertRaises(ValueError):
                mosaic.update(sample, probability, label)
        self.assertEqual(mosaic.seen_ids, {'a'})
        self.assertEqual(mosaic.compute()[0]['valid_pixels'], 4)

    def test_bad_probabilities_and_labels_are_rejected_before_canvas_mutation(self):
        for p, y in [(np.full((2, 2), np.nan), np.zeros((2, 2))),
                     (np.full((2, 2), 1.01), np.zeros((2, 2))),
                     (np.zeros((2, 2)), np.full((2, 2), 2))]:
            mosaic = MosaicAccumulator(self.data)
            with self.assertRaises(ValueError):
                mosaic.update('a', p, y)
            self.assertFalse(mosaic.canvases)
            self.assertFalse(mosaic.seen_ids)

    def test_lazy_allocation_and_memory_guard_preserve_export_interface(self):
        mosaic = MosaicAccumulator(self.data, max_canvas_bytes=36)
        self.assertFalse(mosaic.canvases)
        mosaic.update('a', np.zeros((2, 2)), np.zeros((2, 2)))
        self.assertEqual(mosaic.allocated_bytes, 36)
        self.assertEqual(mosaic.canvases['first']['count'].dtype, np.uint32)
        self.assertEqual(next(mosaic.probabilities())[0], 'first')
        with self.assertRaises(MemoryError):
            mosaic.update('b', np.zeros((2, 2)), np.zeros((2, 2)))
        self.assertEqual(mosaic.seen_ids, {'a'})

    def test_full_evaluation_requires_exact_unique_coverage(self):
        for sampler in ([0], [0, 0]):
            model = torch.nn.Identity().train()
            with self.subTest(sampler=sampler), self.assertRaises(ValueError):
                evaluate(model, DataLoader(self.data, batch_size=1, sampler=sampler), torch.device('cpu'))
            self.assertTrue(model.training)
        result = evaluate(torch.nn.Identity(), DataLoader(self.data), torch.device('cpu'))
        self.assertTrue(result['complete'])
        self.assertEqual(result['evaluated_samples'], 2)
        self.assertEqual(result['unique_pixel']['valid_pixels'], 6)

    def test_partial_event_macro_explicitly_excludes_unobserved_events(self):
        result = evaluate(torch.nn.Identity(), DataLoader(self.data), torch.device('cpu'), max_batches=1)
        self.assertFalse(result['complete'])
        self.assertEqual(result['missing_samples'], 1)
        self.assertEqual(result['expected_events'], ['first', 'second'])
        self.assertEqual(result['evaluated_events'], ['first'])
        self.assertEqual(set(result['events']), {'first'})
        self.assertEqual(result['event_macro_defined_counts']['iou'], 1)
        self.assertEqual(result['event_macro']['iou'], result['events']['first']['iou'])

    def test_invalid_model_output_and_threshold_restore_training_state(self):
        class InvalidModel(torch.nn.Module):
            def __init__(self, channels=1, value=0):
                super().__init__()
                self.channels, self.value = channels, value

            def forward(self, x):
                return torch.full((len(x), self.channels, 2, 2), self.value, device=x.device)

        for model in (InvalidModel(channels=2), InvalidModel(value=float('inf'))):
            with self.assertRaises(ValueError):
                evaluate(model, DataLoader(self.data), torch.device('cpu'))
            self.assertTrue(model.training)
        model = torch.nn.Identity().train()
        with self.assertRaises(ValueError):
            evaluate(model, DataLoader(self.data), torch.device('cpu'), threshold=float('nan'))
        self.assertTrue(model.training)

    def test_explicit_valid_domain_cannot_silently_disagree_with_labels(self):
        class MismatchedMask(EvaluationDataset):
            def __getitem__(self, index):
                sample = super().__getitem__(index)
                sample['valid'] = torch.ones(2, 2, dtype=torch.bool)
                return sample

        with self.assertRaisesRegex(ValueError, 'valid mask'):
            evaluate(torch.nn.Identity(), DataLoader(MismatchedMask()), torch.device('cpu'))



class OverlappingDataset(Dataset):
    crop_size = 2
    susceptibility_diagnostics = True

    def __init__(self):
        self.rows = [dict(id='a', event='one', row=0, col=0),
                     dict(id='b', event='one', row=0, col=1)]
        self.by_id = {row['id']: row for row in self.rows}
        self.labels = [np.array([[1, 0], [0, -100]]), np.array([[0, 1], [-100, 0]])]
        self.priors = [np.array([[0., .2], [.05, -9999]], np.float32),
                       np.array([[.2, .8], [-9999, .3]], np.float32)]
        self.probabilities = [np.array([[.8, .8], [.2, .5]], np.float32),
                              np.array([[.1, .9], [.4, .2]], np.float32)]

    def __len__(self):
        return 2

    def __getitem__(self, index):
        label = torch.from_numpy(self.labels[index])
        probability = torch.from_numpy(self.probabilities[index])
        return dict(id=self.rows[index]['id'], image=torch.logit(probability)[None],
                    label=label, valid=label != -100)

    def read(self, row, role):
        index = 0 if row['id'] == 'a' else 1
        if role == 'valid':
            return (self.labels[index] != -100)[None]
        if role == 'susceptibility':
            return self.priors[index][None]
        raise KeyError(role)


class UniquePixelMetricTests(unittest.TestCase):
    def test_overlap_is_averaged_before_one_threshold_and_prior_domains_match(self):
        result = evaluate(torch.nn.Identity(), DataLoader(OverlappingDataset(), batch_size=2), torch.device('cpu'))
        self.assertEqual(result['patch']['valid_pixels'], 6)
        self.assertEqual(result['patch']['fp'], 1)
        self.assertEqual(result['unique_pixel']['valid_pixels'], 5)
        self.assertEqual(result['unique_pixel']['fp'], 0)
        self.assertEqual(result['unique_pixel']['iou'], 1.)
        strata = result['susceptibility_strata']
        self.assertEqual(strata['low_prior']['valid_pixels'], 2)
        self.assertEqual(strata['low_prior']['tp'], 1)
        self.assertEqual(sum(row['metrics']['valid_pixels'] for row in strata['bins']), 5)
        self.assertEqual(result['empty_foreground_patches']['patches'], 0)

    def test_conflicting_overlap_labels_are_rejected(self):
        dataset = OverlappingDataset()
        mosaic = MosaicAccumulator(dataset)
        mosaic.update('a', dataset.probabilities[0], dataset.labels[0])
        broken = dataset.labels[1].copy()
        broken[0, 0] = 1
        with self.assertRaisesRegex(ValueError, 'Conflicting labels'):
            mosaic.update('b', dataset.probabilities[1], broken)

    def test_conflicting_observed_prior_is_rejected(self):
        dataset = OverlappingDataset()
        mosaic = MosaicAccumulator(dataset)
        for index, row in enumerate(dataset.rows):
            mosaic.update(row['id'], dataset.probabilities[index], dataset.labels[index])
        dataset.priors[1][0, 0] = .4
        with self.assertRaisesRegex(ValueError, 'Conflicting observed susceptibility'):
            susceptibility_strata(mosaic)

    def test_empty_foreground_diagnostic_is_patch_observation_not_unique_pixel_domain(self):
        dataset = OverlappingDataset()
        dataset.labels = [np.where(label == -100, -100, 0) for label in dataset.labels]
        result = evaluate(torch.nn.Identity(), DataLoader(dataset), torch.device('cpu'))
        empty = result['empty_foreground_patches']
        self.assertEqual(empty['patches'], 2)
        self.assertEqual(empty['valid_pixels'], 6)
        self.assertEqual(empty['fp'], 3)
        self.assertEqual(empty['false_positive_rate'], .5)
        self.assertEqual(result['unique_pixel']['valid_pixels'], 5)
        self.assertEqual(result['unique_pixel']['fp'], 2)

    def test_undefined_ratios_and_invalid_outside_domain_are_preserved(self):
        metric = BinaryMetrics()
        metric.update(np.array([.2, np.nan]), np.array([0, -100]))
        values = metric.compute()
        self.assertIsNone(values['iou'])
        self.assertIsNone(values['recall'])
        self.assertIsNone(values['precision'])
        self.assertEqual(values['miou'], 1.)
        self.assertEqual(values['valid_pixels'], 1)
        with self.assertRaisesRegex(ValueError, 'finite probabilities'):
            metric.update(np.array([np.nan]), np.array([0]))


if __name__ == '__main__':
    unittest.main()
