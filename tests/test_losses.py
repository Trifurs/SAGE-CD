"""FP32 masked BCE and recipe guards for the frozen release objective."""
import math
import unittest

import torch
from torch.nn import functional as F

from losses import MaskedBinaryLoss, build_loss, validate_loss_config


class LossTests(unittest.TestCase):
    def test_default_is_the_explicit_frozen_bce_recipe(self):
        expected = {"name": "bce", "bce_weight": 1.0, "pos_weight": 1.0}
        self.assertEqual(validate_loss_config(), expected)
        self.assertEqual(validate_loss_config('bce'), expected)
        self.assertEqual(validate_loss_config(expected), expected)
        self.assertIsInstance(build_loss(), MaskedBinaryLoss)

    def test_masked_bce_value_and_gradients_match_direct_valid_selection(self):
        logits = torch.tensor([[[[.3, -1., 2.], [float('nan'), float('inf'), -.2]]]], requires_grad=True)
        labels = torch.tensor([[[1, 0, -100], [-100, 1, 1]]])
        valid = torch.tensor([[[1, 1, 1], [0, 0, 1]]], dtype=torch.bool)
        output = build_loss({"name": "bce", "bce_weight": .7}, pos_weight=2.)(logits, labels, valid)
        direct = torch.tensor([.3, -1., -.2], requires_grad=True)
        expected = F.binary_cross_entropy_with_logits(direct, torch.tensor([1., 0., 1.]), pos_weight=torch.tensor(2.))
        self.assertEqual(set(output), {'total', 'bce'})
        self.assertEqual(output['bce'].item(), expected.item())
        self.assertEqual(output['total'].item(), (.7 * expected).item())
        output['total'].backward()
        (.7 * expected).backward()
        torch.testing.assert_close(logits.grad[0, 0, [0, 0, 1], [0, 1, 2]], direct.grad, rtol=0, atol=0)
        self.assertEqual(logits.grad[0, 0, 0, 2].item(), 0)
        self.assertEqual(logits.grad[0, 0, 1, 0].item(), 0)
        self.assertEqual(logits.grad[0, 0, 1, 1].item(), 0)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_no_valid_pixels_yields_differentiable_zero_without_reading_invalid_logits(self):
        logits = torch.full((2, 1, 3, 3), float('nan'), requires_grad=True)
        labels = torch.full((2, 3, 3), -100)
        output = build_loss()(logits, labels)
        self.assertEqual(output['total'].item(), 0)
        self.assertEqual(output['bce'].item(), 0)
        output['total'].backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits.grad), rtol=0, atol=0)

    def test_reduction_runs_in_fp32_inside_cpu_autocast(self):
        logits = torch.tensor([[[[-20., 0.], [20., 2.]]]], dtype=torch.bfloat16, requires_grad=True)
        labels = torch.tensor([[[1, 0], [0, 1]]])
        with torch.autocast('cpu', dtype=torch.bfloat16):
            result = build_loss()(logits, labels)
        self.assertEqual(result['total'].dtype, torch.float32)
        expected = F.binary_cross_entropy_with_logits(logits[:, 0].float(), labels.float())
        torch.testing.assert_close(result['total'], expected, rtol=0, atol=0)
        result['total'].backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_malformed_or_nonfinite_valid_inputs_are_rejected(self):
        criterion = build_loss()
        correct = torch.zeros(1, 1, 2, 2)
        labels = torch.zeros(1, 2, 2, dtype=torch.long)
        cases = [(correct[:, 0], labels, None),
                 (torch.zeros(1, 2, 2, 2), labels, None),
                 (correct.long(), labels, None),
                 (correct, labels[:, :1], None),
                 (correct, labels, torch.ones(1, 2, 1)),
                 (correct, torch.full_like(labels, 2), None)]
        for scores, target, valid in cases:
            with self.subTest(shape=scores.shape), self.assertRaises(ValueError):
                criterion(scores, target, valid)
        for bad in (float('nan'), float('inf'), -float('inf')):
            with self.assertRaises(FloatingPointError):
                criterion(torch.full_like(correct, bad), labels)

    def test_unsupported_recipes_and_invalid_options_are_rejected(self):
        for recipe in ('bce_lovasz', 'bce_dice', 'bce_soft_iou', 'misspelled', 42, ['bce']):
            with self.subTest(recipe=recipe), self.assertRaises(ValueError):
                validate_loss_config(recipe)
        for weight in (0, -1., True, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                validate_loss_config({'bce_weight': weight})
            with self.assertRaises(ValueError):
                validate_loss_config(pos_weight=weight)
        with self.assertRaisesRegex(ValueError, 'Unknown options'):
            validate_loss_config({'dice_weight': 1.})
        with self.assertRaisesRegex(ValueError, 'conflicts'):
            validate_loss_config({'pos_weight': 2.}, pos_weight=1.)
        result = validate_loss_config({'name': 'bce', 'pos_weight': 2., 'bce_weight': .5}, pos_weight=2.)
        self.assertEqual(result, {'name': 'bce', 'pos_weight': 2., 'bce_weight': .5})


if __name__ == '__main__':
    unittest.main()
