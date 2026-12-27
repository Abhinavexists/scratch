import unittest

import torch

from attention_is_all_you_need.src.training.training import (
    average_loss_over_non_pad_tokens,
    build_uniform_smoothing_distribution,
    compute_label_smoothed_kl_loss,
    compute_noam_learning_rate,
    compute_token_accuracy_ignoring_pad,
    set_confidence_on_gold_tokens,
    shift_targets_right_with_start_token,
    zero_pad_column_and_pad_token_rows,
)


class TrainingTests(unittest.TestCase):
    def test_target_shift_keeps_shape_dtype_and_input(self):
        ids = torch.tensor([[2, 3, 0], [4, 0, 0]], dtype=torch.int32)
        before = ids.clone()
        result = shift_targets_right_with_start_token(ids, 1)
        self.assertEqual(result.tolist(), [[1, 2, 3], [1, 4, 0]])
        self.assertEqual(result.dtype, ids.dtype)
        torch.testing.assert_close(ids, before)
        self.assertEqual(
            shift_targets_right_with_start_token(ids[:, :0], 1).shape, (2, 0)
        )

    def test_noam_warmup_peak_and_decay(self):
        self.assertEqual(compute_noam_learning_rate(0, 512, 4000), 0)
        peak = compute_noam_learning_rate(4000, 512, 4000)
        self.assertAlmostEqual(peak, (512 * 4000) ** -0.5)
        self.assertAlmostEqual(compute_noam_learning_rate(2000, 512, 4000), peak / 2)
        self.assertAlmostEqual(compute_noam_learning_rate(16000, 512, 4000), peak / 2)

    def test_smoothing_assigns_confidence_without_mutating_input(self):
        original = build_uniform_smoothing_distribution((1, 2, 5), 5, 0.1)
        before = original.clone()
        result = set_confidence_on_gold_tokens(original, torch.tensor([[1, 3]]), 0.9)
        self.assertEqual(
            (result * 10000).round().long().tolist(),
            [[[333, 9000, 333, 333, 333], [333, 333, 333, 9000, 333]]],
        )
        torch.testing.assert_close(original, before)

    def test_padding_is_excluded_from_targets_loss_and_accuracy(self):
        gold = torch.tensor([[1, 2, 0]])
        uniform = build_uniform_smoothing_distribution((1, 3, 5), 5, 0.1)
        confident = set_confidence_on_gold_tokens(uniform, gold, 0.9)
        before = confident.clone()
        target = zero_pad_column_and_pad_token_rows(confident, gold, 0)
        torch.testing.assert_close(confident, before)
        torch.testing.assert_close(target.sum(-1), torch.tensor([[1.0, 1.0, 0.0]]))
        self.assertEqual(target[..., 0].count_nonzero().item(), 0)
        logits = torch.randn(1, 3, 5, requires_grad=True)
        logp = logits.log_softmax(-1)
        total = compute_label_smoothed_kl_loss(logp, target)
        torch.testing.assert_close(total, -(target * logp).sum())
        average = average_loss_over_non_pad_tokens(total, gold, 0)
        torch.testing.assert_close(average, total / 2)
        average.backward()
        assert logits.grad is not None
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[:, 2].count_nonzero().item(), 0)
        predicted = torch.nn.functional.one_hot(torch.tensor([[1, 3, 0]]), 5).float()
        self.assertEqual(
            compute_token_accuracy_ignoring_pad(predicted, gold, 0).item(), 0.5
        )
        zero_target = torch.zeros_like(target)
        zero_loss = compute_label_smoothed_kl_loss(logp, zero_target)
        self.assertEqual(f"{zero_loss.item():.4f}", "0.0000")
        self.assertEqual(
            average_loss_over_non_pad_tokens(zero_loss, gold * 0, 0).item(), 0
        )
        self.assertEqual(
            compute_token_accuracy_ignoring_pad(logp, gold * 0, 0).item(), 0
        )

    def test_tutorial_loss_uses_cross_entropy_values(self):
        logp = torch.tensor([[[0.7, 0.2, 0.1]]]).log()
        target = torch.tensor([[[0.9, 0.05, 0.05]]])
        self.assertEqual(
            f"{compute_label_smoothed_kl_loss(logp, target).item():.4f}", "0.5166"
        )
        logp = torch.tensor([[[0.5, 0.5], [0.1, 0.9]]]).log()
        self.assertEqual(
            f"{compute_label_smoothed_kl_loss(logp, torch.full_like(logp, 0.5)).item():.4f}",
            "1.8971",
        )
