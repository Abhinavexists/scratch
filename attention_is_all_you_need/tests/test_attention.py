import unittest

import torch
import torch.nn.functional as F

from attention_is_all_you_need.src.model.embeddings import (
    build_sinusoidal_positional_encoding,
)
from attention_is_all_you_need.src.model.mask import build_padding_mask
from attention_is_all_you_need.src.model.multi_head_attention import (
    merge_heads_back_to_model_dim,
    split_qkv_into_heads,
)
from attention_is_all_you_need.src.model.scalar_dot_product_attention import (
    scaled_dot_product_attention,
)


class AttentionTests(unittest.TestCase):
    def test_attention_matches_reference_with_padding(self):
        torch.manual_seed(0)
        q = torch.randn(2, 2, 3, 4)
        k, v = torch.randn(2, 2, 5, 4), torch.randn(2, 2, 5, 4)
        mask = build_padding_mask(torch.tensor([[1, 2, 0, 0, 0], [1, 2, 3, 0, 0]]), 0)
        context, weights = scaled_dot_product_attention(q, k, v, mask)
        torch.testing.assert_close(
            context, F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        )
        self.assertEqual(weights.shape, (2, 2, 3, 5))
        self.assertEqual(torch.count_nonzero(weights.masked_select(~mask)).item(), 0)

    def test_fully_masked_attention_has_zero_output_and_finite_gradients(self):
        q = torch.randn(1, 2, 4, requires_grad=True)
        k, v = torch.randn(1, 3, 4), torch.randn(1, 3, 4)
        context, weights = scaled_dot_product_attention(
            q, k, v, torch.zeros(2, 3, dtype=torch.bool)
        )
        self.assertEqual(torch.count_nonzero(context).item(), 0)
        self.assertEqual(torch.count_nonzero(weights).item(), 0)
        context.sum().backward()
        assert q.grad is not None
        self.assertTrue(torch.isfinite(q.grad).all())

    def test_head_split_and_merge_preserve_features_and_positions(self):
        x = torch.arange(24.0).reshape(2, 3, 4)
        q, _, _ = split_qkv_into_heads(x, x, x, 2)
        self.assertEqual(q.shape, (2, 2, 3, 2))
        torch.testing.assert_close(merge_heads_back_to_model_dim(q), x)

    def test_positional_encoding_matches_formula_for_even_and_odd_widths(self):
        for width in (1, 4, 5, 8):
            with self.subTest(width=width):
                actual = build_sinusoidal_positional_encoding(6, width)
                position = torch.arange(6.0)[:, None]
                frequencies = 10000 ** (-torch.arange(0, width, 2).float() / width)
                torch.testing.assert_close(
                    actual[:, 0::2], (position * frequencies).sin()
                )
                torch.testing.assert_close(
                    actual[:, 1::2], (position * frequencies[: width // 2]).cos()
                )
