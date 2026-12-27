import unittest
from typing import cast

import torch
import torch.nn.functional as F

from attention_is_all_you_need.src.model.embeddings import (
    build_sinusoidal_positional_encoding,
)
from attention_is_all_you_need.src.model.parameter import (
    collect_model_parameters_into_list,
)
from attention_is_all_you_need.src.model.transformer import (
    ModelParams,
    apply_final_output_projection,
    run_transformer_forward,
    tie_output_projection_to_token_embeddings,
)
from attention_is_all_you_need.tests.fixtures import make_model_params


class TransformerTests(unittest.TestCase):
    def setUp(self):
        self.src = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
        self.tgt = torch.tensor([[1, 3, 4], [1, 5, 0]])

    def test_full_forward_and_gradients_reach_all_layers(self):
        for tied in (True, False):
            with self.subTest(tied=tied):
                params = make_model_params(tied)
                out = run_transformer_forward(
                    self.src, self.tgt, cast(ModelParams, params), 2, 0
                )
                self.assertEqual(out.shape, (2, 3, 9))
                torch.testing.assert_close(
                    out.logsumexp(-1), torch.zeros(2, 3), atol=1e-6, rtol=0
                )
                torch.testing.assert_close(
                    out,
                    run_transformer_forward(
                        self.src, self.tgt, cast(ModelParams, params), 2, 0
                    ),
                )
                (-out[..., 2].mean()).backward()
                tensors = collect_model_parameters_into_list(
                    params["encoder_layers"],
                    params["decoder_layers"],
                    {
                        key: params[key]
                        for key in (
                            "src_embedding",
                            "tgt_embedding",
                            "output_projection",
                        )
                    },
                )
                self.assertEqual(len(tensors), 62 if tied else 63)
                for tensor in tensors:
                    self.assertTrue(tensor.is_leaf and tensor.requires_grad)
                    grad = tensor.grad
                    if grad is None:
                        self.fail("Expected a gradient for every model parameter")
                    self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(params["tgt_embedding"].grad.abs().sum().item(), 0)

    def test_future_target_changes_do_not_affect_earlier_predictions(self):
        params = make_model_params()
        before = run_transformer_forward(
            self.src, self.tgt, cast(ModelParams, params), 2, 0
        )
        changed = self.tgt.clone()
        changed[:, -1] = 8
        after = run_transformer_forward(
            self.src, changed, cast(ModelParams, params), 2, 0
        )
        torch.testing.assert_close(before[:, :-1], after[:, :-1])

    def test_source_padding_embeddings_do_not_affect_predictions(self):
        params = make_model_params()
        before = run_transformer_forward(
            self.src, self.tgt, cast(ModelParams, params), 2, 0
        )
        with torch.no_grad():
            params["src_embedding"][0].fill_(1000)
        after = run_transformer_forward(
            self.src, self.tgt, cast(ModelParams, params), 2, 0
        )
        torch.testing.assert_close(before, after)

    def test_empty_stacks_match_direct_embedding_and_projection(self):
        params = make_model_params(False)
        params["encoder_layers"], params["decoder_layers"] = [], []
        y = params["tgt_embedding"][self.tgt] * 2
        y = y + build_sinusoidal_positional_encoding(3, 4)
        expected = F.log_softmax(F.linear(y, params["output_projection"]), dim=-1)
        torch.testing.assert_close(
            run_transformer_forward(
                self.src, self.tgt, cast(ModelParams, params), 2, 0
            ),
            expected,
        )

    def test_tied_projection_shares_storage_and_accumulates_gradients(self):
        weight = torch.randn(9, 4, requires_grad=True)
        tied = tie_output_projection_to_token_embeddings(weight)
        self.assertEqual(tied.shape, (4, 9))
        self.assertEqual(tied.data_ptr(), weight.data_ptr())
        hidden = torch.randn(2, 3, 4)
        bias = torch.randn(9)
        actual = apply_final_output_projection(hidden, tied, bias)
        torch.testing.assert_close(actual, F.linear(hidden, weight, bias))
        lookup = weight[self.tgt].sum()
        projection = actual.square().sum()
        first = torch.autograd.grad(lookup, weight, retain_graph=True)[0]
        second = torch.autograd.grad(projection, weight, retain_graph=True)[0]
        (lookup + projection).backward()
        torch.testing.assert_close(weight.grad, first + second)

    def test_optimizer_collector_preserves_identity_and_order(self):
        first = torch.ones(2, requires_grad=True)
        equal_but_distinct = torch.ones(2, requires_grad=True)
        frozen = torch.zeros(2)
        last = torch.zeros(2, requires_grad=True)
        params = collect_model_parameters_into_list(
            [{"first": first, "frozen": frozen}, {"second": equal_but_distinct}],
            [{"shared": first, "last": last}],
            {"projection": last},
        )
        self.assertEqual(
            [id(t) for t in params], [id(first), id(equal_but_distinct), id(last)]
        )
        optimizer = torch.optim.SGD(params, lr=0.1)
        (first.sum() + last.sum()).backward()
        optimizer.step()
        torch.testing.assert_close(first, torch.full((2,), 0.9))
        torch.testing.assert_close(last, torch.full((2,), -0.1))
