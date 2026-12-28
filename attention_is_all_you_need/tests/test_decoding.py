import unittest
from typing import cast
from unittest.mock import patch

import torch

from attention_is_all_you_need.src.inference import decoding
from attention_is_all_you_need.src.model.transformer import ModelParams
from attention_is_all_you_need.tests.fixtures import make_model_params


class GreedyDecodingTests(unittest.TestCase):
    def setUp(self):
        self.params = make_model_params()
        self.src = torch.tensor([[3, 4, 0], [5, 6, 7]])

    def decode(self, **kwargs):
        arguments = {
            "src_ids": self.src,
            "model_params": self.params,
            "num_heads": 2,
            "pad_id": 0,
            "start_id": 1,
            "end_id": 2,
            "max_new_tokens": 5,
        }
        arguments.update(kwargs)
        return decoding.greedy_decode(**arguments)

    def test_rows_finish_independently_and_preserve_first_eos(self):
        prefixes = []
        predictions = [[2, 4], [7, 5], [6, 2]]
        original = self.src.clone()

        def forward(src, generated, params, heads, pad):
            self.assertFalse(torch.is_grad_enabled())
            self.assertIs(src, self.src)
            self.assertIs(params, self.params)
            self.assertEqual((heads, pad), (2, 0))
            self.assertEqual(generated.device, src.device)
            prefixes.append(generated.clone())
            scores = torch.full((*generated.shape, 9), -10.0)
            scores[:, :-1, 8] = 20
            for row, token in enumerate(predictions[len(prefixes) - 1]):
                scores[row, -1, token] = 10
            return scores

        with patch.object(decoding, "run_transformer_forward", side_effect=forward):
            output = self.decode()
        self.assertEqual(output.tolist(), [[1, 2, 0, 0], [1, 4, 5, 2]])
        self.assertEqual(len(prefixes), 3)
        self.assertEqual(prefixes[0].tolist(), [[1], [1]])
        self.assertEqual(prefixes[2].tolist(), [[1, 2, 0], [1, 4, 5]])
        torch.testing.assert_close(self.src, original)
        self.assertFalse(output.requires_grad)
        self.assertEqual(output.dtype, torch.long)

    def test_stops_immediately_after_every_row_generates_eos(self):
        scores = torch.zeros(2, 1, 9)
        scores[..., 2] = 1
        with patch.object(
            decoding, "run_transformer_forward", return_value=scores
        ) as forward:
            output = self.decode()
        self.assertEqual(output.tolist(), [[1, 2], [1, 2]])
        self.assertEqual(forward.call_count, 1)

    def test_max_new_tokens_caps_generation_without_eos(self):
        def forward(src, generated, *args):
            scores = torch.zeros(*generated.shape, 9)
            scores[..., 4] = 1
            return scores

        with patch.object(
            decoding, "run_transformer_forward", side_effect=forward
        ) as forward:
            output = self.decode(max_new_tokens=3)
        self.assertEqual(output.tolist(), [[1, 4, 4, 4], [1, 4, 4, 4]])
        self.assertEqual(forward.call_count, 3)

    def test_zero_tokens_and_empty_batches_do_not_run_model(self):
        with patch.object(decoding, "run_transformer_forward") as forward:
            self.assertEqual(self.decode(max_new_tokens=0).tolist(), [[1], [1]])
            self.assertEqual(self.decode(src_ids=self.src[:0]).shape, (0, 1))
        forward.assert_not_called()

    def test_real_model_matches_one_step_prediction_without_parameter_changes(self):
        params = cast(ModelParams, self.params)
        prefix = torch.ones(2, 1, dtype=torch.long)
        before = params["tgt_embedding"].detach().clone()
        with torch.no_grad():
            expected = decoding.run_transformer_forward(self.src, prefix, params, 2, 0)[
                :, -1
            ].argmax(-1)
        result = self.decode(src_ids=self.src.to(torch.int32), max_new_tokens=1)
        torch.testing.assert_close(result[:, 1], expected)
        self.assertEqual(result.dtype, torch.long)
        self.assertIsNone(params["tgt_embedding"].grad)
        torch.testing.assert_close(params["tgt_embedding"], before)

    def test_invalid_inputs(self):
        for arguments, error in [
            ({"max_new_tokens": -1}, ValueError),
            ({"src_ids": self.src[0]}, ValueError),
            ({"src_ids": self.src.float()}, TypeError),
            ({"start_id": 9}, ValueError),
            ({"end_id": -1}, ValueError),
        ]:
            with self.subTest(arguments=arguments), self.assertRaises(error):
                self.decode(**arguments)
