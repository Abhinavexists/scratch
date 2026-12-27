import math
import unittest
from unittest.mock import patch

import torch

from attention_is_all_you_need.src.model.optimizer import (
    initialize_adam_optimizer_state,
)
from attention_is_all_you_need.src.model.parameter import (
    collect_model_parameters_into_list,
)
from attention_is_all_you_need.src.training import training
from attention_is_all_you_need.tests.fixtures import make_model_params


class TrainingLoopTests(unittest.TestCase):
    def test_cycles_batches_with_one_based_local_steps(self):
        state = {"t": 5}
        calls = []

        def step(src, tgt, parameters, model, optimizer, number, config):
            self.assertTrue(torch.is_grad_enabled())
            self.assertIs(optimizer, state)
            calls.append((src, tgt, number))
            optimizer["t"] += 1
            return float(number)

        batches = [("source A", "target A"), ("source B", "target B")]
        with patch.object(
            training, "run_training_step_with_backprop", side_effect=step
        ):
            losses = training.run_training_loop_for_steps(
                iter(batches), [], {}, state, 5, {}
            )
        self.assertEqual(losses, [1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(calls, [(*batches[i % 2], i + 1) for i in range(5)])
        self.assertEqual(state["t"], 10)

    def test_zero_steps_does_not_consume_batches_or_update(self):
        def batches():
            self.fail("Zero steps must not consume batches")
            yield

        state = {"t": 3}
        self.assertEqual(
            training.run_training_loop_for_steps(batches(), [], {}, state, 0, {}), []
        )
        self.assertEqual(state["t"], 3)

    def test_empty_batches_and_negative_steps_fail_without_updates(self):
        state = {"t": 0}
        with self.assertRaises(ValueError):
            training.run_training_loop_for_steps([], [], {}, state, 1, {})
        with self.assertRaises(ValueError):
            training.run_training_loop_for_steps([], [], {}, state, -1, {})
        self.assertEqual(state["t"], 0)

    def test_real_training_updates_parameters_and_returns_float_losses(self):
        params = make_model_params()
        embeddings = {
            key: params[key]
            for key in ("src_embedding", "tgt_embedding", "output_projection")
        }
        parameters = collect_model_parameters_into_list(
            params["encoder_layers"], params["decoder_layers"], embeddings
        )
        state = initialize_adam_optimizer_state(parameters)
        before = [p.detach().clone() for p in parameters]
        batches = [(torch.tensor([[2, 3, 0]]), torch.tensor([[4, 5, 0]]))]
        config = {
            "pad_id": 0,
            "start_id": 1,
            "vocab_size": 9,
            "smoothing": 0.1,
            "num_heads": 2,
            "warmup_steps": 10,
        }
        losses = training.run_training_loop_for_steps(
            batches, parameters, params, state, 3, config
        )
        self.assertEqual(len(losses), 3)
        self.assertTrue(
            all(isinstance(loss, float) and math.isfinite(loss) for loss in losses)
        )
        self.assertEqual(state["t"], 3)
        self.assertTrue(any(not torch.equal(a, b) for a, b in zip(parameters, before)))
        resumed = training.run_training_loop_for_steps(
            batches, parameters, params, state, 1, config
        )
        self.assertEqual(len(resumed), 1)
        self.assertEqual(state["t"], 4)
