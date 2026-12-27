import unittest

import torch

from attention_is_all_you_need.src.model.optimizer import (
    apply_adam_bias_correction,
    apply_adam_step_to_all_parameters,
    compute_adam_parameter_update,
    initialize_adam_optimizer_state,
    zero_all_parameter_gradients,
)


class AdamTests(unittest.TestCase):
    def test_updates_and_moments_match_pytorch_over_multiple_steps(self):
        torch.manual_seed(0)
        parameters = [torch.randn(2, 3, dtype=torch.float64, requires_grad=True)]
        reference = [p.detach().clone().requires_grad_() for p in parameters]
        state = initialize_adam_optimizer_state(parameters)
        optimizer = torch.optim.Adam(reference, lr=0.003, betas=(0.9, 0.98), eps=1e-9)
        self.assertEqual(state["t"], 0)
        for step in range(1, 6):
            gradient = (
                torch.randn_like(parameters[0])
                if step != 3
                else torch.zeros_like(parameters[0])
            )
            parameters[0].grad = gradient.clone()
            reference[0].grad = gradient.clone()
            result = apply_adam_step_to_all_parameters(parameters, state, 0.003)
            optimizer.step()
            self.assertIs(result, state)
            self.assertEqual(state["t"], step)
            torch.testing.assert_close(parameters[0], reference[0])
            reference_state = optimizer.state[reference[0]]
            torch.testing.assert_close(state["m"][0], reference_state["exp_avg"])
            torch.testing.assert_close(state["v"][0], reference_state["exp_avg_sq"])
            self.assertFalse(state["m"][0].requires_grad)
            self.assertFalse(state["v"][0].requires_grad)
            self.assertTrue(parameters[0].is_leaf)

    def test_missing_gradients_are_skipped_and_clearing_sets_none(self):
        parameters = [
            torch.ones(2, requires_grad=True),
            torch.ones(3, requires_grad=True),
        ]
        state = initialize_adam_optimizer_state(parameters)
        parameters[0].grad = torch.ones(2)
        apply_adam_step_to_all_parameters(parameters, state, 0.1)
        torch.testing.assert_close(parameters[1], torch.ones(3))
        self.assertEqual(state["m"][1].count_nonzero().item(), 0)
        self.assertEqual(state["v"][1].count_nonzero().item(), 0)
        zero_all_parameter_gradients(parameters)
        self.assertTrue(all(p.grad is None for p in parameters))
        before = parameters[0].detach().clone()
        first_moment = state["m"][0].clone()
        apply_adam_step_to_all_parameters(parameters, state, 0.1)
        torch.testing.assert_close(parameters[0], before)
        torch.testing.assert_close(state["m"][0], first_moment)
        self.assertEqual(state["t"], 2)

    def test_update_is_detached_and_initial_buffers_match_parameter_metadata(self):
        p = torch.ones(2, 3, dtype=torch.float64, requires_grad=True)
        state = initialize_adam_optimizer_state([p])
        for buffer in (state["m"][0], state["v"][0]):
            self.assertEqual(
                (buffer.shape, buffer.dtype, buffer.device),
                (p.shape, p.dtype, p.device),
            )
            self.assertEqual(buffer.count_nonzero().item(), 0)
            self.assertFalse(buffer.requires_grad)
        delta = compute_adam_parameter_update(p, p, 0.1, 1e-9)
        self.assertFalse(delta.requires_grad)

    def test_invalid_inputs_fail_before_advancing_state(self):
        parameters = [torch.ones(2, requires_grad=True)]
        for kwargs in (
            {"beta1": 1},
            {"beta2": -0.1},
            {"epsilon": 0},
            {"learning_rate": -1},
        ):
            state = initialize_adam_optimizer_state(parameters)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                apply_adam_step_to_all_parameters(
                    parameters, state, **({"learning_rate": 0.1} | kwargs)
                )
            self.assertEqual(state["t"], 0)
        with self.assertRaises(ValueError):
            apply_adam_step_to_all_parameters(
                parameters, {"m": [], "v": [], "t": 0}, 0.1
            )
        with self.assertRaises(ValueError):
            apply_adam_bias_correction(torch.ones(2), torch.ones(2), 0.9, 0.98, 0)
