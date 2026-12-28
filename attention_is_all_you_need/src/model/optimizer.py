# Adam Optimizer
#
# Adam maintains moving averages of gradients and squared gradients, then
# uses bias-corrected estimates to scale each parameter update.
#
# 1. State initialization:
#    Allocate one zero-filled first-moment buffer m and second-moment buffer v
#    per parameter, preserving its shape, dtype, and device. Initialize t = 0.
#    Create this state once and reuse it with the same ordered parameter list.
#    Tied parameters must appear only once in that list.
#
# 2. Moment updates:
#       m_t = beta1 * m_prev + (1 - beta1) * grad
#       v_t = beta2 * v_prev + (1 - beta2) * grad^2
#
# 3. Bias correction:
#    Zero initialization biases early moment estimates toward zero:
#       m_hat = m_t / (1 - beta1^t)
#       v_hat = v_t / (1 - beta2^t)
#
# 4. Parameter update:
#       delta = learning_rate * m_hat / (sqrt(v_hat) + epsilon)
#       parameter -= delta
#
#    Update parameters without tracking gradients. This implementation uses
#    one global step per call and skips parameters whose gradient is None,
#    leaving their values and moment buffers unchanged. It therefore differs
#    from per-parameter step counting when gradients are intermittently absent.
#
# 5. Gradient clearing:
#    Set each parameter's .grad to None before the next backward pass so
#    gradients do not accumulate across training iterations unintentionally.
#
# Supply the learning rate externally, for example from the Noam schedule.

from typing import TypedDict

import torch
from torch import Tensor


class AdamState(TypedDict):
    m: list[Tensor]
    v: list[Tensor]
    t: int


# Allocate Adam m, v zero buffers and a step counter t=0.
def initialize_adam_optimizer_state(
    parameter_list: list[Tensor],
) -> AdamState:
    m = [torch.zeros_like(p) for p in parameter_list]
    v = [torch.zeros_like(p) for p in parameter_list]
    t = 0  # step counter

    return {"m": m, "v": v, "t": t}


def update_adam_first_moment(
    m_prev: Tensor,
    grad: Tensor,
    beta1: float,
) -> Tensor:
    m_t = beta1 * m_prev + (1 - beta1) * grad
    return m_t


def update_adam_second_moment(
    v_prev: Tensor,
    grad: Tensor,
    beta2: float,
) -> Tensor:
    v_t = beta2 * v_prev + (1 - beta2) * grad**2
    return v_t


def apply_adam_bias_correction(
    m_t: Tensor,
    v_t: Tensor,
    beta1: float,
    beta2: float,
    step: int,
) -> tuple[Tensor, Tensor]:
    if step <= 0:
        raise ValueError("step must be positive for bias correction.")

    m_hat = m_t / (1 - beta1**step)
    v_hat = v_t / (1 - beta2**step)

    return m_hat, v_hat


# Compute the update without building a gradient graph; the caller subtracts it.
@torch.no_grad()
def compute_adam_parameter_update(
    m_hat: Tensor,
    v_hat: Tensor,
    learning_rate: float,
    epsilon: float,
) -> Tensor:
    delta = learning_rate * m_hat / ((v_hat**0.5) + epsilon)
    return delta


# Update parameters in place using existing state; gradients are not cleared.
def apply_adam_step_to_all_parameters(
    parameter_list: list[Tensor],
    optimizer_state: AdamState,
    learning_rate: float,
    beta1: float = 0.9,
    beta2: float = 0.98,
    epsilon: float = 1e-9,
) -> AdamState:

    if not 0 <= beta1 < 1 or not 0 <= beta2 < 1:
        raise ValueError("beta1 and beta2 must be in [0, 1).")

    if learning_rate < 0 or epsilon <= 0:
        raise ValueError(
            "learning_rate must be nonnegative and epsilon must be positive."
        )

    if len(optimizer_state["m"]) != len(parameter_list) or len(
        optimizer_state["v"]
    ) != len(parameter_list):
        raise ValueError(
            "Optimizer moment buffers must match the parameter list length."
        )

    optimizer_state["t"] += 1
    step = optimizer_state["t"]

    with torch.no_grad():
        for i, parameter in enumerate(parameter_list):
            if parameter.grad is None:
                continue

            m_t = update_adam_first_moment(
                optimizer_state["m"][i], parameter.grad, beta1
            )
            v_t = update_adam_second_moment(
                optimizer_state["v"][i], parameter.grad, beta2
            )

            optimizer_state["m"][i] = m_t
            optimizer_state["v"][i] = v_t

            m_hat, v_hat = apply_adam_bias_correction(m_t, v_t, beta1, beta2, step)
            delta = compute_adam_parameter_update(m_hat, v_hat, learning_rate, epsilon)

            parameter.sub_(delta)

    return optimizer_state


# Clear the .grad of every parameter tensor before the next backward pass.
def zero_all_parameter_gradients(
    parameter_list: list[Tensor],
) -> None:
    for parameter in parameter_list:
        parameter.grad = None
