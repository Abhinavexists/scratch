# Transformer Training, Learning-Rate Schedule, and Token Metrics
#
# These helpers prepare decoder inputs, compute the learning rate, construct
# smoothed targets, measure loss and accuracy, and run parameter updates.
#
# 1. Target shifting:
#    Prepend a start token to each target sequence and remove the last column:
#
#       [a, b, eos] -> [bos, a, b]
#
#    The result keeps shape (B, T), dtype, and device of the target IDs.
#
# 2. Noam learning rate:
#    Increase the learning rate linearly during warmup, then decay it with
#    the inverse square root of the optimizer update number:
#
#       lr = d_model^(-0.5) * min(step^(-0.5), step * warmup_steps^(-1.5))
#
#    Step zero returns zero before applying the formula.
#
# 3. Smoothed target distribution:
#    Fill vocabulary entries with epsilon / (V - 2), assign confidence
#    1 - epsilon to the gold token, then zero the pad column and padded rows.
#    For valid target positions, the remaining V - 2 entries share epsilon.
#    The confidence and padding helpers return new tensors without mutating
#    their inputs.
#
# 4. Loss and accuracy:
#    Sum -q * log(p) over positive target entries, then divide by the number
#    of non-pad targets. The tutorial's KL-named helper computes cross entropy;
#    it does not include the target-entropy term of mathematical KL divergence.
#    Accuracy compares argmax predictions with gold IDs at non-pad positions.
#    Clamping token counts to at least one avoids division by zero.
#
# 5. Batch training loss:
#    Shift gold targets to form decoder inputs, run the Transformer, construct
#    smoothed targets on the output's device and dtype, and average the loss
#    over non-padding gold positions. Gold targets remain unshifted for loss.
#
# 6. Training steps and loops:
#    Clear gradients, compute loss, backpropagate, calculate the Noam learning
#    rate, and apply Adam. Each step returns a Python float; the loop returns
#    one float per update and cycles through the supplied finite batches.
#    itertools.cycle retains visited batches for reuse.
#
#    Loop step numbers start at one on each call, independently of Adam's
#    persistent state counter. Repeated loop calls therefore restart the
#    learning-rate schedule while retaining the optimizer's moment history.
#
# B is batch size; T is target sequence length; V is vocabulary size.
# Token IDs have shape (B, T); log probabilities and smoothed targets have
# shape (B, T, V). Masks use True for matching positions.

from collections.abc import Iterable
from itertools import cycle
from typing import TypedDict

import torch
from torch import Tensor

from attention_is_all_you_need.src.model.optimizer import (
    AdamState,
    apply_adam_step_to_all_parameters,
    zero_all_parameter_gradients,
)
from attention_is_all_you_need.src.model.transformer import (
    ModelParams,
    run_transformer_forward,
)


class BatchTrainingConfig(TypedDict):
    pad_id: int
    start_id: int
    vocab_size: int
    smoothing: float
    num_heads: int


class TrainingConfig(BatchTrainingConfig):
    warmup_steps: int


# Shift each target sequence right, preserving its length, dtype, and device.
def shift_targets_right_with_start_token(
    target_ids: Tensor, start_token_id: int
) -> Tensor:
    if target_ids.ndim != 2:
        raise ValueError("target_ids must have shape (batch_size, sequence_length).")
    # Create one start token per sequence on the input tensor's device.
    start_column = target_ids.new_full((target_ids.shape[0], 1), start_token_id)
    return torch.cat((start_column, target_ids), dim=1)[:, :-1]


# Return the learning rate for a nonnegative optimizer update number.
def compute_noam_learning_rate(step: int, d_model: int, warmup_steps: int) -> float:
    if step < 0:
        raise ValueError("step must be nonnegative.")
    if d_model <= 0 or warmup_steps <= 0:
        raise ValueError("d_model and warmup_steps must be positive.")
    if step == 0:
        return 0.0

    return d_model**-0.5 * min(step**-0.5, step * warmup_steps**-1.5)


# Create a float32 tensor containing the mass for non-gold, non-pad classes.
def build_uniform_smoothing_distribution(
    shape: tuple[int, ...], vocab_size: int, epsilon: float
) -> Tensor:
    if vocab_size <= 2:
        raise ValueError("vocab_size must be greater than 2 for label smoothing.")
    if not 0 <= epsilon <= 1:
        raise ValueError("epsilon must be between 0 and 1.")
    return torch.full(shape, epsilon / (vocab_size - 2), dtype=torch.float32)


# Return a new distribution with confidence assigned to each gold token.
def set_confidence_on_gold_tokens(
    smoothed_distribution: Tensor, gold_token_ids: Tensor, confidence: float
) -> Tensor:
    if not 0 <= confidence <= 1:
        raise ValueError("confidence must be between 0 and 1.")
    return smoothed_distribution.scatter(
        dim=-1, index=gold_token_ids.unsqueeze(-1), value=confidence
    )


# Return a new distribution excluding PAD as a class and as a target position.
def zero_pad_column_and_pad_token_rows(
    smoothed_distribution: Tensor, gold_token_ids: Tensor, pad_id: int
) -> Tensor:
    if not 0 <= pad_id < smoothed_distribution.shape[-1]:
        raise ValueError("pad_id must be a valid vocabulary index.")
    padding_rows = (gold_token_ids == pad_id).unsqueeze(-1)
    padding_columns = (
        torch.arange(
            smoothed_distribution.shape[-1], device=smoothed_distribution.device
        )
        == pad_id
    )

    result = smoothed_distribution.masked_fill(
        padding_rows | padding_columns,
        0.0,
    )

    return result


# Return summed smoothed cross entropy, retaining the tutorial's KL name.
def compute_label_smoothed_kl_loss(
    log_probabilities: Tensor, smoothed_distribution: Tensor
) -> Tensor:
    if log_probabilities.shape != smoothed_distribution.shape:
        raise ValueError(
            "log_probabilities and smoothed_distribution must have the same shape."
        )
    positive = smoothed_distribution > 0

    q = smoothed_distribution[positive]
    log_p = log_probabilities[positive]

    # Select before taking products so zero targets never multiply -inf.
    return (-q * log_p).sum()


# Divide summed loss by the non-pad token count, clamped to at least one.
def average_loss_over_non_pad_tokens(
    total_loss: Tensor, gold_token_ids: Tensor, pad_id: int
) -> Tensor:
    count = (gold_token_ids != pad_id).sum()
    return total_loss / count.clamp_min(1)


# Return accuracy over non-pad targets, or zero when no valid targets exist.
def compute_token_accuracy_ignoring_pad(
    log_probabilities: Tensor, gold_token_ids: Tensor, pad_id: int
) -> Tensor:
    predictions = log_probabilities.argmax(dim=-1)
    non_pad = gold_token_ids != pad_id
    correct = (predictions == gold_token_ids) & non_pad
    return correct.sum() / non_pad.sum().clamp_min(1)


# Return the teacher-forced loss averaged over non-pad gold targets.
def compute_batch_training_loss(
    src_batch: Tensor,
    tgt_batch: Tensor,
    model_params: ModelParams,
    config: BatchTrainingConfig,
) -> Tensor:
    c = config
    confidence = 1.0 - c["smoothing"]

    decoder_input = shift_targets_right_with_start_token(tgt_batch, c["start_id"])

    log_probabilities = run_transformer_forward(
        src_batch, decoder_input, model_params, c["num_heads"], c["pad_id"]
    )

    smoothed = build_uniform_smoothing_distribution(
        log_probabilities.shape, c["vocab_size"], c["smoothing"]
    ).to(log_probabilities)

    conf_smoothed = set_confidence_on_gold_tokens(smoothed, tgt_batch, confidence)

    zero_pad_conf_smoothed = zero_pad_column_and_pad_token_rows(
        conf_smoothed, tgt_batch, c["pad_id"]
    )

    total_loss = compute_label_smoothed_kl_loss(
        log_probabilities, zero_pad_conf_smoothed
    )

    return average_loss_over_non_pad_tokens(total_loss, tgt_batch, c["pad_id"])


# Apply one backward/Adam update and return the pre-update loss as a float.
def run_training_step_with_backprop(
    src_batch: Tensor,
    tgt_batch: Tensor,
    parameter_list: list[Tensor],
    model_params: ModelParams,
    optimizer_state: AdamState,
    step_number: int,
    config: TrainingConfig,
) -> float:
    zero_all_parameter_gradients(parameter_list)

    loss = compute_batch_training_loss(src_batch, tgt_batch, model_params, config)
    loss.backward()

    lr = compute_noam_learning_rate(
        step_number,
        model_params["src_embedding"].shape[1],
        config["warmup_steps"],
    )
    apply_adam_step_to_all_parameters(parameter_list, optimizer_state, lr)

    return loss.item()


# Cycle through batches for num_steps updates, numbering this run from one.
def run_training_loop_for_steps(
    batches: Iterable[tuple[Tensor, Tensor]],
    parameter_list: list[Tensor],
    model_params: ModelParams,
    optimizer_state: AdamState,
    num_steps: int,
    config: TrainingConfig,
) -> list[float]:
    if num_steps < 0:
        raise ValueError("num_steps must be nonnegative.")

    losses = []
    batch_iterator = cycle(batches)
    for step_number in range(1, num_steps + 1):
        try:
            src_batch, tgt_batch = next(batch_iterator)
        except StopIteration as error:
            raise ValueError(
                "batches must contain at least one batch to train."
            ) from error

        loss = run_training_step_with_backprop(
            src_batch,
            tgt_batch,
            parameter_list,
            model_params,
            optimizer_state,
            step_number,
            config,
        )
        losses.append(loss)

    return losses
