# Greedy Decoding and Beam-Search Helpers
#
# These operations select tokens and extend candidate sequences during
# inference. Greedy decoding runs the full generation loop without updating
# model parameters; beam-search operations remain individual building blocks.
#
# 1. Greedy selection:
#    Select the highest-scoring vocabulary token independently for each
#    batch row. Argmax gives the same choice for logits and log probabilities.
#
# 2. Beam expansion:
#    Add each beam's cumulative log probability to its next-token log
#    probabilities. Flatten the resulting (K, V) scores to select the global
#    top k candidates, then recover their parent beams and vocabulary IDs:
#
#       beam_index = flat_index // V
#       token_id = flat_index % V
#
#    Gather the selected parent sequences and append one token per candidate.
#    A parent may produce several children, and k may differ from K.
#
# 3. Finished flags:
#    A beam remains finished once marked, or becomes finished when its new
#    token is the end token. After selecting candidates, the caller must
#    gather parent finished flags in the same order as the selected beams.
#
# 4. Final ranking:
#    Finished sequences can have different lengths, so store them in a list
#    and normalize each cumulative score using its own token count:
#
#       length_penalty = ((5 + length) / 6)^alpha
#       normalized_score = cumulative_log_probability / length_penalty
#
#    Length includes every token present in the supplied sequence, including
#    start/end tokens. Return the sequence with the highest normalized score.
#    alpha = 0 disables length normalization.
#
# 5. Greedy generation:
#    Start every example with start_id, run the model on each growing prefix,
#    and append the last position's argmax token. Preserve the first EOS and
#    append PAD for already-finished rows while other rows keep generating.
#    Stop when every row finishes or max_new_tokens tokens have been appended.
#    The returned LongTensor includes START, EOS when generated, and any padding
#    after EOS. Its shape is (B, generated_length + 1); zero requested tokens
#    returns only START. No gradient graph is built and source IDs are unchanged.
#    This initial implementation recomputes the encoder for every generated token.
#
# B is batch size; K is the number of current beams; V is vocabulary size;
# L is current sequence length. Candidate scores have shape (K, V), while
# selected beam indices, token IDs, and scores each have shape (k,).

from collections.abc import Sequence
from typing import TypedDict

import torch
from torch import Tensor

from attention_is_all_you_need.src.model.transformer import (
    ModelParams,
    run_transformer_forward,
)


class BeamCandidates(TypedDict):
    beam_indices: Tensor
    token_ids: Tensor
    scores: Tensor


class FinishedBeam(TypedDict):
    sequence: Tensor
    score: float


# Select one vocabulary token per batch row, returning shape (B,).
def pick_next_token_by_argmax(final_step_logits: Tensor) -> Tensor:
    return torch.argmax(final_step_logits, dim=1)


# Compute the length penalty using the complete supplied sequence length.
def compute_length_penalty(sequence_length: int, alpha: float) -> float:
    if sequence_length < 0:
        raise ValueError("sequence_length must be nonnegative.")
    return ((5 + sequence_length) / 6) ** alpha


# Broadcast running scores (K,) over next-token log probabilities (K, V).
def compute_candidate_scores(
    beam_scores: Tensor, next_token_log_probs: Tensor
) -> Tensor:
    if beam_scores.ndim != 1 or next_token_log_probs.ndim != 2:
        raise ValueError(
            "Expected beam_scores shaped (K,) and next_token_log_probs shaped (K, V)."
        )
    if beam_scores.shape[0] != next_token_log_probs.shape[0]:
        raise ValueError(
            "beam_scores and next_token_log_probs must have the same beam count."
        )
    return beam_scores.unsqueeze(-1) + next_token_log_probs


# Return the global top k candidates, ordered by descending cumulative score.
def select_top_k_candidates(candidate_scores: Tensor, k: int) -> BeamCandidates:
    if candidate_scores.ndim != 2:
        raise ValueError("candidate_scores must have shape (num_beams, vocab_size).")
    if not 1 <= k <= candidate_scores.numel():
        raise ValueError("k must be between 1 and the total number of candidates.")

    vocab_size = candidate_scores.shape[-1]
    scores, indices = torch.topk(candidate_scores.reshape(-1), k)

    return {
        "beam_indices": indices // vocab_size,
        "token_ids": indices % vocab_size,
        "scores": scores,
    }


# Gather parent rows and append tokens, returning (k, L + 1) without mutation.
def append_tokens_to_beam_sequences(
    beam_sequences: Tensor, beam_indices: Tensor, token_ids: Tensor
) -> Tensor:
    parents = beam_sequences[beam_indices]
    return torch.cat((parents, token_ids.unsqueeze(-1)), dim=-1)


# Return new finished flags: previously finished OR the new token is EOS.
def mark_finished_beams(
    token_ids: Tensor, finished_flags: Tensor, end_token_id: int
) -> Tensor:
    if finished_flags.dtype != torch.bool:
        raise TypeError("finished_flags must have dtype torch.bool.")

    return finished_flags | (token_ids == end_token_id)


# Rank variable-length finished sequences and return the winning normalized score.
def select_best_finished_beam(
    finished_sequences: Sequence[Tensor],
    finished_scores: Sequence[float | Tensor],
    alpha: float,
) -> FinishedBeam:
    if not finished_sequences:
        raise ValueError("finished_sequences must contain at least one sequence.")
    if len(finished_sequences) != len(finished_scores):
        raise ValueError("Each finished sequence must have exactly one score.")

    normalized_scores = [
        float(score) / compute_length_penalty(len(sequence), alpha)
        for sequence, score in zip(finished_sequences, finished_scores)
    ]

    best_index = max(
        range(len(normalized_scores)),
        key=lambda i: normalized_scores[i],
    )

    return {
        "sequence": finished_sequences[best_index],
        "score": normalized_scores[best_index],
    }


# Generate a batch of sequences, including START, without tracking gradients.
@torch.no_grad()
def greedy_decode(
    src_ids: Tensor,
    model_params: ModelParams,
    num_heads: int,
    pad_id: int,
    start_id: int,
    end_id: int,
    max_new_tokens: int,
) -> Tensor:
    if src_ids.ndim != 2:
        raise ValueError("src_ids must have shape (batch_size, source_length).")

    if src_ids.dtype not in (torch.int32, torch.int64):
        raise TypeError("src_ids must contain integer token IDs (int32 or int64).")

    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative.")

    vocab_size = model_params["tgt_embedding"].shape[0]

    if any(
        token_id < 0 or token_id >= vocab_size
        for token_id in (pad_id, start_id, end_id)
    ):
        raise ValueError(
            "pad_id, start_id, and end_id must be valid target vocabulary IDs."
        )

    generated = torch.full(
        (src_ids.shape[0], 1), start_id, dtype=torch.long, device=src_ids.device
    )
    finished = torch.zeros(src_ids.shape[0], dtype=torch.bool, device=src_ids.device)

    if src_ids.shape[0] == 0:
        return generated

    for _ in range(max_new_tokens):
        log_probabilities = run_transformer_forward(
            src_ids, generated, model_params, num_heads, pad_id
        )
        next_tokens = pick_next_token_by_argmax(log_probabilities[:, -1, :])
        next_tokens = next_tokens.masked_fill(finished, pad_id)
        generated = torch.cat((generated, next_tokens.unsqueeze(-1)), dim=-1)
        finished = mark_finished_beams(next_tokens, finished, end_id)
        if finished.all():
            break

    return generated
