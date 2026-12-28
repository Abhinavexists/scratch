# Scaled Dot-Product Attention
#
# Attention allows each query token to determine how much information to
# retrieve from other tokens by comparing its query vector against their key
# vectors. The resulting attention weights are then used to combine value
# vectors into contextual representations.
#
# The computation follows four stages:
#
# 1. Similarity scores:
#    Compute Q @ K^T to measure the compatibility between every query and key.
#    The result has shape (..., Lq, Lk), where Lq and Lk are query and key
#    sequence lengths.
#
# 2. Scaling and masking:
#    Divide scores by sqrt(d_k) to prevent their magnitude from growing too
#    large with the key dimension, which can make softmax gradients too small.
#    Optionally, apply a boolean mask by replacing disallowed positions with
#    -inf so they receive zero probability after softmax.
#
# 3. Softmax:
#    Normalize scores along the key dimension to obtain attention weights.
#    Fully masked rows need special handling because softmax over all -inf
#    values produces NaNs. These rows are temporarily made safe and their
#    resulting attention weights are explicitly set to zero.
#
# 4. Weighted value aggregation:
#    Multiply the attention weights by V to obtain the final context vectors.
#    Each query's context is a weighted sum of the value vectors.
#
# Q: (..., Lq, d_k)    K: (..., Lk, d_k)    V: (..., Lk, d_v)
# Scores / weights: (..., Lq, Lk)
# Context:           (..., Lq, d_v)
#
# The mask uses True for allowed positions and False for blocked positions.

import math

import torch
from torch import Tensor


def compute_raw_attention_scores(query: Tensor, key: Tensor) -> Tensor:
    return query @ key.transpose(-1, -2)


def scale_attention_scores(scores: Tensor, d_k: int) -> Tensor:
    if d_k <= 0:
        raise ValueError("d_k must be positive to scale attention scores.")

    return scores / math.sqrt(d_k)


def mask_attention_scores_with_neg_inf(scores: Tensor, mask: Tensor) -> Tensor:
    if mask.dtype != torch.bool:
        raise TypeError(
            "mask must be boolean: True for allowed positions, False for blocked ones."
        )

    return scores.masked_fill(~mask, float("-inf"))


def softmax_attention_weights(masked_scores: Tensor) -> Tensor:
    fully_masked = torch.isneginf(masked_scores).all(dim=-1, keepdim=True)

    safe_scores = masked_scores.masked_fill(fully_masked, 0.0)
    weights = torch.softmax(safe_scores, dim=-1)

    # # Ensure fully masked rows produce zero attention weights
    return weights.masked_fill(fully_masked, 0.0)


def apply_attention_weights_to_values(
    attention_weights: Tensor, value: Tensor
) -> Tensor:
    return torch.matmul(attention_weights, value)


def scaled_dot_product_attention(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    # Identify rows where every score is -inf and Replace fully masked rows with zeros to avoid NaNs
    raw_attention_scores = compute_raw_attention_scores(query, key)

    scaled_attention_scores = scale_attention_scores(
        raw_attention_scores, query.shape[-1]
    )

    if mask is not None:
        scaled_attention_scores = mask_attention_scores_with_neg_inf(
            scaled_attention_scores, mask
        )

    attention_weights = softmax_attention_weights(scaled_attention_scores)

    context = apply_attention_weights_to_values(attention_weights, value)

    return context, attention_weights
