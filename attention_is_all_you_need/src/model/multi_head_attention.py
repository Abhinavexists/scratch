# Multi-Head Attention
#
# Multi-head attention lets each query retrieve information through several
# learned projections. Each head computes attention over its own query, key,
# and value features, allowing different relationships to be represented.
#
# The computation follows five stages:
#
# 1. Query, key, and value projections:
#    Apply separate learned linear projections to the input representations:
#
#       Q = query @ W_Q^T
#       K = key @ W_K^T
#       V = value @ W_V^T
#
# 2. Head splitting:
#    Split each projected feature dimension into num_heads groups, then move
#    the head axis before the sequence axis:
#
#       (B, L, d_model) -> (B, L, num_heads, d_k)
#                      -> (B, num_heads, L, d_k)
#
#    Here, d_k = d_model // num_heads. The projected feature dimension must
#    be divisible by num_heads. This implementation uses the same feature
#    dimension for queries, keys, and values.
#
# 3. Per-head attention:
#    Compute scaled dot-product attention independently for every head:
#
#       head = softmax((Q_h @ K_h^T) / sqrt(d_k)) @ V_h
#
#    An optional boolean mask is applied before softmax, using True for
#    allowed positions and False for blocked positions. Its shape must be
#    broadcastable to (B, num_heads, Lq, Lk).
#
# 4. Head merging:
#    Move the head axis after the sequence axis and combine head features:
#
#       (B, num_heads, Lq, d_k) -> (B, Lq, num_heads, d_k)
#                              -> (B, Lq, d_model)
#
# 5. Output projection:
#    Apply a learned linear projection to mix information from all heads:
#
#       output = merged_heads @ W_O^T
#
# B is batch size; Lq and Lk are query and key sequence lengths. Keys and
# values share the same sequence length, which may differ from Lq.
#
# The forward function returns the projected context and attention weights.
# With square d_model projections, their shapes are (B, Lq, d_model) and
# (B, num_heads, Lq, Lk), respectively.

from torch import Tensor

from attention_is_all_you_need.src.model.scalar_dot_product_attention import (
    scaled_dot_product_attention,
)


def split_last_dim_into_heads(tensor: Tensor, num_heads: int) -> Tensor:
    # Split the projected feature dimension into equal-sized attention heads.
    batch_size, seq_len, d_model = tensor.shape

    if num_heads <= 0 or d_model == 0 or d_model % num_heads != 0:
        raise ValueError(
            "num_heads must be positive and evenly divide a positive d_model."
        )

    return tensor.reshape(batch_size, seq_len, num_heads, d_model // num_heads)


def transpose_heads_before_sequence(split_tensor: Tensor) -> Tensor:
    # Move the head axis before the sequence axis for per-head attention.
    return split_tensor.permute(0, 2, 1, 3)


def merge_heads_back_to_model_dim(multi_head_tensor: Tensor) -> Tensor:
    # Restore sequence order before combining the head and feature axes.
    batch_size, num_heads, seq_len, d_k = multi_head_tensor.shape
    multi_head_tensor = multi_head_tensor.permute(0, 2, 1, 3)
    return multi_head_tensor.reshape(batch_size, seq_len, num_heads * d_k)


def apply_linear_projection(
    x: Tensor, weight: Tensor, bias: Tensor | None = None
) -> Tensor:
    # Project the last dimension using weights shaped (out_features, in_features).
    return x @ weight.T + bias if bias is not None else x @ weight.T


def split_qkv_into_heads(
    q: Tensor, k: Tensor, v: Tensor, num_heads: int
) -> tuple[Tensor, Tensor, Tensor]:
    # Arrange Q, K, and V as (B, num_heads, L, d_k), using each sequence length.
    q = split_last_dim_into_heads(q, num_heads)
    k = split_last_dim_into_heads(k, num_heads)
    v = split_last_dim_into_heads(v, num_heads)

    q = transpose_heads_before_sequence(q)
    k = transpose_heads_before_sequence(k)
    v = transpose_heads_before_sequence(v)

    return q, k, v


def multi_head_scaled_dot_product_attention(
    q_h: Tensor,
    k_h: Tensor,
    v_h: Tensor,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    # Compute context and attention weights independently for each head.
    return scaled_dot_product_attention(q_h, k_h, v_h, mask)


def merge_heads_and_project_output(
    context: Tensor, w_o: Tensor, b_o: Tensor | None = None
) -> Tensor:
    # Combine head features and mix them through the output projection.
    merged_head = merge_heads_back_to_model_dim(context)
    return apply_linear_projection(merged_head, w_o, b_o)


def assemble_multi_head_attention_forward(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    w_q: Tensor,
    w_k: Tensor,
    w_v: Tensor,
    w_o: Tensor,
    num_heads: int,
    mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    # Project inputs, compute attention across heads, and project the merged context.
    q = apply_linear_projection(query, w_q)
    k = apply_linear_projection(key, w_k)
    v = apply_linear_projection(value, w_v)

    q_h, k_h, v_h = split_qkv_into_heads(q, k, v, num_heads)
    context, attention_weights = multi_head_scaled_dot_product_attention(
        q_h, k_h, v_h, mask
    )

    return merge_heads_and_project_output(context, w_o, None), attention_weights
