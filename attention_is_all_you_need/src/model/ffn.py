# Position-Wise Feed-Forward Network and Sublayer Operations
#
# The feed-forward network transforms each token independently, using the
# same learned weights and biases at every sequence position. Residual
# connections, layer normalization, and dropout support the surrounding
# Transformer sublayers.
#
# The implementation provides four operations:
#
# 1. Position-wise feed-forward network:
#    Project each token into a hidden feature space, apply ReLU, and project
#    back to the model dimension:
#
#       hidden = ReLU(X @ W1 + b1)
#       output = hidden @ W2 + b2
#
#    X:      (B, L, d_model)
#    W1:     (d_model, d_ff)    b1: (d_ff,)
#    W2:     (d_ff, d_model)    b2: (d_model,)
#    hidden: (B, L, d_ff)      output: (B, L, d_model)
#
#    The weights are stored in input-by-output order and used directly
#    without transposing. B is batch size; L is sequence length.
#
# 2. Layer normalization:
#    Compute the mean and population variance across the last feature axis
#    independently for every token, then normalize and apply learned scale
#    and shift parameters:
#
#       normalized = (X - mean) / sqrt(variance + eps)
#       output = normalized * gamma + beta
#
#    gamma and beta have shape (d_model,). The positive eps stabilizes the
#    denominator, including when all features at a position are identical.
#
# 3. Residual addition and normalization:
#    Add a sublayer's output to its input before applying layer normalization:
#
#       output = LayerNorm(residual_input + sublayer_output)
#
#    Both inputs must have the same shape. This is the post-normalization
#    order used in the original Transformer.
#
# 4. Dropout with a supplied keep mask:
#    Keep selected elements and scale them by the inverse keep probability:
#
#       output = X * keep_mask / keep_prob
#
#    The caller supplies a binary mask broadcastable to X, sampled with
#    probability keep_prob of retaining each element. The scaling preserves
#    the expected activation values. For evaluation, bypass this operation
#    or use an all-ones mask with keep_prob = 1.

import torch
from torch import Tensor


def apply_ffn_first_linear_and_relu(x: Tensor, w1: Tensor, b1: Tensor) -> Tensor:
    y = b1 + x @ w1
    return torch.relu(y)


def apply_ffn_second_linear(hidden: Tensor, w2: Tensor, b2: Tensor) -> Tensor:
    return hidden @ w2 + b2


def position_wise_feed_forward_network(
    x: Tensor, w1: Tensor, b1: Tensor, w2: Tensor, b2: Tensor
) -> Tensor:
    hidden = apply_ffn_first_linear_and_relu(x, w1, b1)
    return apply_ffn_second_linear(hidden, w2, b2)


def compute_layer_norm_mean_and_variance(x: Tensor) -> tuple[Tensor, Tensor]:
    if x.ndim == 0 or x.shape[-1] == 0:
        raise ValueError(
            "x must have a nonempty feature dimension for layer normalization."
        )

    mean = x.mean(dim=-1, keepdim=True)
    variance = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
    return mean, variance


def normalize_and_scale_with_gamma_beta(
    x: Tensor, gamma: Tensor, beta: Tensor, eps: float = 1e-5
) -> Tensor:
    if not eps > 0:
        raise ValueError("eps must be positive to stabilize layer normalization.")

    mean, variance = compute_layer_norm_mean_and_variance(x)
    normalized = (x - mean) / torch.sqrt(variance + eps)
    return normalized * gamma + beta


def apply_residual_add_and_norm(
    residual_input: Tensor,
    sublayer_output: Tensor,
    gamma: Tensor,
    beta: Tensor,
    eps: float = 1e-5,
) -> Tensor:
    if residual_input.shape != sublayer_output.shape:
        raise ValueError("residual_input and sublayer_output must have the same shape.")

    residual_add = residual_input + sublayer_output
    return normalize_and_scale_with_gamma_beta(residual_add, gamma, beta, eps)


def apply_dropout_with_keep_mask(
    x: Tensor, keep_mask: Tensor, keep_prob: float
) -> Tensor:
    if not 0 < keep_prob <= 1:
        raise ValueError("keep_prob must be greater than 0 and at most 1.")

    return (x * keep_mask) / keep_prob
