# Transformer Parameter Initialization
#
# This module allocates trainable tensors for encoder layers, decoder layers,
# embedding lookups, and vocabulary projection, then collects them for an
# optimizer. Every newly allocated parameter is a leaf with requires_grad=True.
#
# 1. Weight matrices:
#    Use Xavier-normal initialization to control the spread of random values:
#
#       weight = randn(rows, cols) * sqrt(2 / (rows + cols))
#
#    Enable gradients after scaling so the resulting tensor remains a leaf.
#    Attention matrices have shape (d_model, d_model). FFN matrices have
#    shapes (d_model, d_ff) and (d_ff, d_model).
#
# 2. Biases and normalization:
#    Initialize linear biases and normalization shifts (beta) to zero.
#    Initialize normalization scales (gamma) to one. Each attention or FFN
#    sublayer receives its own normalization parameters.
#
# 3. Embeddings and output projection:
#    Store all three named weights as (vocab_size, d_model) tensors. The source
#    embedding is independent. When tie_weights=True, the target embedding
#    and output projection reference the same tensor; otherwise they are
#    initialized independently. The forward pass handles projection transposition.
#
# 4. Optimizer parameters:
#    Collect trainable tensors in encoder, decoder, then embedding dictionary
#    insertion order. Deduplicate by object identity so a tied tensor is
#    updated once, while distinct tensors with equal values remain separate.

import math

import torch
from torch import Tensor


def _xavier_normal_weight(rows: int, cols: int) -> Tensor:
    scale = math.sqrt(2.0 / (rows + cols))
    return (torch.randn(rows, cols) * scale).requires_grad_()


# Kaiming-normal alternative for ReLU with weights used as x @ weight.
# Here, rows is fan_in; attention projections use a different weight orientation.
# def _kaiming_normal_weight(rows: int, cols: int) -> Tensor:
#     scale = math.sqrt(2.0 / rows)
#     return (torch.randn(rows, cols) * scale).requires_grad_()


def init_encoder_layer_parameters(
    d_model: int, num_heads: int, d_ff: int
) -> dict[str, Tensor]:
    """Initialize one encoder layer's attention, FFN, and normalization tensors."""
    if d_model <= 0 or d_ff <= 0:
        raise ValueError("d_model and d_ff must be positive.")
    if num_heads <= 0 or d_model % num_heads != 0:
        raise ValueError("num_heads must be positive and evenly divide d_model.")

    return {
        # Self-attention projections.
        "w_q": _xavier_normal_weight(d_model, d_model),
        "w_k": _xavier_normal_weight(d_model, d_model),
        "w_v": _xavier_normal_weight(d_model, d_model),
        "w_o": _xavier_normal_weight(d_model, d_model),
        # Feed-forward network.
        "w1": _xavier_normal_weight(d_model, d_ff),
        "b1": torch.zeros(d_ff, requires_grad=True),
        "w2": _xavier_normal_weight(d_ff, d_model),
        "b2": torch.zeros(d_model, requires_grad=True),
        # Self-attention normalization.
        "attn_gamma": torch.ones(d_model, requires_grad=True),
        "attn_beta": torch.zeros(d_model, requires_grad=True),
        # Feed-forward normalization.
        "ffn_gamma": torch.ones(d_model, requires_grad=True),
        "ffn_beta": torch.zeros(d_model, requires_grad=True),
    }


def init_decoder_layer_parameters(
    d_model: int, num_heads: int, d_ff: int
) -> dict[str, Tensor]:
    """Initialize separate self-attention, cross-attention, and FFN parameters."""
    if d_model <= 0 or d_ff <= 0:
        raise ValueError("d_model and d_ff must be positive.")
    if num_heads <= 0 or d_model % num_heads != 0:
        raise ValueError("num_heads must be positive and evenly divide d_model.")

    return {
        # Masked self-attention projections.
        "w_q_self": _xavier_normal_weight(d_model, d_model),
        "w_k_self": _xavier_normal_weight(d_model, d_model),
        "w_v_self": _xavier_normal_weight(d_model, d_model),
        "w_o_self": _xavier_normal_weight(d_model, d_model),
        # Cross-attention projections.
        "w_q_cross": _xavier_normal_weight(d_model, d_model),
        "w_k_cross": _xavier_normal_weight(d_model, d_model),
        "w_v_cross": _xavier_normal_weight(d_model, d_model),
        "w_o_cross": _xavier_normal_weight(d_model, d_model),
        # Feed-forward network.
        "w1": _xavier_normal_weight(d_model, d_ff),
        "b1": torch.zeros(d_ff, requires_grad=True),
        "w2": _xavier_normal_weight(d_ff, d_model),
        "b2": torch.zeros(d_model, requires_grad=True),
        # Masked self-attention normalization.
        "self_gamma": torch.ones(d_model, requires_grad=True),
        "self_beta": torch.zeros(d_model, requires_grad=True),
        # Cross-attention normalization.
        "cross_gamma": torch.ones(d_model, requires_grad=True),
        "cross_beta": torch.zeros(d_model, requires_grad=True),
        # Feed-forward normalization.
        "ffn_gamma": torch.ones(d_model, requires_grad=True),
        "ffn_beta": torch.zeros(d_model, requires_grad=True),
    }


def init_embedding_and_projection_parameters(
    vocab_size: int, d_model: int, tie_weights: bool = True
) -> dict[str, Tensor]:
    """Initialize source/target embeddings and optionally tie projection to target."""
    if vocab_size <= 0 or d_model <= 0:
        raise ValueError("vocab_size and d_model must be positive.")

    src_embedding = _xavier_normal_weight(vocab_size, d_model)
    tgt_embedding = _xavier_normal_weight(vocab_size, d_model)
    output_projection = (
        tgt_embedding if tie_weights else _xavier_normal_weight(vocab_size, d_model)
    )

    return {
        # Source and target embedding lookups.
        "src_embedding": src_embedding,
        "tgt_embedding": tgt_embedding,
        # Vocabulary projection, optionally shared with the target embedding.
        "output_projection": output_projection,
    }


def collect_model_parameters_into_list(
    encoder_layer_params: list[dict[str, Tensor]],
    decoder_layer_params: list[dict[str, Tensor]],
    embedding_params: dict[str, Tensor],
) -> list[Tensor]:
    """Collect trainable tensors once, in encoder, decoder, then embedding order."""
    parameters = []
    seen = set()

    for params in (*encoder_layer_params, *decoder_layer_params, embedding_params):
        for tensor in params.values():
            # Identity preserves distinct tensors even when their values are equal.
            if tensor.requires_grad and id(tensor) not in seen:
                parameters.append(tensor)
                seen.add(id(tensor))

    return parameters
