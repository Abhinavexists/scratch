# Transformer Encoder-Decoder Forward Pass
#
# This module assembles the attention and feed-forward operations into a
# Transformer that maps source and target token IDs to vocabulary log
# probabilities. Parameters are supplied as tensors in dictionaries.
#
# The forward pass follows five stages:
#
# 1. Input representations:
#    Look up source and target embeddings, scale them by sqrt(d_model),
#    and add sinusoidal positional encodings:
#
#       X = src_embedding[src_ids] * sqrt(d_model) + source_PE
#       Y = tgt_embedding[tgt_ids] * sqrt(d_model) + target_PE
#
# 2. Attention masks:
#    Source padding masks block padded keys in encoder self-attention and
#    decoder cross-attention. Target masks combine padding restrictions
#    with a causal mask that prevents access to future target positions.
#    True allows attention; False blocks it.
#
# 3. Encoder stack:
#    Each layer applies self-attention followed by a position-wise FFN.
#    Both sublayers use residual addition followed by layer normalization:
#
#       hidden = LayerNorm(input + Sublayer(input))
#
#    Each layer receives the previous layer's output. An empty stack
#    returns its input unchanged.
#
# 4. Decoder stack:
#    Each layer applies masked self-attention, cross-attention, and an FFN,
#    with separate normalization parameters for each sublayer. Cross-attention
#    uses decoder states as queries and encoder outputs as keys and values.
#    Every decoder layer reads the same final encoder output.
#
# 5. Vocabulary projection:
#    Project decoder states to vocabulary logits, then apply log-softmax:
#
#       logits = decoder_output @ model_params["output_projection"].T
#       log_probs = log_softmax(logits, dim=-1)
#
# src_ids:        (B, S)       tgt_ids:        (B, T)
# encoder_output: (B, S, D)    decoder_output: (B, T, D)
# src_mask:       (B, 1, 1, S) tgt_mask:       (B, 1, T, T)
# log_probs:      (B, T, V)
#
# B is batch size; S and T are source and target lengths; D is d_model;
# V is target vocabulary size. Source and target lengths may differ.
# Model parameter dictionaries store embeddings and projection as (vocab_size, D).
# The final projection helper receives the transposed (D, V) projection view.
# Attention weights use (out_features, in_features); FFN weights use
# (in_features, out_features), as defined by their respective helpers.
#
# The caller supplies the target input sequence, including any right shift
# needed for training. This forward pass does not shift tokens or apply dropout.

from typing import TypedDict

import torch
from torch import Tensor

from attention_is_all_you_need.src.model.embeddings import (
    add_positional_encoding_to_embeddings,
    build_sinusoidal_positional_encoding,
    scale_embeddings_by_sqrt_d_model,
)
from attention_is_all_you_need.src.model.ffn import (
    apply_residual_add_and_norm,
    position_wise_feed_forward_network,
)
from attention_is_all_you_need.src.model.mask import (
    build_causal_mask,
    build_padding_mask,
    combine_padding_and_causal_masks,
)
from attention_is_all_you_need.src.model.multi_head_attention import (
    assemble_multi_head_attention_forward,
)


class ModelParams(TypedDict):
    src_embedding: Tensor
    tgt_embedding: Tensor
    encoder_layers: list[dict[str, Tensor]]
    decoder_layers: list[dict[str, Tensor]]
    output_projection: Tensor  # (target_vocab_size, d_model)


def encoder_layer_self_attention_sublayer(
    x: Tensor,
    w_q: Tensor,
    w_k: Tensor,
    w_v: Tensor,
    w_o: Tensor,
    gamma: Tensor,
    beta: Tensor,
    num_heads: int,
    src_mask: Tensor | None,
) -> Tensor:
    # Attend to source tokens, then add the residual and normalize.
    attention_output, _ = assemble_multi_head_attention_forward(
        x, x, x, w_q, w_k, w_v, w_o, num_heads, src_mask
    )
    return apply_residual_add_and_norm(x, attention_output, gamma, beta)


def encoder_layer_feed_forward_sublayer(
    x: Tensor,
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
    gamma: Tensor,
    beta: Tensor,
) -> Tensor:
    # Transform each source token, then add the residual and normalize.
    ffn = position_wise_feed_forward_network(x, w1, b1, w2, b2)
    return apply_residual_add_and_norm(x, ffn, gamma, beta)


def assemble_encoder_layer(
    x: Tensor,
    layer_params: dict[str, Tensor],
    num_heads: int,
    src_mask: Tensor | None,
) -> Tensor:
    """Apply attention and an FFN with separate normalization parameters.

    layer_params keys:
      self-attention: w_q, w_k, w_v, w_o, attn_gamma, attn_beta
      feed-forward: w1, b1, w2, b2, ffn_gamma, ffn_beta
    """
    p = layer_params

    attention_output = encoder_layer_self_attention_sublayer(
        x,
        p["w_q"],
        p["w_k"],
        p["w_v"],
        p["w_o"],
        p["attn_gamma"],
        p["attn_beta"],
        num_heads,
        src_mask,
    )

    return encoder_layer_feed_forward_sublayer(
        attention_output,
        p["w1"],
        p["b1"],
        p["w2"],
        p["b2"],
        p["ffn_gamma"],
        p["ffn_beta"],
    )


def stack_encoder_layers(
    x: Tensor,
    encoder_layer_params_list: list[dict[str, Tensor]],
    num_heads: int,
    src_mask: Tensor | None,
) -> Tensor:
    # Pass each layer's output to the next; an empty stack returns x unchanged.
    for layer_param in encoder_layer_params_list:
        x = assemble_encoder_layer(x, layer_param, num_heads, src_mask)
    return x


def decoder_layer_masked_self_attention_sublayer(
    y: Tensor,
    w_q: Tensor,
    w_k: Tensor,
    w_v: Tensor,
    w_o: Tensor,
    gamma: Tensor,
    beta: Tensor,
    num_heads: int,
    tgt_mask: Tensor | None,
) -> Tensor:
    # Attend only to target positions allowed by tgt_mask, then add-and-norm.
    context, _ = assemble_multi_head_attention_forward(
        y, y, y, w_q, w_k, w_v, w_o, num_heads, tgt_mask
    )
    return apply_residual_add_and_norm(y, context, gamma, beta)


def decoder_layer_cross_attention_sublayer(
    y: Tensor,
    encoder_output: Tensor,
    w_q: Tensor,
    w_k: Tensor,
    w_v: Tensor,
    w_o: Tensor,
    gamma: Tensor,
    beta: Tensor,
    num_heads: int,
    src_mask: Tensor | None,
) -> Tensor:
    # Query encoder outputs from target positions, then add-and-norm.
    if src_mask is not None and src_mask.ndim == 2:
        src_mask = src_mask.unsqueeze(1).unsqueeze(2)

    context, _ = assemble_multi_head_attention_forward(
        y, encoder_output, encoder_output, w_q, w_k, w_v, w_o, num_heads, src_mask
    )
    return apply_residual_add_and_norm(y, context, gamma, beta)


def decoder_layer_feed_forward_sublayer(
    y: Tensor,
    w1: Tensor,
    b1: Tensor,
    w2: Tensor,
    b2: Tensor,
    gamma: Tensor,
    beta: Tensor,
) -> Tensor:
    # Transform each target token, then add the residual and normalize.
    ffn = position_wise_feed_forward_network(y, w1, b1, w2, b2)
    return apply_residual_add_and_norm(y, ffn, gamma, beta)


def assemble_decoder_layer(
    y: Tensor,
    encoder_output: Tensor,
    layer_params: dict[str, Tensor],
    num_heads: int,
    src_mask: Tensor | None,
    tgt_mask: Tensor | None,
) -> Tensor:
    """Run a full decoder layer: masked self-attention, cross-attention, then FFN.

    layer_params keys (all torch tensors):
      masked self-attention : w_q_self, w_k_self, w_v_self, w_o_self, self_gamma, self_beta
      cross-attention       : w_q_cross, w_k_cross, w_v_cross, w_o_cross, cross_gamma, cross_beta
      feed-forward          : w1, b1, w2, b2, ffn_gamma, ffn_beta
    """
    p = layer_params

    y = decoder_layer_masked_self_attention_sublayer(
        y,
        p["w_q_self"],
        p["w_k_self"],
        p["w_v_self"],
        p["w_o_self"],
        p["self_gamma"],
        p["self_beta"],
        num_heads,
        tgt_mask,
    )

    y = decoder_layer_cross_attention_sublayer(
        y,
        encoder_output,
        p["w_q_cross"],
        p["w_k_cross"],
        p["w_v_cross"],
        p["w_o_cross"],
        p["cross_gamma"],
        p["cross_beta"],
        num_heads,
        src_mask,
    )

    return decoder_layer_feed_forward_sublayer(
        y,
        p["w1"],
        p["b1"],
        p["w2"],
        p["b2"],
        p["ffn_gamma"],
        p["ffn_beta"],
    )


def stack_decoder_layers(
    y: Tensor,
    encoder_output: Tensor,
    decoder_layer_params_list: list[dict[str, Tensor]],
    num_heads: int,
    src_mask: Tensor | None,
    tgt_mask: Tensor | None,
) -> Tensor:
    # Update target states through every layer while keeping encoder memory fixed.
    for layer_param in decoder_layer_params_list:
        y = assemble_decoder_layer(
            y, encoder_output, layer_param, num_heads, src_mask, tgt_mask
        )

    return y


def apply_final_output_projection(
    decoder_output: Tensor,
    output_projection_weight: Tensor,
    output_projection_bias: Tensor | None = None,
) -> Tensor:
    if (
        output_projection_weight.ndim != 2
        or decoder_output.shape[-1] != output_projection_weight.shape[0]
    ):
        raise ValueError(
            "output_projection_weight must have shape (d_model, vocab_size) matching decoder features."
        )

    # The projection is already in (d_model, vocab_size) order.
    logits = decoder_output @ output_projection_weight
    return logits if output_projection_bias is None else logits + output_projection_bias


def tie_output_projection_to_token_embeddings(
    token_embedding_weight: Tensor,
) -> Tensor:
    """Return an output projection weight that shares storage with token_embedding_weight.

    Input shape: (vocab_size, d_model). Output shape: (d_model, vocab_size).
    """
    if token_embedding_weight.ndim != 2:
        raise ValueError(
            "token_embedding_weight must have shape (vocab_size, d_model)."
        )

    # Transpose without copying so updates remain shared with the embeddings.
    return token_embedding_weight.T


def apply_log_softmax_over_vocab(
    logits: Tensor,
) -> Tensor:
    if logits.ndim == 0 or logits.shape[-1] == 0:
        raise ValueError("logits must have a nonempty vocabulary dimension.")
    # Normalize across vocabulary entries using numerically stable log-softmax.
    return torch.log_softmax(logits, dim=-1)


def run_transformer_forward(
    src_ids: Tensor,
    tgt_ids: Tensor,
    model_params: ModelParams,
    num_heads: int,
    pad_id: int,
) -> Tensor:
    if src_ids.ndim != 2 or tgt_ids.ndim != 2:
        raise ValueError(
            "src_ids and tgt_ids must have shape (batch_size, sequence_length)."
        )
    if src_ids.shape[0] != tgt_ids.shape[0]:
        raise ValueError("src_ids and tgt_ids must have the same batch size.")
    if src_ids.dtype not in (torch.int32, torch.int64) or tgt_ids.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise TypeError(
            "src_ids and tgt_ids must contain integer token IDs (int32 or int64)."
        )
    if (src_ids < 0).any() or (tgt_ids < 0).any():
        raise IndexError("Token IDs must be nonnegative.")

    # Both lookups use their own (vocab_size, d_model) embedding table.
    x = model_params["src_embedding"][src_ids]
    y = model_params["tgt_embedding"][tgt_ids]

    if x.shape[-1] != y.shape[-1]:
        raise ValueError("Source and target embeddings must have the same d_model.")
    if num_heads <= 0 or x.shape[-1] == 0 or x.shape[-1] % num_heads != 0:
        raise ValueError(
            "num_heads must be positive and evenly divide a positive d_model."
        )

    src_pe = build_sinusoidal_positional_encoding(x.shape[1], x.shape[-1]).to(x)
    tgt_pe = build_sinusoidal_positional_encoding(y.shape[1], y.shape[-1]).to(y)
    x = add_positional_encoding_to_embeddings(
        scale_embeddings_by_sqrt_d_model(x, x.shape[-1]), src_pe
    )
    y = add_positional_encoding_to_embeddings(
        scale_embeddings_by_sqrt_d_model(y, y.shape[-1]), tgt_pe
    )

    src_mask = build_padding_mask(src_ids, pad_id)
    tgt_padding_mask = build_padding_mask(tgt_ids, pad_id)
    causal_mask = build_causal_mask(tgt_ids.shape[1]).to(tgt_ids.device)
    tgt_mask = combine_padding_and_causal_masks(tgt_padding_mask, causal_mask)

    encoder_output = stack_encoder_layers(
        x, model_params["encoder_layers"], num_heads, src_mask
    )
    decoder_output = stack_decoder_layers(
        y,
        encoder_output,
        model_params["decoder_layers"],
        num_heads,
        src_mask,
        tgt_mask,
    )
    # Adapt stored (vocab_size, d_model) weights to the projection helper's order.
    logits = apply_final_output_projection(
        decoder_output, model_params["output_projection"].T
    )
    return apply_log_softmax_over_vocab(logits)
