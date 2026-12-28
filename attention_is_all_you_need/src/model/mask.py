# Attention Masking
#
# Self-attention computes relationships between every query position and every
# key position. However, not every token should be allowed to attend to every
# other token.
#
# Attention masks restrict these relationships by identifying which attention
# positions are valid. They are applied to attention scores before softmax:
#
#       scores = (Q @ K.transpose(-2, -1)) / sqrt(d_k)
#       scores = scores.masked_fill(~mask, -inf)
#       attention_weights = softmax(scores, dim=-1)
#
# True indicates an allowed attention position; False indicates a blocked one.
#
# 1. Padding Mask:
#    - Identifies valid tokens by comparing token IDs against the padding ID.
#    - Valid tokens receive True; padding positions receive False.
#    - Shape: (B, 1, 1, L)
#    - The singleton dimensions allow broadcasting across attention heads
#      and query positions.
#
#       padding_mask[b, 0, 0, j] = (token_ids[b, j] != pad_id)
#
# 2. Causal Mask:
#    - Prevents a query position from attending to future key positions.
#    - Constructed using a lower-triangular matrix.
#    - The diagonal is included, allowing a token to attend to itself.
#    - Shape: (1, 1, L, L)
#
#       causal_mask[i, j] = True if j <= i, else False
#
#    - Singleton dimensions allow broadcasting across batches and heads.
#
# 3. Combined Mask:
#    - Combines padding and causal restrictions using element-wise logical AND.
#    - An attention position is allowed only when both masks permit it.
#    - Broadcasting combines (B, 1, 1, L) and (1, 1, L, L).
#    - Resulting shape: (B, 1, L, L)
#
#       combined_mask = padding_mask & causal_mask
#
# The combined mask is used in autoregressive decoders to ensure that each
# token attends only to valid, non-padding tokens at its current or earlier
# positions, preventing access to future tokens during autoregressive training.

import torch
from torch import Tensor


def build_padding_mask(token_ids: Tensor, pad_id: int) -> Tensor:
    mask = token_ids != pad_id
    return mask.unsqueeze(1).unsqueeze(2)


def build_causal_mask(seq_len: int) -> Tensor:
    if seq_len < 0:
        raise ValueError("seq_len must be nonnegative.")

    mask = torch.tril(torch.ones(seq_len, seq_len))
    return mask.unsqueeze(0).unsqueeze(0).bool()


def combine_padding_and_causal_masks(
    padding_mask: Tensor, causal_mask: Tensor
) -> Tensor:
    return padding_mask & causal_mask
