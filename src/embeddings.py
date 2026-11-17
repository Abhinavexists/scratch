# Sinusoidal Positional Encoding
#
# Transformers use self-attention to process tokens, but attention alone does not
# inherently encode the sequential order of tokens. Positional encodings inject
# information about token positions into their embedding representations.
#
# The original Transformer uses deterministic sinusoidal positional encodings:
#
# PE(pos, 2i)   = sin(pos / 10000^(2i / d_model))
# PE(pos, 2i+1) = cos(pos / 10000^(2i / d_model))
#
# Where:
# - pos: Position of a token in the sequence.
# - i: Frequency-pair index corresponding to two consecutive feature dimensions.
# - d_model: Embedding dimension.
#
# The implementation follows these steps:
# 1. Generate position indices [0, 1, ..., max_len - 1].
# 2. Compute frequency divisors:
#       div_term[i] = 10000^(-2i / d_model)
#    Each divisor is shared by one sine/cosine feature pair.
# 3. Initialize a positional encoding matrix of shape (max_len, d_model).
# 4. Populate even feature dimensions (0, 2, 4, ...) using sine.
# 5. Populate odd feature dimensions (1, 3, 5, ...) using cosine.
#
# Broadcasting computes the position-frequency combinations without explicit
# Python loops:
#       position: (max_len, 1)
#       div_term: (d_model // 2,) for even d_model
#       result:   (max_len, d_model // 2)
#
# The resulting matrix contains a distinct positional representation for every
# sequence position, with different dimensions oscillating at different frequencies.
#
# Finally, positional encodings are added to scaled token embeddings:
#
#       X = Embedding(token) * sqrt(d_model) + PE
#
# This combines learned semantic representations with deterministic positional
# information before the representations enter the Transformer layers.
#
# Note: For odd d_model, the frequency vector must contain ceil(d_model / 2)
# entries, since there is one frequency for each even feature dimension.

import math

import torch


def scale_embeddings_by_sqrt_d_model(embeddings, d_model):
    return math.sqrt(d_model) * embeddings


def compute_positional_div_term(d_model):
    # return a 1D FloatTensor of length d_model // 2 holding the sinusoidal frequency divisors
    indices = torch.arange(0, d_model, 2, dtype=torch.float32)
    return 10000 ** ((-2 * indices) / d_model)


def build_position_index_column(max_len):
    return torch.arange(max_len, dtype=torch.float32).unsqueeze(1)


def fill_even_indices_with_sin(pe, position, div_term):
    pe[:, 0::2] = torch.sin(position * div_term)
    return pe


def fill_odd_indices_with_cos(pe, position, div_term):
    pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
    return pe


# Assemble the (max_len, d_model) sinusoidal positional encoding matrix.
def build_sinusoidal_positional_encoding(max_len, d_model):
    position = build_position_index_column(max_len)
    div_term = compute_positional_div_term(d_model)
    pe = torch.zeros(max_len, d_model)
    fill_even_indices_with_sin(pe, position, div_term)
    fill_odd_indices_with_cos(pe, position, div_term)
    return pe


# add the first L rows of positional_encoding to embedded_batch and return the sum.
def add_positional_encoding_to_embeddings(embedded_batch, positional_encoding):
    L = embedded_batch.shape[1]
    return embedded_batch + positional_encoding[:L, :].unsqueeze(0)
