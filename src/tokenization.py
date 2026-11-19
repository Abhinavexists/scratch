# Tokenization & Vocabulary
#
# Transformers operate on integer token IDs rather than raw text. Tokenization
# converts text into discrete tokens, and vocabulary construction assigns each
# unique token a stable integer ID.
#
# The preprocessing pipeline consists of the following steps:
#
# 1. Vocabulary construction:
#    - Reserve special tokens (<pad>, <bos>, <eos>, <unk>) before corpus tokens.
#    - Assign IDs in first-seen order to maintain deterministic mappings.
#    - Use a set for efficient duplicate detection while preserving vocabulary
#      insertion order through a list.
#
# 2. Reverse vocabulary mapping:
#    - Maintain an ID-to-token mapping for decoding predicted token IDs back
#      into human-readable tokens.
#    - token_to_id: token -> integer ID
#    - id_to_token: integer ID -> token
#
# 3. Sentence encoding:
#    - Split sentences into whitespace-delimited tokens.
#    - Map each token to its corresponding vocabulary ID.
#    - Map out-of-vocabulary (OOV) tokens to the reserved <unk> ID.
#
# 4. Sentence decoding:
#    - Convert a sequence of integer IDs back into their corresponding tokens
#      using the reverse vocabulary mapping.
#
# 5. Sequence padding and truncation:
#    - Neural networks process batches as fixed-shape tensors.
#    - Pad shorter sequences with <pad> ID and truncate longer sequences
#      to a common maximum sequence length.
#    - Each encoded sequence therefore has shape (max_len,).
#
# 6. Batch construction:
#    - Stack padded sequences into a single tensor of shape (B, L), where
#      B is batch size and L is the fixed sequence length.
#    - Use torch.long (int64) because embedding layers expect integer indices.
#
# The resulting batch of token IDs is passed to an embedding layer:
#
#       X = Embedding(token_ids)
#
# The embedding layer performs a lookup in a learned embedding matrix
# of shape (vocab_size, d_model), producing dense representations of shape
# (B, L, d_model).


from collections.abc import Sequence


def build_token_to_id_vocab(
    sentences: list[str],
    special: Sequence[str] = ("<pad>", "<bos>", "<eos>", "<unk>"),
) -> dict[str, int]:
    if len(set(special)) != len(special):
        raise ValueError("Special tokens must be unique.")
    vocab = list(special)
    for sentence in sentences:
        for token in sentence.split():
            if token and token not in vocab:
                vocab.append(token)
    return {token: idx for idx, token in enumerate(vocab)}


def build_id_to_token_vocab(token_to_id: dict[str, int]) -> dict[int, str]:
    return {idx: token for token, idx in token_to_id.items()}


def encode_sentence_to_ids(
    sentence: str, token_to_id: dict[str, int], unk_token: str = "<unk>"
) -> list[int]:
    if unk_token not in token_to_id:
        raise ValueError(f"Vocabulary must contain the unknown token {unk_token!r}.")
    return [
        token_to_id.get(token, token_to_id[unk_token]) for token in sentence.split()
    ]


def decode_ids_to_token(ids: list[int], id_to_token: dict[int, str]) -> list[str]:
    return [id_to_token[idx] for idx in ids]


def pad_id_sequence(ids: list[int], max_len: int, pad_id: int) -> list[int]:
    if max_len < 0:
        raise ValueError("max_len must be nonnegative.")
    if len(ids) < max_len:
        ids.extend([pad_id] * (max_len - len(ids)))
    return ids[:max_len]
