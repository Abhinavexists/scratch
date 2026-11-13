# Tokenization & Vocabulary
#
# Transformers operate on integer IDs rather than raw text.
# The preprocessing pipeline therefore needs to:
# 1. Build a vocabulary that maps each unique token to a stable integer ID.
# 2. Reserve special tokens for padding, sequence boundaries, and unknown tokens.
# 3. Provide a reverse mapping to convert predicted IDs back into tokens.
# 4. Encode sentences using the vocabulary, mapping unseen tokens to <unk>.
# 5. Pad or truncate sequences to a fixed length so they can be batched into tensors.
#
# The resulting integer sequences are passed to the embedding layer,
# which converts token IDs into dense vector representations.


def build_token_to_id_vocab(
    sentences: list[str], special=("<pad>", "<bos>", "<eos>", "<unk>")
):
    vocab = list(special)
    for sentence in sentences:
        for token in sentence.split():
            if token and token not in vocab:
                vocab.append(token)
    return {token: idx for idx, token in enumerate(vocab)}


def build_id_to_token_vocab(token_to_id: dict):
    return {idx: token for token, idx in token_to_id.items()}


def encode_sentence_to_ids(sentence: str, token_to_id: dict, unk_token="<unk>"):
    return [
        token_to_id.get(token, token_to_id[unk_token]) for token in sentence.split()
    ]


def decode_ids_to_token(ids, id_to_token: dict):
    return [id_to_token[idx] for idx in ids]


def pad_id_sequence(ids: list, max_len: int, pad_id: int):
    if len(ids) < max_len:
        ids.extend([pad_id] * (max_len - len(ids)))
    return ids[:max_len]
