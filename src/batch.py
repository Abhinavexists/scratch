import torch


# Stack a list of equal-length padded id sequences into a 2D LongTensor batch.
def stack_padded_sequences_to_batch(padded_sequences):
    return torch.tensor(padded_sequences, dtype=torch.long)
