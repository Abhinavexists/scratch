import torch
from torch import Tensor


# Stack a list of equal-length padded id sequences into a 2D LongTensor batch.
def stack_padded_sequences_to_batch(padded_sequences: list[list[int]]) -> Tensor:
    if not padded_sequences:
        raise ValueError("padded_sequences must contain at least one sequence.")
    if any(len(sequence) != len(padded_sequences[0]) for sequence in padded_sequences):
        raise ValueError("All sequences must have the same padded length.")
    return torch.tensor(padded_sequences, dtype=torch.long)
