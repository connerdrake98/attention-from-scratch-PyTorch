"""
Attention Utils:
- attention(): scaled dot-product attention, can broadcast over batch and head dims
- create_mask(): upper-triangular -inf mask to disable look-ahead.
"""

import math
import torch

def attention(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, mask: torch.Tensor | None):
    """
    Compute Scaled Dot-Product Attention
    Shapes:
      query: (B, ..., S, D)
      key:   (B, ..., S, D)
      value: (B, ..., S, D)
      mask:  (S, S) with zeros on/below diagonal and -inf above, broadcasts through batch / head dims
    Returns:
      output: (B, ..., S, D)
    """
    # QK^T / sqrt(d)
    scores = query @ key.transpose(-1, -2) / math.sqrt(query.size(-1))
    if mask is not None:
        scores = scores + mask  # broadcast over leading dims
    probs = torch.softmax(scores, dim=-1)
    return probs @ value

def create_mask(sequence_length: int, device: torch.device | None = None) -> torch.Tensor:
    """
    Mask where M[i,j] = 0 if j <= i else -inf to prevent look-ahead
    """
    m = torch.full((sequence_length, sequence_length), float("-inf"), device=device)
    return torch.triu(m, diagonal=1)
