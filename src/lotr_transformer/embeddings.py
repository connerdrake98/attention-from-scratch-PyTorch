"""
ScaledEmbedding and PositionalEncoding
- PositionalEncoding uses sin/cos with frequencies as used in "Attention Is All You Need" paper
"""

import math
import torch
from torch import nn
from torch.autograd import Variable

class ScaledEmbedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.embedding = nn.Embedding(num_embeddings, embedding_dim)
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x)
        return emb * math.sqrt(self.embedding_dim)

class PositionalEncoding(nn.Module):
    """
    Adds positional encodings to input embeddings
    pe[:, 0::2] = sin(pos / (10000^(2i/d_model)))
    pe[:, 1::2] = cos(pos / (10000^(2i/d_model)))
    """
    def __init__(self, d_model: int, dropout: float, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe: torch.Tensor = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = 1 / (10000 ** (torch.arange(0., d_model, 2) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # shape (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, d_model)
        x = x + Variable(self.pe[:, :x.size(1)], requires_grad=False)
        return self.dropout(x)
