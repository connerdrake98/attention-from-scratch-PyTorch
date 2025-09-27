"""
TransformerDecoder model: ScaledEmbedding + PositionalEncoding + N DecoderLayers + Linear head
"""

import torch
from torch import nn

from .embeddings import ScaledEmbedding, PositionalEncoding
from .layers import DecoderLayer

class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size: int, N: int = 4, d_model: int = 256, d_ff: int = 512,
                 h: int = 4, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.embed = ScaledEmbedding(vocab_size, d_model)
        self.pe = PositionalEncoding(d_model, dropout, max_len=max_len)
        self.layers = nn.ModuleList([DecoderLayer(d_model, d_ff, h, dropout) for _ in range(N)])
        self.head = nn.Linear(d_model, vocab_size)

        # Xavier init for faster convergence (per notebook note)
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        """
        x: (B, S) tensor of token ids (long format)
        mask: (S, S) causal mask
        """
        x = self.embed(x)         # (B, S, d_model)
        x = self.pe(x)            # add positional encodings
        for layer in self.layers:
            x = layer(x, mask)
        return self.head(x)       # logits (B, S, vocab_size)
