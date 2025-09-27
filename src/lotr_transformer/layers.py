"""
Multi-Head Attention and DecoderLayer.

- MultiHeadedAttention: projects inputs into queries/keys/values for each head,
  applies attention in each head, then final linear layer
- DecoderLayer: masked self-attention -> add&norm -> FFN -> add&norm with dropout
"""

import torch
from torch import nn

from .attention import attention

class MultiHeadedAttention(nn.Module):
    def __init__(self, h: int, d_model: int):
        super().__init__()
        assert d_model % h == 0, "d_model must be divisible by n of heads"
        self.n_heads = h
        self.d_model = d_model
        self.d_head = d_model // h
        self.final_ll = nn.Linear(d_model, d_model)

        # Per the notebook, use per-head linear layers for q/k/v
        self.query_lls = nn.ModuleList([nn.Linear(d_model, self.d_head) for _ in range(self.n_heads)])
        self.key_lls   = nn.ModuleList([nn.Linear(d_model, self.d_head) for _ in range(self.n_heads)])
        self.value_lls = nn.ModuleList([nn.Linear(d_model, self.d_head) for _ in range(self.n_heads)])

    def forward(self, q_seq_embedding: torch.Tensor, kv_seq_embedding: torch.Tensor, mask: torch.Tensor):
        """
        Inputs: (B, S, d_model), mask: (S, S)
        Returns: (B, S, d_model)
        """
        B, S, _ = q_seq_embedding.shape

        # Stack heads -> (B, H, S, d_head)
        queries = torch.stack([ll(q_seq_embedding)  for ll in self.query_lls], dim=1)
        keys    = torch.stack([ll(kv_seq_embedding) for ll in self.key_lls],   dim=1)
        values  = torch.stack([ll(kv_seq_embedding) for ll in self.value_lls], dim=1)

        attended = attention(queries, keys, values, mask)  # (B, H, S, d_head)
        combined = attended.reshape(B, S, self.d_model)    # concat heads
        return self.final_ll(combined)

class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, h: int, dropout: float = 0.1):
        super().__init__()
        self.mha = MultiHeadedAttention(h, d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        x_attn = self.mha(x, x, mask)
        x = self.norm1(x + self.dropout(x_attn))
        x_ff = self.ffn(x)
        x = self.norm2(x + self.dropout(x_ff))
        return x
