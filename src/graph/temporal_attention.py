"""
Temporal Attention — attends over a sequence of graph embeddings
captured at different timestamps to produce a temporally-aware hash.

Given a satellite that captures the same location at t1, t2, ..., tN,
this module learns which timestamps are most informative for the
current semantic state.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class TemporalAttention(nn.Module):
    """
    Multi-head self-attention over a time series of graph embeddings.

    Input:  (B, T, D) — B batches, T timestamps, D embedding dim
    Output: (B, D) — temporally-aggregated embedding
    """

    def __init__(self, embed_dim: int = 256, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert embed_dim % num_heads == 0

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(embed_dim)

        # Learnable temporal position encoding
        self.max_len = 64
        self.pos_encoding = nn.Embedding(self.max_len, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, D) temporal sequence of embeddings

        Returns:
            (B, D) aggregated embedding
        """
        B, T, D = x.shape

        # Add positional encoding
        positions = torch.arange(T, device=x.device)
        x = x + self.pos_encoding(positions).unsqueeze(0)

        # Multi-head attention
        Q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        scale = math.sqrt(self.head_dim)
        attn_weights = torch.matmul(Q, K.transpose(-2, -1)) / scale
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = self.dropout(attn_weights)

        attn_output = torch.matmul(attn_weights, V)
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, D)

        # Residual + norm
        x = self.norm(x + self.out_proj(attn_output))

        # Aggregate: mean pool over time
        return x.mean(dim=1)
