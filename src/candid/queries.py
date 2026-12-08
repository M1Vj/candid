"""Option-query module: K learned queries decoded in the same forward pass.

Follows the DETR / Perceiver-IO pattern cited in the design: a fixed bank
of learned query vectors cross-attends to the backbone memory in one pass
and emits K option representations of shape (B, K, D).

Design choice: we use one cross-attention block (nn.MultiheadAttention,
batch_first) plus a residual MLP and LayerNorm. Alternatives rejected:
a full Transformer decoder stack (heavier, needs more data to train on a
4-day budget) and pure slot-attention iteration (needs a reconstruction
decoder we do not have for text decisions).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class OptionQueryModule(nn.Module):
    def __init__(self, dim: int, n_options: int, n_heads: int = 4, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.n_options = n_options
        self.dim = dim
        self.query_embed = nn.Parameter(torch.randn(n_options, dim, generator=g) * 0.1)
        self.cross_attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Linear(2 * dim, dim),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, pooled: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """Return option representations (B, K, D) in one forward pass."""
        B = pooled.shape[0]
        # Condition queries on the pooled input (broadcast add) so options
        # depend on the input, not just the learned prior.
        q = self.query_embed.unsqueeze(0).expand(B, -1, -1) + pooled.unsqueeze(1)
        attn_out, _ = self.cross_attn(q, memory, memory)
        h = self.norm1(q + attn_out)
        return self.norm2(h + self.mlp(h))
