"""Distribution head over the model's own options + abstain channel.

Maps (B, K, D) option vectors to (B, K+1) logits where index K is the
explicit none/abstain (noul) channel. The abstain logit is read from the
pooled context plus the mean option vector, so "none of these" is a
function of the whole set, not of one slot.

Design choice: per-option scalar scorer (linear on tanh projection) plus
a separate abstain MLP. Alternative rejected: an extra (K+1)-th learned
query slot, which would entangle abstention with option recall.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class OptionDistributionHead(nn.Module):
    def __init__(self, dim: int, seed: int = 0) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.scorer = nn.Sequential(nn.Linear(dim, dim), nn.Tanh(), nn.Linear(dim, 1))
        self.abstain_mlp = nn.Sequential(nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, 1))
        # Keep init deterministic even though Sequential inits randomly.
        torch.manual_seed(seed)
        for m in list(self.scorer.modules()) + list(self.abstain_mlp.modules()):
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.05)
                nn.init.zeros_(m.bias)
        _ = g  # generator consumed for API symmetry

    def forward(self, option_reprs: torch.Tensor, pooled: torch.Tensor) -> torch.Tensor:
        B, K, D = option_reprs.shape
        opt_scores = self.scorer(option_reprs).squeeze(-1)  # (B, K)
        ctx = torch.cat([pooled, option_reprs.mean(dim=1)], dim=-1)  # (B, 2D)
        abst = self.abstain_mlp(ctx).squeeze(-1)  # (B,)
        return torch.cat([opt_scores, abst.unsqueeze(1)], dim=1)  # (B, K+1)
