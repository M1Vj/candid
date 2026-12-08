"""Option decoding strategies.

Both strategies turn (B, K, D) option vectors into comparable outputs:
lists of strings plus embedding matrices. Two are provided so they can be
compared head-to-head:

1. RetrievalDecoder -- fixed phrase table; each option vector picks its
   nearest phrase by cosine similarity. No learned parameters (beyond the
   table itself). Comparable, stable, paraphrase-sensitive baseline.
2. LearnedClassifierDecoder -- a learned linear map D -> P over the same
   phrase table indices, trained with cross-entropy. Same output
   signature, different inductive bias (can reweight dimensions).

Design choice: decode to phrase-table indices rather than free text, so
options are directly comparable and R@K is computable. Alternative
rejected: autoregressive verbalization (violates the one-pass constraint).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RetrievalDecoder:
    """Nearest-phrase decoding over a supplied phrase table."""

    def __init__(self, phrases: list[str], phrase_embs: torch.Tensor) -> None:
        assert len(phrases) == phrase_embs.shape[0]
        self.phrases = list(phrases)
        # L2-normalize once for cosine lookup.
        self.phrase_embs = F.normalize(phrase_embs.detach().float(), dim=1)

    def decode(self, option_reprs: torch.Tensor) -> dict:
        q = F.normalize(option_reprs.float(), dim=-1)  # (B, K, D)
        sims = q @ self.phrase_embs.T  # (B, K, P)
        idx = sims.argmax(dim=-1)  # (B, K)
        strings = [[self.phrases[j] for j in row] for row in idx.tolist()]
        return {"strings": strings, "indices": idx, "sims": sims}


class LearnedClassifierDecoder(nn.Module):
    """Learned linear classifier over the same phrase-table index space."""

    def __init__(self, dim: int, phrases: list[str], seed: int = 0) -> None:
        super().__init__()
        self.phrases = list(phrases)
        g = torch.Generator().manual_seed(seed)
        self.classifier = nn.Linear(dim, len(phrases))
        with torch.no_grad():
            self.classifier.weight.copy_(
                torch.randn(len(phrases), dim, generator=g) * 0.05
            )
            self.classifier.bias.zero_()

    def decode(self, option_reprs: torch.Tensor) -> dict:
        logits = self.classifier(option_reprs)  # (B, K, P)
        idx = logits.argmax(dim=-1)
        strings = [[self.phrases[j] for j in row] for row in idx.tolist()]
        return {"strings": strings, "indices": idx, "logits": logits}
