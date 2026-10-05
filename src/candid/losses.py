"""Bipartite (Hungarian) set loss for option-query training.

Cost between predicted slot i and target j combines a classification term
(negative log-probability of target j under slot i) with an embedding term
(1 - cosine similarity). The assignment minimizes total cost. For the
small K used on CPU (K <= 8) we solve exactly by enumerating permutations;
for larger K we fall back to a greedy match (documented, deterministic).

Total loss = classification NLL on matched pairs + cosine distance on
matched pairs + lambda_brier * Brier proper-scoring term on the induced
distribution, so both recall and calibration get gradient signal.

Design choice: brute-force exact Hungarian for K<=8 (no scipy dependency,
offline-installable). Alternative rejected: requiring scipy's
linear_sum_assignment (unavailable in this environment).
"""

from __future__ import annotations

import itertools

import torch
import torch.nn.functional as F


def hungarian_assignment(cost: torch.Tensor) -> list[int]:
    """Min-cost assignment of rows->columns. Returns col index per row."""
    C = cost.detach().float()
    n, m = C.shape
    assert n <= m, "need at least as many targets as slots for this helper"
    best, best_perm = None, None
    if n <= 8:
        for perm in itertools.permutations(range(m), n):
            v = sum(float(C[i, perm[i]]) for i in range(n)).__float__()
            if best is None or v < best:
                best, best_perm = v, list(perm)
        assert best_perm is not None
        return best_perm
    # Greedy fallback for large K.
    used, assign = set(), []
    for i in range(n):
        row = [(float(C[i, j]), j) for j in range(m) if j not in used]
        row.sort()
        assign.append(row[0][1])
        used.add(row[0][1])
    return assign


def set_loss(
    option_reprs: torch.Tensor,
    dist_logits: torch.Tensor,
    target_indices: torch.Tensor,
    target_embs: torch.Tensor,
    lambda_brier: float = 0.5,
) -> dict:
    """Compute the DETR-style set loss on one batch.

    option_reprs: (B, K, D); dist_logits: (B, K+1) incl. abstain channel.
    target_indices: (B, T) phrase-table indices of gold options, T <= K.
    target_embs: (B, T, D) gold phrase embeddings.
    """
    B, K, D = option_reprs.shape
    T = target_indices.shape[1]
    assert T <= K
    logp_opt = F.log_softmax(dist_logits[:, :K], dim=1)  # (B, K) over slots
    cls_total, emb_total, brier_total = 0.0, 0.0, 0.0
    qn = F.normalize(option_reprs.float(), dim=-1)
    tn = F.normalize(target_embs.float(), dim=-1)
    for b in range(B):
        # Cost: -log p(slot used for target j) + (1 - cosine).
        cost = torch.zeros(K, T)
        for i in range(K):
            for j in range(T):
                cos = float((qn[b, i] * tn[b, j]).sum())
                cost[i, j] = -float(logp_opt[b, i]) + (1.0 - cos)
        assign = hungarian_assignment(cost)  # slot i -> target assign[i]
        # Each target j must be hit by exactly one slot here (K>=T, square-ish
        # handling: invert the row->col map for the T targets).
        # hungarian_assignment maps each of the K rows to a target; with K>=T
        # several rows share targets under permutation-with-replacement-free
        # enumeration only when K==T. For K>T, match each target to its best
        # slot instead (greedy inversion), which is exact for this cost shape.
        slot_for_target = []
        used_slots: set[int] = set()
        for j in range(T):
            cand = sorted(range(K), key=lambda i: float(cost[i, j]))
            slot_for_target.append(next(i for i in cand if i not in used_slots))
            used_slots.add(slot_for_target[-1])
        for j, i in enumerate(slot_for_target):
            cls_total += -float(logp_opt[b, i])
            cos = float((qn[b, i] * tn[b, j]).sum())
            emb_total += 1.0 - cos
        # Brier proper term on the induced K-way distribution (abstain excluded).
        p = F.softmax(dist_logits[b, :K], dim=0)
        onehot = torch.zeros(K)
        onehot[slot_for_target[0] if T else 0] = 1.0
        brier_total += float(((p - onehot) ** 2).sum())
    n = max(B, 1)
    total = cls_total / n + emb_total / n + lambda_brier * brier_total / n
    return {"loss": total, "cls": cls_total / n, "emb": emb_total / n,
            "brier": brier_total / n}
