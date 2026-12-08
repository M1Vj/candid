"""Bipartite (Hungarian) set loss for option-query training.

Cost between predicted slot i and target j combines a classification term
(negative log-probability of target j under slot i) with a match term that
depends on ``match_cost``:

- ``"cosine"`` (default): 1 - cosine similarity between the generated
  option vector and the gold option embedding (the original behaviour);
- ``"exact"``: 0 if the normalized strings match, else 1. Requires
  ``pred_strings`` / ``target_strings``;
- ``"idf"``: 1 - IDF-weighted token overlap between the normalized
  strings. Requires ``pred_strings`` / ``target_strings`` (+ optional
  ``idf`` weights; computed from the targets when omitted).

Assignment (``solver``) is orthogonal to the cost:

- ``"exact"`` (default): optimal assignment via
  :func:`scipy.optimize.linear_sum_assignment` when scipy is installed,
  otherwise brute-force enumeration for small problems. This replaced the
  old greedy fallback above K=8, which silently degraded;
- ``"greedy"``: row-by-row greedy match, kept ONLY as an explicitly
  tested fallback (see ``tests/test_candid_losses.py``);
- ``"fixed"``: no-matching control — target j is assigned to slot j
  (``slot_for_target[j] == j``). Measures whether the assignment is doing
  any work at all.

Rectangular handling: the loss cost matrix is (K slots, T targets) with
K >= T. The assignment is solved on the transposed (T targets, K slots)
matrix so every target gets a distinct slot minimizing total cost
(``assign_targets_to_slots``). The legacy ``hungarian_assignment`` helper
(row -> col, n <= m) is kept for backward compatibility and now uses the
exact solver too.

Total loss = classification NLL on matched pairs + cosine distance on
matched pairs + lambda_brier * Brier proper-scoring term on the induced
distribution, so both recall and calibration get gradient signal. The
embedding term stays cosine regardless of ``match_cost`` so the ablation
isolates the assignment effect.
"""

from __future__ import annotations

import itertools
import math
import re
from collections import Counter
from typing import Sequence

import torch
import torch.nn.functional as F

try:  # exact solver; scipy is available on Colab and installable locally.
    from scipy.optimize import linear_sum_assignment as _lsap

    _HAVE_SCIPY = True
except Exception:  # pragma: no cover - exercised only when scipy missing
    _lsap = None
    _HAVE_SCIPY = False


# ---------------------------------------------------------------- solvers


def exact_assignment(cost: torch.Tensor) -> list[int]:
    """Min-cost assignment of rows -> columns (requires n <= m).

    Uses :func:`scipy.optimize.linear_sum_assignment` when available,
    otherwise brute-force permutation enumeration (feasible only for
    small n; raises ``ValueError`` for n > 8 without scipy).
    Returns the column index per row.
    """
    C = cost.detach().float()
    n, m = C.shape
    assert n <= m, f"need at least as many columns as rows, got {n}x{m}"
    if _HAVE_SCIPY:
        mat = C.cpu().numpy()
        row_ind, col_ind = _lsap(mat)
        # linear_sum_assignment returns rows in order for n <= m.
        order = sorted(zip(row_ind.tolist(), col_ind.tolist()))
        assert [r for r, _ in order] == list(range(n))
        return [c for _, c in order]
    if n > 8:
        raise ValueError(
            "exact assignment without scipy needs n <= 8; "
            "use greedy_assignment explicitly"
        )
    best, best_perm = None, None
    for perm in itertools.permutations(range(m), n):
        v = sum(float(C[i, perm[i]]) for i in range(n))
        if best is None or v < best:
            best, best_perm = v, list(perm)
    assert best_perm is not None
    return best_perm


def greedy_assignment(cost: torch.Tensor) -> list[int]:
    """Row-by-row greedy match (explicit fallback only).

    Row i takes its cheapest still-unused column. Deterministic;
    NOT optimal in general (see the equivalence test for K <= 8
    agreement rates on random matrices).
    """
    C = cost.detach().float()
    n, m = C.shape
    assert n <= m, f"need at least as many columns as rows, got {n}x{m}"
    used, assign = set(), []
    for i in range(n):
        row = [(float(C[i, j]), j) for j in range(m) if j not in used]
        row.sort()
        assign.append(row[0][1])
        used.add(row[0][1])
    return assign


def assignment_total(cost: torch.Tensor, assign: Sequence[int]) -> float:
    """Total cost of a row->column assignment (diagnostic, no grad)."""
    C = cost.detach().float()
    return float(sum(float(C[i, assign[i]]) for i in range(len(assign))))


def fixed_diagonal_assignment(n: int, m: int) -> list[int]:
    """No-matching control: row i -> column i (requires n <= m)."""
    assert n <= m, f"diagonal control needs n <= m, got {n}x{m}"
    return list(range(n))


def hungarian_assignment(cost: torch.Tensor) -> list[int]:
    """Backward-compatible entry point: exact assignment (rows -> cols)."""
    return exact_assignment(cost)


def assign_targets_to_slots(
    cost_KT: torch.Tensor, solver: str = "exact"
) -> list[int]:
    """Assign each of T targets to a distinct slot (K >= T).

    ``cost_KT`` is (K slots, T targets). Solved on the transpose
    (T targets as rows, K slots as columns) so every target is covered
    exactly once at minimum total cost. Returns ``slot_for_target[j]``.
    ``solver`` is one of ``"exact"``, ``"greedy"``, ``"fixed"``.
    """
    K, T = cost_KT.shape
    assert T <= K, f"need at least as many slots as targets, got K={K} T={T}"
    if solver == "fixed":
        return list(range(T))  # target j -> slot j, no matching
    cost_TK = cost_KT.detach().float().T  # (T, K), T <= K
    if solver == "exact":
        return exact_assignment(cost_TK)
    if solver == "greedy":
        return greedy_assignment(cost_TK)
    raise ValueError(f"unknown solver {solver!r}")


# ------------------------------------------------------- match-cost terms


def normalize_token(text: str) -> list[str]:
    """Lowercase alphanumeric tokens (whitespace/punctuation split)."""
    return re.findall(r"[a-z0-9]+", str(text).lower())


def compute_idf(documents: list[str]) -> dict[str, float]:
    """Smoothed IDF over a list of documents: log((N+1)/(df+1)) + 1."""
    N = max(len(documents), 1)
    df: Counter = Counter()
    for doc in documents:
        for tok in set(normalize_token(doc)):
            df[tok] += 1
    return {tok: math.log((N + 1.0) / (c + 1.0)) + 1.0 for tok, c in df.items()}


def idf_overlap(a: str, b: str, idf: dict[str, float] | None = None) -> float:
    """IDF-weighted token overlap in [0, 1] (1 = identical token sets).

    Weighted Jaccard: sum(idf(t) for t in A&B) / sum(idf(t) for t in A|B).
    Two empty token sets score 1.0; one empty scores 0.0. With ``idf=None``
    every token weighs 1 (plain Jaccard).
    """
    sa, sb = set(normalize_token(a)), set(normalize_token(b))
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    w = (lambda t: idf.get(t, 1.0)) if idf else (lambda t: 1.0)
    inter = sum(w(t) for t in sa & sb)
    union = sum(w(t) for t in sa | sb)
    return inter / union if union else 0.0


def _norm_str(text: str) -> str:
    collapsed = " ".join(str(text).split()).lower()
    try:
        value = float(collapsed)
    except ValueError:
        return collapsed
    if value.is_integer():
        return str(int(value))
    return repr(value)


def exact_match_term(pred: str, target: str) -> float:
    """0.0 on normalized string match, else 1.0."""
    return 0.0 if _norm_str(pred) == _norm_str(target) else 1.0


def match_term(
    pred: str,
    target: str,
    kind: str,
    idf: dict[str, float] | None = None,
) -> float:
    """Scalar match penalty in [0, ~1] for one predicted/target string pair."""
    if kind == "exact":
        return exact_match_term(pred, target)
    if kind == "idf":
        return 1.0 - idf_overlap(pred, target, idf)
    raise ValueError(f"unknown string match cost {kind!r}")


def build_match_cost(
    kind: str,
    logp_opt: torch.Tensor,
    qn: torch.Tensor,
    tn: torch.Tensor,
    pred_strings: list[str] | None = None,
    target_strings: list[str] | None = None,
    idf: dict[str, float] | None = None,
) -> torch.Tensor:
    """Build the (K, T) assignment cost matrix for one batch element.

    ``logp_opt``: (K,) log-probabilities over slots; ``qn``: (K, D)
    normalized option vectors; ``tn``: (T, D) normalized target vectors.
    Every cost = ``-logp_opt[i] + match_penalty(i, j)`` where the penalty
    is ``1 - cosine`` for ``"cosine"`` or the string penalty for
    ``"exact"`` / ``"idf"`` (embeddings then unused for the penalty).
    """
    K = logp_opt.shape[0]
    T = tn.shape[0]
    cost = torch.zeros(K, T)
    use_idf = dict(idf) if idf is not None else None
    if kind == "idf" and use_idf is None and pred_strings and target_strings:
        use_idf = compute_idf(list(target_strings) + list(pred_strings))
    for i in range(K):
        for j in range(T):
            if kind == "cosine":
                cos = float((qn[i] * tn[j]).sum())
                penalty = 1.0 - cos
            elif kind in ("exact", "idf"):
                assert pred_strings is not None and target_strings is not None, (
                    f"match_cost={kind!r} needs pred_strings and target_strings"
                )
                penalty = match_term(pred_strings[i], target_strings[j], kind, use_idf)
            else:
                raise ValueError(f"unknown match cost {kind!r}")
            cost[i, j] = -float(logp_opt[i]) + penalty
    return cost


# ---------------------------------------------------------------- set loss


def set_loss(
    option_reprs: torch.Tensor,
    dist_logits: torch.Tensor,
    target_indices: torch.Tensor,
    target_embs: torch.Tensor,
    lambda_brier: float = 0.5,
    match_cost: str = "cosine",
    solver: str = "exact",
    pred_strings: list[list[str]] | None = None,
    target_strings: list[list[str]] | None = None,
    idf: dict[str, float] | None = None,
) -> dict:
    """Compute the DETR-style set loss on one batch.

    option_reprs: (B, K, D); dist_logits: (B, K+1) incl. abstain channel.
    target_indices: (B, T) phrase-table indices of gold options, T <= K.
    target_embs: (B, T, D) gold phrase embeddings.
    match_cost: "cosine" (default), "exact", or "idf".
    solver: "exact" (default), "greedy", or "fixed" (diagonal control).
    pred_strings / target_strings: (B, K) / (B, T) strings, required
      unless match_cost == "cosine".

    Returns scalar tensors, including a differentiable ``loss`` for backward().
    Assignment is discrete and detached; gradients flow through the selected
    classification, embedding and Brier terms. For logging or JSON, explicitly
    use ``value.detach().item()``. Existing batch normalization, abstain exclusion
    and empty-target scoring semantics are unchanged.
    """
    B, K, D = option_reprs.shape
    T = target_indices.shape[1]
    assert T <= K
    if match_cost not in ("cosine", "exact", "idf"):
        raise ValueError(f"unknown match_cost {match_cost!r}")
    if solver not in ("exact", "greedy", "fixed"):
        raise ValueError(f"unknown solver {solver!r}")
    logp_opt = F.log_softmax(dist_logits[:, :K], dim=1)  # (B, K) over slots
    qn = F.normalize(option_reprs.float(), dim=-1)
    tn = F.normalize(target_embs.float(), dim=-1)
    # Python-number accumulation previously avoided half-precision overflow.
    # Keep that safety without detaching gradients or summing values for zero.
    acc_dtype = torch.float64 if logp_opt.dtype == torch.float64 else torch.float32
    cls_total = logp_opt[..., :0].sum(dtype=acc_dtype)
    emb_total = qn[..., :0].sum()
    brier_total = logp_opt[..., :0].sum(dtype=acc_dtype)
    for b in range(B):
        ps = pred_strings[b] if pred_strings is not None else None
        ts = target_strings[b] if target_strings is not None else None
        with torch.no_grad():
            cost = build_match_cost(
                match_cost, logp_opt[b], qn[b], tn[b], ps, ts, idf
            )
            slot_for_target = assign_targets_to_slots(cost, solver=solver)
        for j, i in enumerate(slot_for_target):
            cls_total = cls_total - logp_opt[b, i]
            cos = (qn[b, i] * tn[b, j]).sum()
            emb_total = emb_total + 1.0 - cos
        # Brier proper term on the induced K-way distribution (abstain excluded).
        p = F.softmax(dist_logits[b, :K], dim=0).to(acc_dtype)
        onehot = torch.zeros_like(p)
        onehot[slot_for_target[0] if T else 0] = 1.0
        brier_total = brier_total + ((p - onehot) ** 2).sum()
    n = max(B, 1)
    total = cls_total / n + emb_total / n + lambda_brier * brier_total / n
    return {"loss": total, "cls": cls_total / n, "emb": emb_total / n,
            "brier": brier_total / n}
