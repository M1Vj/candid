"""CANDID Phase 2 Pillar 2: Partition-DPP (D5P4), Reward-Masked DQO, and Dream Helpers.

Pure PyTorch / NumPy implementations with zero heavy external dependencies:
  - ``partition_dpp_greedy_map``: Partition-constrained greedy Cholesky DPP MAP inference
    (Lys et al. 2026, D5P4, arXiv:2603.19146) selecting K survivors from M=2K parallel
    diffusion trajectories across K transversal parent pairs.
  - ``reward_masked_dqo_reward``: Execution-verified Reward-Masked DQO set reward
    R_set(S_K) = sum r_k + eta * log det(I_K + gamma * diag(r_soft) S diag(r_soft))
    (Chen et al. 2025, arXiv:2509.04784), confining diversity strictly to the verified-
    correct manifold.
  - ``dream_shift_logits``: Exact Dream-7B 1-token logit shift helper.
  - ``von_neumann_kernel_entropy`` & ``geometric_support_score``: Matchability features
    for Pillar 3 (CAELUM arXiv:2611.10738 & Xu et al. arXiv:2604.27914).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F


def dream_shift_logits(logits: torch.Tensor) -> torch.Tensor:
    """Apply Dream-7B's 1-token causal logit shift: [logits[:, :1], logits[:, :-1]]."""
    if logits.ndim != 3:
        raise ValueError(f"Expected 3D logits (B, L, V), got shape {tuple(logits.shape)}")
    if logits.shape[1] == 0:
        return logits
    return torch.cat([logits[:, :1, :], logits[:, :-1, :]], dim=1)


def cosine_psd_kernel(embeddings: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Compute a strictly PSD normalized cosine similarity kernel S = (E_n E_n^T + 1)/2 + eps*I.

    Using (cos + 1) / 2 guarantees non-negative similarities in [0, 1] while preserving
    positive semi-definiteness (since E_n E_n^T >= 0 and J = 1 1^T >= 0).
    """
    E = np.asarray(embeddings, dtype=np.float64)
    if E.ndim != 2:
        raise ValueError(f"embeddings must be 2D (M, D), got shape {E.shape}")
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    En = E / norms
    cos = np.clip(En @ En.T, -1.0, 1.0)
    K = 0.5 * (cos + 1.0)
    K = 0.5 * (K + K.T)
    K[np.diag_indices_from(K)] += float(eps)
    return K


def partition_dpp_greedy_map(
    quality: Sequence[float] | np.ndarray,
    sim_kernel: np.ndarray,
    partition_groups: Sequence[Sequence[int]],
    beta: float = 1.0,
    eps: float = 1e-6,
) -> list[int]:
    """Partition-constrained greedy Cholesky DPP MAP selection (D5P4).

    Selects exactly one element from each disjoint group in ``partition_groups`` to
    maximize ``log det(L_S)`` where ``L = diag(exp(Q / beta)) @ sim_kernel @ diag(exp(Q / beta))``.
    Uses incremental Cholesky updates in O(K^2 * M) time.
    """
    q = np.asarray(quality, dtype=np.float64)
    S = np.asarray(sim_kernel, dtype=np.float64)
    M = len(q)
    if S.shape != (M, M):
        raise ValueError(f"sim_kernel shape {S.shape} != ({M}, {M})")
    if beta <= 0.0:
        raise ValueError(f"beta must be > 0, got {beta}")

    groups = [list(map(int, grp)) for grp in partition_groups]
    if not groups:
        return []
    seen_all: set[int] = set()
    for grp in groups:
        if not grp:
            raise ValueError("partition_groups cannot contain an empty group")
        for idx in grp:
            if idx < 0 or idx >= M:
                raise ValueError(f"group index {idx} out of range [0, {M - 1}]")
            if idx in seen_all:
                raise ValueError(f"duplicate index {idx} across partition_groups")
            seen_all.add(idx)

    # Stabilize quality exponentiation by subtracting max(Q) (adds constant to log-det)
    q_scaled = np.clip((q - np.max(q)) / float(beta), -30.0, 0.0)
    w = np.exp(q_scaled)
    L = (w[:, None] * S) * w[None, :]
    L = 0.5 * (L + L.T)
    L[np.diag_indices_from(L)] += float(eps)

    K = len(groups)
    di2 = np.diag(L).copy()  # residual squared norms d_i^2
    cis = np.zeros((K, M), dtype=np.float64)  # orthogonal projection rows

    remaining_groups = list(range(K))
    selected_by_group: dict[int, int] = {}

    for step in range(K):
        best_gain = -np.inf
        best_g_pos = -1
        best_idx = -1
        for g_pos in remaining_groups:
            for idx in groups[g_pos]:
                gain = float(di2[idx])
                if gain > best_gain:
                    best_gain = gain
                    best_g_pos = g_pos
                    best_idx = idx
        selected_by_group[best_g_pos] = best_idx
        remaining_groups.remove(best_g_pos)

        if step + 1 == K:
            break

        # Cholesky rank-1 update for all candidates in remaining groups
        d_sel = np.sqrt(max(float(di2[best_idx]), 1e-12))
        if step == 0:
            ei = L[best_idx, :] / d_sel
        else:
            proj = cis[:step, best_idx] @ cis[:step, :]
            ei = (L[best_idx, :] - proj) / d_sel
        cis[step, :] = ei
        di2 = np.maximum(di2 - ei * ei, 1e-12)

    # Return in original partition group order for deterministic alignment
    return [selected_by_group[g_idx] for g_idx in range(K)]


def reward_masked_dqo_reward(
    rewards: torch.Tensor,
    embeddings: torch.Tensor,
    eta: float = 0.25,
    gamma: float = 2.0,
    eps: float = 1e-5,
) -> dict[str, torch.Tensor]:
    """Compute execution-verified Reward-Masked DQO set reward & per-candidate credits.

    Formula:
        R_set(S_K) = sum_k r_k + eta * log det(I_K + gamma * diag(r_soft) S(e) diag(r_soft))

    Because ``r_soft = clamp(r, 0, 1)`` zeroes out incorrect candidates in the Gram matrix,
    diversity bonuses act strictly inside the verified-correct manifold: adding diverse
    *wrong* answers yields zero diversity bonus, while diverse *correct* answers earn
    log-det volume credit.
    """
    r = rewards.float()
    e = embeddings.float()
    if r.ndim == 1:
        r = r.unsqueeze(0)
        e = e.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False

    B, K = r.shape
    if e.shape[:2] != (B, K):
        raise ValueError(f"rewards shape {tuple(r.shape)} mismatches embeddings {tuple(e.shape)}")

    en = F.normalize(e, dim=-1)
    sim = 0.5 * (torch.bmm(en, en.transpose(1, 2)).clamp(-1.0, 1.0) + 1.0)  # (B, K, K) PSD
    r_soft = r.clamp(0.0, 1.0)
    eye = torch.eye(K, device=r.device, dtype=torch.float32).unsqueeze(0).expand(B, K, K)

    def _logdet_bonus(mask_vec: torch.Tensor) -> torch.Tensor:
        weighted = sim * (mask_vec.unsqueeze(2) * mask_vec.unsqueeze(1))
        mat = eye + float(gamma) * weighted + float(eps) * eye
        _, logdet = torch.linalg.slogdet(mat)
        return logdet

    full_logdet = _logdet_bonus(r_soft)  # (B,)
    set_reward = r.sum(dim=-1) + float(eta) * full_logdet

    # Leave-one-out marginal log-det credit per candidate (exact attribution for GRPO/DQO)
    marginal_div = torch.zeros(B, K, device=r.device, dtype=torch.float32)
    for k in range(K):
        loo_r = r_soft.clone()
        loo_r[:, k] = 0.0
        marginal_div[:, k] = (full_logdet - _logdet_bonus(loo_r)).clamp_min(0.0)

    cand_rewards = r + float(eta) * marginal_div

    if squeeze:
        return {
            "set_reward": set_reward.squeeze(0),
            "logdet_bonus": full_logdet.squeeze(0),
            "candidate_rewards": cand_rewards.squeeze(0),
            "marginal_diversity": marginal_div.squeeze(0),
        }
    return {
        "set_reward": set_reward,
        "logdet_bonus": full_logdet,
        "candidate_rewards": cand_rewards,
        "marginal_diversity": marginal_div,
    }


def von_neumann_kernel_entropy(sim_matrix: np.ndarray, eps: float = 1e-12) -> float:
    """Von Neumann entropy H_vN(K / tr(K)) of a PSD candidate similarity kernel."""
    K = np.asarray(sim_matrix, dtype=np.float64)
    if K.ndim != 2 or K.shape[0] != K.shape[1] or K.shape[0] == 0:
        raise ValueError(f"Expected non-empty square matrix, got shape {K.shape}")
    K = 0.5 * (K + K.T)
    eigvals = np.linalg.eigvalsh(K)
    eigvals = np.maximum(eigvals, 0.0)
    tr = float(eigvals.sum())
    if tr <= eps:
        return 0.0
    p = eigvals / tr
    p = p[p > eps]
    return float(-(p * np.log(p)).sum())


def matchability_features(
    ver_probs: np.ndarray,
    candidate_embs: np.ndarray,
    context_emb: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Compute the 4 matchability features [p_null, U_epi, U_ale, r_geo] per query.

    Parameters
    ----------
    ver_probs:
        ``(N, K+1)`` verifier probabilities where index K is ``p_null``.
    candidate_embs:
        ``(N, K, D)`` candidate representations.
    context_emb:
        Optional ``(N, D)`` context representations for ``r_geo`` (falls back to
        mean pairwise candidate coherence when omitted).
    """
    P = np.asarray(ver_probs, dtype=np.float64)
    E = np.asarray(candidate_embs, dtype=np.float64)
    N, Kp1 = P.shape
    K = Kp1 - 1
    if E.shape[:2] != (N, K):
        raise ValueError(f"candidate_embs shape {E.shape} mismatches ver_probs {P.shape}")

    feats = np.zeros((N, 4), dtype=np.float64)
    for i in range(N):
        p_null = float(np.clip(P[i, K], 0.0, 1.0))
        p_real = P[i, :K]
        p_real_sum = float(p_real.sum())
        if p_real_sum > 1e-12:
            p_cond = p_real / p_real_sum
        else:
            p_cond = np.full(K, 1.0 / max(K, 1), dtype=np.float64)
        p_pos = p_cond[p_cond > 1e-12]
        u_ale = float(-(p_pos * np.log(p_pos)).sum())

        sim_k = cosine_psd_kernel(E[i], eps=1e-6)
        u_epi = von_neumann_kernel_entropy(sim_k)

        norms = np.linalg.norm(E[i], axis=1, keepdims=True)
        En = E[i] / np.where(norms > 1e-12, norms, 1.0)
        if context_emb is not None:
            c = np.asarray(context_emb[i], dtype=np.float64)
            cn = c / max(float(np.linalg.norm(c)), 1e-12)
            r_geo = float(np.max(En @ cn))
        else:
            # Weighted centroid alignment when context embedding is unavailable
            centroid = p_cond @ En
            r_geo = float(np.linalg.norm(centroid))

        feats[i] = [p_null, u_epi, u_ale, r_geo]
    return feats
