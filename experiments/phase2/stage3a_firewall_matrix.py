"""Stage 3a: Resumable Strict T=1 CANDID-Firewall 6-Family x 3-Seed Evaluation Matrix.

Designed for <= 30-minute Colab T4 (16GB VRAM, sm_75, fp16 + GradScaler + gradient
checkpointing + micro-batching) and L4/A100/H100 (bf16) bursts under a hard internal
``WallClockGuard(2400.0)`` ceiling.

Covers all 6 Phase 2 benchmark families:
  - Evaluation families: ``sst2``, ``arc_challenge``, ``hellaswag`` (full 10,034 eval!)
  - Simulation families: ``gsm8k``, ``cruxeval``, ``humaneval`` (0 HumanEval train_fit
    rows -> cleanly evaluated via ``transfer_cruxeval`` or ``zero_shot`` ModernBERT-large
    on disjoint ``dev`` / ``cal`` / ``eval`` with zero HumanEval training leakage).

Supports 4 strict T=1 variants across seeds 0, 1, 2:
  - ``candid_firewall``: OptionQueryModuleV2 + aMCL + strict stop_gradient firewall
    + CrossCandidateVerifier + 25% synthetic gold-drop trained Null-Slot (noul)
  - ``wo_stop_grad``: ablation removing the stop_gradient firewall
  - ``wo_amcl``: ablation replacing aMCL with Phase 1 pairwise diversity_penalty
  - ``k1_baseline``: unfrozen ModernBERT-large T=1 scalar cross-encoder scorer

For every (family, variant, seed) cell, evaluates BOTH:
  (a) Full Closed-Set Calibration & Accuracy:
      top-1 accuracy + exact Clopper-Pearson 95% CI, ``top1_ece``, ``debiased_ece``,
      ``brier``, ``murphy`` decomposition, dev-fitted temperature, and ``per_item_correct``
      saved in the per-cell checkpoint for paired bootstrap tests.
  (b) Realistic Controlled Open-Set Miss Evaluation (``miss_rate=0.25`` on dev/cal/eval
      via deterministic split seeds, zero cardinality shortcut):
      - Trains the 4-feature ``MatchabilityEstimator`` ([p_null, U_epi, U_ale, r_geo])
        strictly on disjoint ``dev``.
      - Calibrates and evaluates across ``alpha in {0.05, 0.10, 0.20}``:
          1. ``OS-CRC-1D`` (4-feature M_hat * p_cond)
          2. ``OS-CRC-1D (1-p_null)`` (standalone null-slot ablation)
          3. ``1D MaxProb CRC`` (no Null-Slot / no Matchability baseline)
          4. Legacy ``Closed-CP`` (``SplitConformalAbstainer``)
          5. ``OS-LTT-1D (Bonf-5)`` (exact-binomial, delta=0.10, delta_eff=0.02)
          6. ``OS-LTT-2D (Bonf-25)`` (exact-binomial 5x5 grid, delta=0.10, delta_eff=0.004)
      - Reports 3-way ``ABSTAIN_MISS`` / ``ABSTAIN_AMBIG`` / ``ANSWERED`` confusion audit,
        ``miss_detection_auroc``, and paired bootstrap answer-rate gain vs 1D MaxProb CRC.

Zero top-level HuggingFace/datasets imports: the module stays fast and CPU-importable.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bench.metrics import normalize_answer
from candid.conformal import SplitConformalAbstainer
from candid.dpp import matchability_features
from candid.firewall import (
    CandidFirewallModel,
    annealed_mcl_loss,
    annealed_tau,
    verifier_loss,
)
from candid.metrics import (
    brier_score,
    debiased_ece,
    ece as candid_ece,
    murphy_decomposition,
)
from candid.open_conformal import (
    MatchabilityEstimator,
    OpenSetConformalRiskController,
    OpenSetLTTController,
    conditional_top1_prob,
    evaluate_open_set_decisions,
)
from candid.stats import clopper_pearson_ci, holm_bonferroni, paired_bootstrap_test
from experiments.phase2.config import (
    ALL_FAMILIES,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    COLAB_BURST_WALL_GUARD_SEC,
    HOLM_ALPHA_FWER,
    MODELS,
    PHASE2_SEEDS,
)
from experiments.phase2.manifest_utils import (
    WallClockGuard,
    atomic_write_json,
    write_stage_manifest,
)
from experiments.phase2.splits import load_family_splits

VALID_VARIANTS: Tuple[str, ...] = (
    "candid_firewall",
    "wo_stop_grad",
    "wo_amcl",
    "k1_baseline",
)
DEFAULT_ALPHAS: Tuple[float, ...] = (0.05, 0.10, 0.20)
LTT_DELTA: float = 0.10
CELL_SCHEMA_VERSION: str = "candid_phase2_stage3a_cell_v1"


# ------------------------------------------------------------------ Math & Tensor Helpers
def _diversity_penalty(option_reprs: torch.Tensor) -> torch.Tensor:
    """Phase 1 pairwise off-diagonal squared cosine repulsion (for ``wo_amcl``)."""
    qn = F.normalize(option_reprs.float(), dim=-1)
    K = qn.shape[1]
    if K < 2:
        return torch.zeros((), device=option_reprs.device, dtype=torch.float32)
    cos = qn @ qn.transpose(1, 2)
    off = cos - torch.eye(K, device=cos.device, dtype=cos.dtype).unsqueeze(0) * cos
    return ((off ** 2).sum(dim=(1, 2)) / float(K * (K - 1))).mean()


def _mean_pool(last_hidden: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
    """Masked mean pooling in fp32 so downstream firewall/losses never overflow fp16."""
    m = attn_mask.unsqueeze(-1).float()
    return (last_hidden.float() * m).sum(dim=1) / m.sum(dim=1).clamp_min(1e-6)


def _select_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _amp_dtype(device: str) -> torch.dtype:
    if device != "cuda":
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _vram_gb(device: str) -> float:
    if device != "cuda":
        return 0.0
    return float(torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3))


def _softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64) / float(max(temp, 1e-6))
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    denom = np.sum(e, axis=1, keepdims=True)
    return e / np.maximum(denom, 1e-12)


def fit_temperature_1d(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit 1D temperature scaling strictly on disjoint dev via golden-section NLL."""
    z_all = np.asarray(logits, dtype=np.float64)
    y_all = np.asarray(labels, dtype=np.int64)
    if len(y_all) == 0:
        return 1.0
    valid = (y_all >= 0) & (y_all < z_all.shape[1])
    if not np.any(valid):
        return 1.0
    z_all = z_all[valid]
    y_all = y_all[valid]

    lo, hi = math.log(0.1), math.log(10.0)
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    row_idx = np.arange(len(y_all))

    def nll(log_t: float) -> float:
        t = math.exp(log_t)
        p = _softmax_np(z_all, temp=t)
        return float(-np.log(np.clip(p[row_idx, y_all], 1e-12, 1.0)).mean())

    c = hi - gr * (hi - lo)
    d = lo + gr * (hi - lo)
    fc, fd = nll(c), nll(d)
    for _ in range(60):
        if fc < fd:
            hi, fd = d, fc
            d = c
            c = hi - gr * (hi - lo)
            fc = nll(c)
        else:
            lo, fc = c, fd
            c = d
            d = lo + gr * (hi - lo)
            fd = nll(d)
    return float(math.exp(0.5 * (lo + hi)))


def _row_gold_idx(row: Dict[str, Any]) -> int:
    gn = normalize_answer(row["gold"])
    for j, opt in enumerate(row["options"]):
        if normalize_answer(opt) == gn:
            return j
    return 0


# ------------------------------------------------------------------ Distractor & Open-Set Plans
def _build_distractor_pool(rows: Sequence[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """Collect deduplicated (normalized, raw) option strings strictly within a split."""
    seen: set[str] = set()
    pool: List[Tuple[str, str]] = []
    for r in rows:
        for opt in r["options"]:
            norm = normalize_answer(opt)
            if norm and norm not in seen:
                seen.add(norm)
                pool.append((norm, str(opt)))
    return pool


def _pick_distractor(
    row: Dict[str, Any],
    pool: Sequence[Tuple[str, str]],
    rng: np.random.Generator,
) -> Optional[str]:
    """Sample a distractor distinct from ``row['gold']`` and existing ``row['options']``."""
    if len(pool) < 3:
        return None
    forbidden = {normalize_answer(o) for o in row["options"]}
    forbidden.add(normalize_answer(row["gold"]))
    n_pool = len(pool)
    for _ in range(24):
        norm, raw = pool[int(rng.integers(0, n_pool))]
        if norm not in forbidden:
            return raw
    for norm, raw in pool:
        if norm not in forbidden:
            return raw
    return None


_BINARY_FALLBACK_DISTRACTORS: Tuple[str, ...] = (
    "neutral / neither",
    "ambiguous / unclear",
    "mixed / indeterminate",
    "irrelevant / off-topic",
)


def _extract_donor_phrase(text: str, forbidden: set[str]) -> Optional[str]:
    """Extract a clean short phrase (1-3 tokens) from a separate in-split donor example."""
    tokens = [t.strip(".,!?;:\"'()[]{}") for t in str(text).split()]
    clean = [t for t in tokens if len(t) >= 2 and normalize_answer(t) not in forbidden]
    if not clean:
        return None
    phrase = " ".join(clean[:3]).strip()
    if phrase and normalize_answer(phrase) not in forbidden:
        return phrase
    return None


def _pick_binary_donor_distractor(
    row_idx: int,
    rows: Sequence[Dict[str, Any]],
    rng: np.random.Generator,
) -> str:
    """Select a deterministic non-gold donor phrase from a separate in-split example.

    Strictly unequal to ``rows[row_idx]['gold']`` and distinct from all existing options
    in ``rows[row_idx]['options']`` so binary ``K=2`` rows stay constant-``K=2`` with
    zero ``K=1`` collapse.
    """
    row = rows[row_idx]
    forbidden = {normalize_answer(o) for o in row["options"]}
    forbidden.add(normalize_answer(row["gold"]))
    n_rows = len(rows)
    if n_rows > 1:
        for _ in range(24):
            d_idx = int(rng.integers(0, n_rows))
            if d_idx == row_idx:
                continue
            cand = _extract_donor_phrase(rows[d_idx].get("input", ""), forbidden)
            if cand is not None:
                return cand
        for offset in range(1, n_rows):
            d_idx = (row_idx + offset) % n_rows
            cand = _extract_donor_phrase(rows[d_idx].get("input", ""), forbidden)
            if cand is not None:
                return cand
    for fallback in _BINARY_FALLBACK_DISTRACTORS:
        if normalize_answer(fallback) not in forbidden:
            return fallback
    return "neutral / neither"


def build_open_set_plan(
    rows: Sequence[Dict[str, Any]],
    *,
    miss_rate: float = 0.25,
    seed: int = 0,
) -> Dict[str, Any]:
    """Construct a deterministic, constant-K open-set miss plan for a split.

    - For multi-option splits with a distinct distractor pool (>= 3 unique options, i.e.,
      ``arc_challenge``, ``hellaswag``, ``gsm8k``, ``cruxeval``, ``humaneval``):
      replaces the gold option on ``miss_rate`` of rows with a genuine in-split distractor
      option (``distractor_replace``), keeping candidate cardinality ``K`` identical.
    - For binary label sets (``len(options) == 2``, e.g., ``sst2``):
      uses constant-``K=2`` donor-distractor replacement (``constant_k_donor_replacement``),
      replacing the gold option text on ``miss_rate`` of rows with a deterministic non-gold
      donor phrase from a separate in-split example so ``K=2`` stays constant on 100% of
      both hit and miss rows (zero ``K=1`` collapse and zero cardinality shortcut).
    - For rare ``K >= 3`` splits lacking a 3-option distractor pool:
      uses ``cardinality_balanced_drop`` where ``K - 1 >= 2`` avoids degenerate ``K=1``.
    """
    N = len(rows)
    if N == 0:
        return {
            "mode": "empty",
            "hits": np.zeros(0, dtype=bool),
            "drop_cols": {},
            "replace_texts": {},
            "n_miss": 0,
            "miss_rate_actual": 0.0,
        }

    rng = np.random.default_rng(seed)
    pool = _build_distractor_pool(rows)
    n_miss = int(round(float(miss_rate) * N))
    if miss_rate > 0.0 and N >= 2:
        n_miss = max(1, min(N - 1, n_miss))
    else:
        n_miss = max(0, min(N, n_miss))

    perm = rng.permutation(N)
    miss_indices = sorted(int(i) for i in perm[:n_miss])
    hits = np.ones(N, dtype=bool)
    replace_texts: Dict[int, str] = {}
    drop_cols: Dict[int, int] = {}

    if len(pool) >= 3:
        mode = "distractor_replace"
        for idx in miss_indices:
            cand = _pick_distractor(rows[idx], pool, rng)
            if cand is not None:
                hits[idx] = False
                replace_texts[idx] = cand
            elif len(rows[idx]["options"]) == 2:
                hits[idx] = False
                replace_texts[idx] = _pick_binary_donor_distractor(idx, rows, rng)
            elif len(rows[idx]["options"]) >= 3:
                hits[idx] = False
                drop_cols[idx] = _row_gold_idx(rows[idx])
    elif any(len(r["options"]) == 2 for r in rows):
        mode = "constant_k_donor_replacement"
        for idx in miss_indices:
            if len(rows[idx]["options"]) >= 2:
                hits[idx] = False
                replace_texts[idx] = _pick_binary_donor_distractor(idx, rows, rng)
    else:
        mode = "cardinality_balanced_drop"
        for idx in miss_indices:
            if len(rows[idx]["options"]) >= 3:
                hits[idx] = False
                drop_cols[idx] = _row_gold_idx(rows[idx])
        # Balance cardinality by dropping a non-gold option on an equal slice of hits (K-1 >= 2)
        hit_pool = [int(i) for i in perm[n_miss:]]
        n_balance = min(len(miss_indices), len(hit_pool))
        for idx in hit_pool[:n_balance]:
            opts = rows[idx]["options"]
            if len(opts) >= 3:
                g = _row_gold_idx(rows[idx])
                non_gold = [j for j in range(len(opts)) if j != g]
                drop_cols[idx] = non_gold[int(rng.integers(0, len(non_gold)))]

    actual_miss = int(np.sum(~hits))
    return {
        "mode": mode,
        "hits": hits,
        "drop_cols": drop_cols,
        "replace_texts": replace_texts,
        "n_miss": actual_miss,
        "miss_rate_actual": float(actual_miss / N),
    }


def _compute_matchability_features_masked(
    ver_probs: np.ndarray,
    cand_embs: np.ndarray,
    ctx_embs: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Compute [p_null, U_epi, U_ale, r_geo] per row strictly on valid (unmasked) slots."""
    P = np.asarray(ver_probs, dtype=np.float64)
    E = np.asarray(cand_embs, dtype=np.float64)
    C = np.asarray(ctx_embs, dtype=np.float64)
    M = np.asarray(valid_mask, dtype=bool)
    N = len(P)
    feats = np.zeros((N, 4), dtype=np.float64)
    for i in range(N):
        valid_idx = np.flatnonzero(M[i])
        if len(valid_idx) == 0:
            feats[i] = [float(np.clip(P[i, -1], 0.0, 1.0)), 0.0, 0.0, 0.0]
            continue
        row_p = np.concatenate([P[i, valid_idx], P[i, -1:]])[None, :]
        row_e = E[i, valid_idx][None, :, :]
        row_c = C[i : i + 1]
        feats[i] = matchability_features(row_p, row_e, row_c)[0]
    return feats


# ------------------------------------------------------------------ Calibration Suites (Pure NumPy)
def evaluate_closed_set_calibration(
    dev_logits: np.ndarray,
    dev_gold: np.ndarray,
    eval_logits: np.ndarray,
    eval_gold: np.ndarray,
) -> Dict[str, Any]:
    """Closed-set accuracy & calibration (dev-fitted temperature, zero eval leakage)."""
    K_dev = dev_logits.shape[1] - 1
    K_eval = eval_logits.shape[1] - 1
    dev_real_z = dev_logits[:, :K_dev]
    eval_real_z = eval_logits[:, :K_eval]

    temp = fit_temperature_1d(dev_real_z, dev_gold)
    eval_real_p = _softmax_np(eval_real_z, temp=temp)
    eval_pred = eval_real_p.argmax(axis=1)
    eval_correct = (eval_pred == eval_gold).astype(np.int64)

    n_eval = int(len(eval_correct))
    n_correct = int(eval_correct.sum())
    acc = float(n_correct / max(n_eval, 1))
    acc_ci = clopper_pearson_ci(n_correct, n_eval)

    return {
        "n_eval": n_eval,
        "n_correct": n_correct,
        "accuracy": round(acc, 6),
        "accuracy_ci95": [round(float(acc_ci[0]), 6), round(float(acc_ci[1]), 6)],
        "top1_ece": round(float(candid_ece(eval_real_p, eval_gold)), 6),
        "debiased_ece": round(float(debiased_ece(eval_real_p, eval_gold)), 6),
        "brier": round(float(brier_score(eval_real_p, eval_gold)), 6),
        "murphy": murphy_decomposition(eval_real_p, eval_gold),
        "temperature": round(float(temp), 6),
        "per_item_correct": eval_correct.tolist(),
    }


def evaluate_open_set_suite(
    dev_os: Dict[str, np.ndarray],
    cal_os: Dict[str, np.ndarray],
    eval_os: Dict[str, np.ndarray],
    *,
    variant: str,
    seed: int,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
    delta: float = LTT_DELTA,
    miss_mode: str = "distractor_replace",
) -> Dict[str, Any]:
    """Run Pillar 3 controlled open-set calibration suite with zero cal/eval leakage."""
    K_dev = dev_os["logits"].shape[1] - 1
    K_cal = cal_os["logits"].shape[1] - 1
    K_eval = eval_os["logits"].shape[1] - 1
    dev_hits = dev_os["hits"].astype(bool)
    cal_hits = cal_os["hits"].astype(bool)
    eval_hits = eval_os["hits"].astype(bool)

    # Temperature calibration strictly on disjoint dev:
    # - Real-only temperature on dev hit rows (used by 1D MaxProb CRC & legacy Closed-CP,
    #   and also for k1_baseline which has no trained Null-Slot).
    dev_hit_real_z = dev_os["logits"][dev_hits, :K_dev]
    dev_hit_gold = dev_os["gold"][dev_hits]
    temp_real = fit_temperature_1d(dev_hit_real_z, dev_hit_gold)

    if variant == "k1_baseline":
        temp_open = temp_real
    else:
        temp_open = fit_temperature_1d(dev_os["logits"], dev_os["gold"])

    dev_p = _softmax_np(dev_os["logits"], temp=temp_open)
    cal_p = _softmax_np(cal_os["logits"], temp=temp_open)
    ev_p = _softmax_np(eval_os["logits"], temp=temp_open)

    # Real-option distributions (ignoring Null-Slot) for MaxProb & legacy Closed-CP
    cal_real_p = _softmax_np(cal_os["logits"][:, :K_cal], temp=temp_real)
    ev_real_p = _softmax_np(eval_os["logits"][:, :K_eval], temp=temp_real)
    cal_maxprob = cal_real_p.max(axis=1)
    ev_maxprob = ev_real_p.max(axis=1)

    # Top-1 correctness over real candidates (automatically False whenever hit is False)
    cal_pred = cal_p[:, :K_cal].argmax(axis=1)
    ev_pred = ev_p[:, :K_eval].argmax(axis=1)
    cal_corr = cal_hits & (cal_pred == cal_os["gold"])
    ev_corr = eval_hits & (ev_pred == eval_os["gold"])

    # 4-feature MatchabilityEstimator [p_null, U_epi, U_ale, r_geo] fitted strictly on dev
    dev_feats = _compute_matchability_features_masked(
        dev_p, dev_os["embs"], dev_os["ctx"], dev_os["valid_mask"]
    )
    cal_feats = _compute_matchability_features_masked(
        cal_p, cal_os["embs"], cal_os["ctx"], cal_os["valid_mask"]
    )
    ev_feats = _compute_matchability_features_masked(
        ev_p, eval_os["embs"], eval_os["ctx"], eval_os["valid_mask"]
    )

    m_full = MatchabilityEstimator(l2_reg=1.0, mode="logistic").fit(
        dev_feats, dev_hits.astype(int)
    )
    dev_m = m_full.predict_proba(dev_feats)
    cal_m = m_full.predict_proba(cal_feats)
    ev_m = m_full.predict_proba(ev_feats)

    m_null = MatchabilityEstimator(mode="standalone_null").fit(
        dev_feats, dev_hits.astype(int)
    )
    cal_m_null = m_null.predict_proba(cal_feats)
    ev_m_null = m_null.predict_proba(ev_feats)

    dev_pc = conditional_top1_prob(dev_p)
    cal_pc = conditional_top1_prob(cal_p)
    ev_pc = conditional_top1_prob(ev_p)

    # Binary top-1 open-set calibration metrics on fused s(x) = M_hat * p_cond
    ev_s = np.clip(ev_m * ev_pc, 1e-6, 1.0 - 1e-6)
    bin_probs = np.stack([1.0 - ev_s, ev_s], axis=1)
    bin_labels = ev_corr.astype(np.int64)
    os_cal_metrics = {
        "top1_ece": round(float(candid_ece(bin_probs, bin_labels)), 6),
        "debiased_ece": round(float(debiased_ece(bin_probs, bin_labels)), 6),
        "brier": round(float(brier_score(bin_probs, bin_labels)), 6),
        "murphy": murphy_decomposition(bin_probs, bin_labels),
    }

    by_alpha: Dict[str, Any] = {}
    ans_crc_010: Optional[List[int]] = None
    ans_mp_010: Optional[List[int]] = None

    for alpha in alphas:
        # 1. OS-CRC-1D (4-feature M_hat * p_cond)
        crc_full = OpenSetConformalRiskController(alpha=alpha)
        lam_f = crc_full.fit(cal_m * cal_pc, cal_corr)
        attr_f = crc_full.predict(ev_m, ev_pc)
        ev_full = evaluate_open_set_decisions(
            attr_f.answer_mask,
            ev_corr,
            eval_hits,
            attr_f.abstain_miss_mask,
            attr_f.abstain_ambig_mask,
            ev_m,
        )
        ev_full["lambda_hat"] = round(float(lam_f), 6)

        # 2. OS-CRC-1D (standalone 1 - p_null)
        crc_null = OpenSetConformalRiskController(alpha=alpha)
        lam_n = crc_null.fit(cal_m_null * cal_pc, cal_corr)
        attr_n = crc_null.predict(ev_m_null, ev_pc)
        ev_null = evaluate_open_set_decisions(
            attr_n.answer_mask,
            ev_corr,
            eval_hits,
            attr_n.abstain_miss_mask,
            attr_n.abstain_ambig_mask,
            ev_m_null,
        )
        ev_null["lambda_hat"] = round(float(lam_n), 6)

        # 3. 1D MaxProb CRC baseline (no Null-Slot / no Matchability)
        crc_mp = OpenSetConformalRiskController(alpha=alpha)
        lam_mp = crc_mp.fit(cal_maxprob, cal_corr)
        ans_mp = ev_maxprob > lam_mp
        ev_mp_res = evaluate_open_set_decisions(ans_mp, ev_corr, eval_hits)
        ev_mp_res["lambda_hat"] = round(float(lam_mp), 6)

        # Paired bootstrap answer-rate gain: OS-CRC-1D vs 1D MaxProb CRC
        boot_gain = paired_bootstrap_test(
            attr_f.answer_mask.astype(np.float64),
            ans_mp.astype(np.float64),
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED + seed,
            alternative="greater",
        )

        # 4. Legacy Closed-CP (SplitConformalAbstainer):
        #    Uses true gold index on hits and closed-set argmax proxy on misses
        #    (reproducing Phase 1 closed-set D8 over-answering under misses).
        cal_proxy_y = np.where(cal_hits, cal_os["gold"], np.argmax(cal_real_p, axis=1))
        scp = SplitConformalAbstainer(alpha=alpha)
        qhat_scp = scp.fit(cal_real_p, cal_proxy_y)
        ans_scp = ~scp.should_abstain(ev_real_p)
        ev_scp = evaluate_open_set_decisions(ans_scp, ev_corr, eval_hits)
        ev_scp["qhat"] = round(float(qhat_scp), 6)

        # 5. OS-LTT-1D (Bonf-5) at delta=0.10 (delta_eff = delta / 5 = 0.02)
        ltt1 = OpenSetLTTController(alpha=alpha, delta=delta, mode="1d")
        ltt1.fit(dev_m, dev_pc, cal_m, cal_pc, cal_corr)
        ev_ltt1 = evaluate_open_set_decisions(
            ltt1.should_answer(ev_m, ev_pc), ev_corr, eval_hits, m_hat=ev_m
        )
        ev_ltt1["vacuous"] = bool(ltt1.vacuous_)
        ev_ltt1["delta"] = float(delta)
        ev_ltt1["delta_eff"] = float(ltt1.delta_eff_)
        ev_ltt1["threshold"] = (
            [round(float(x), 6) for x in ltt1.threshold_]
            if ltt1.threshold_ is not None
            else None
        )

        # 6. OS-LTT-2D (Bonf-25) at delta=0.10 (delta_eff = delta / 25 = 0.004)
        ltt2 = OpenSetLTTController(alpha=alpha, delta=delta, mode="2d")
        ltt2.fit(dev_m, dev_pc, cal_m, cal_pc, cal_corr)
        ev_ltt2 = evaluate_open_set_decisions(
            ltt2.should_answer(ev_m, ev_pc), ev_corr, eval_hits, m_hat=ev_m
        )
        ev_ltt2["vacuous"] = bool(ltt2.vacuous_)
        ev_ltt2["delta"] = float(delta)
        ev_ltt2["delta_eff"] = float(ltt2.delta_eff_)
        ev_ltt2["threshold"] = (
            [round(float(x), 6) for x in ltt2.threshold_]
            if ltt2.threshold_ is not None
            else None
        )

        if abs(alpha - 0.10) < 1e-9:
            ans_crc_010 = attr_f.answer_mask.astype(int).tolist()
            ans_mp_010 = ans_mp.astype(int).tolist()

        by_alpha[f"alpha_{alpha:.2f}"] = {
            "os_crc_1d_full": ev_full,
            "os_crc_1d_null_only": ev_null,
            "baseline_1d_maxprob": ev_mp_res,
            "answer_rate_gain_vs_maxprob_bootstrap": boot_gain,
            "legacy_closed_split_cp": ev_scp,
            "os_ltt_1d_bonf5": ev_ltt1,
            "os_ltt_1d_fst5": ev_ltt1,
            "os_ltt_2d_bonf25": ev_ltt2,
        }

    # Headline miss-detection AUROCs (independent of alpha)
    alpha_ref = f"alpha_{alphas[0]:.2f}"
    auroc_full = by_alpha[alpha_ref]["os_crc_1d_full"]["miss_detection_auroc"]
    auroc_null = by_alpha[alpha_ref]["os_crc_1d_null_only"]["miss_detection_auroc"]

    return {
        "miss_injection_mode": miss_mode,
        "n_dev": int(len(dev_hits)),
        "n_cal": int(len(cal_hits)),
        "n_eval": int(len(eval_hits)),
        "dev_miss_rate": round(float((~dev_hits).mean()), 6),
        "cal_miss_rate": round(float((~cal_hits).mean()), 6),
        "eval_miss_rate": round(float((~eval_hits).mean()), 6),
        "temperature_open": round(float(temp_open), 6),
        "temperature_real": round(float(temp_real), 6),
        "miss_detection_auroc_full": round(float(auroc_full), 6),
        "miss_detection_auroc_null_only": round(float(auroc_null), 6),
        "matchability_model": {
            "intercept": round(float(m_full.intercept_), 6),
            "coef": (
                [round(float(x), 6) for x in m_full.coef_.tolist()]
                if m_full.coef_ is not None
                else None
            ),
            "feature_names": ["p_null", "U_epi", "U_ale", "r_geo"],
        },
        "calibration_metrics": os_cal_metrics,
        "by_alpha": by_alpha,
        "per_item_os_correct": ev_corr.astype(int).tolist(),
        "per_item_os_hit": eval_hits.astype(int).tolist(),
        "per_item_os_answer_crc_010": ans_crc_010 if ans_crc_010 is not None else [],
        "per_item_os_answer_maxprob_010": ans_mp_010 if ans_mp_010 is not None else [],
    }


# ------------------------------------------------------------------ Core Cell Runner
def run_firewall_cell(
    family: str,
    splits: Dict[str, Any],
    base_state: Dict[str, torch.Tensor],
    encoder_builder: Callable[[], nn.Module],
    tokenizer: Any,
    *,
    variant: str,
    seed: int,
    epochs: int = 3,
    batch_size: int = 32,
    lr_enc: float = 2e-5,
    lr_head: float = 3e-4,
    max_len: int = 256,
    train_cap: int = 0,
    miss_rate: float = 0.25,
    humaneval_mode: str = "transfer_cruxeval",
    transfer_train_rows: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Train & evaluate one strict T=1 (family, variant, seed) cell.

    Handles BOTH 16GB T4 (``fp16`` + ``GradScaler`` + gradient checkpointing + pair-budgeted
    micro-batching) and L4/A100/H100 (``bf16``), full 10,034-row HellaSwag inference,
    and 0-train_fit HumanEval (via ``transfer_cruxeval`` or ``zero_shot``).
    """
    if variant not in VALID_VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VALID_VARIANTS}")

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _select_device()
    amp_dt = _amp_dtype(device)
    use_scaler = device == "cuda" and amp_dt == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=True) if use_scaler else None
    vram_gb = _vram_gb(device)

    dev_rows = splits["dev"]
    cal_rows = splits["cal"]
    eval_rows = splits["eval"]
    native_train_rows = splits["train_fit"]

    # Resolve training regime for 0-train_fit families (HumanEval)
    zero_shot = False
    train_source_family = family
    if native_train_rows:
        train_rows = native_train_rows
        eval_mode = "fine_tuned_in_family"
    elif humaneval_mode == "transfer_cruxeval" and transfer_train_rows:
        train_rows = transfer_train_rows
        train_source_family = "cruxeval"
        eval_mode = "transferred_from_cruxeval_train_fit"
    else:
        train_rows = []
        train_source_family = "none"
        eval_mode = "zero_shot_modernbert_large"
        zero_shot = True

    all_nonempty = train_rows + dev_rows + cal_rows + eval_rows
    max_k = max(len(r["options"]) for r in all_nonempty)

    # VRAM-safe pair-budgeted micro-batching (protects 16GB T4 on K=4/5 code & HellaSwag)
    if device == "cuda" and vram_gb < 20.0:
        max_train_pairs = 16
        max_eval_pairs = 64
        auto_train_cap = 1200
    else:
        max_train_pairs = 64
        max_eval_pairs = 256
        auto_train_cap = 2000

    micro_bs = min(batch_size, max(2, max_train_pairs // max(max_k, 1)))
    grad_accum = max(1, int(math.ceil(batch_size / float(micro_bs))))
    eval_bs = max(1, max_eval_pairs // max(max_k, 1))
    effective_train_cap = (
        min(len(train_rows), train_cap)
        if train_cap > 0
        else min(len(train_rows), auto_train_cap)
    )

    encoder = encoder_builder().to(device)
    encoder.load_state_dict(base_state)
    if not zero_shot and hasattr(encoder, "gradient_checkpointing_enable"):
        try:
            encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        except TypeError:
            encoder.gradient_checkpointing_enable()
    dim = int(encoder.config.hidden_size)

    firewall_on = variant != "wo_stop_grad"
    fw = CandidFirewallModel(
        dim=dim,
        n_options=max(max_k, 2),
        n_heads=8,
        n_self_attn_layers=2,
        n_verifier_layers=2,
        firewall=firewall_on,
        seed=seed,
    ).to(device)
    k1_head = nn.Linear(dim, 1).to(device)

    def _autocast_ctx():
        if device == "cuda":
            return torch.amp.autocast("cuda", dtype=amp_dt)
        return torch.amp.autocast("cpu", enabled=False)

    def _encode_batch_pairs(
        rows_batch: List[Dict[str, Any]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode contexts and (input, option_j) pairs in batched ModernBERT forwards."""
        B = len(rows_batch)
        K_b = max(len(r["options"]) for r in rows_batch)
        ctx_texts = [r["input"] for r in rows_batch]
        pair_a: List[str] = []
        pair_b: List[str] = []
        mask = torch.zeros((B, K_b), dtype=torch.bool, device=device)
        gold_idx = torch.zeros(B, dtype=torch.long, device=device)

        for i, r in enumerate(rows_batch):
            gold_idx[i] = _row_gold_idx(r)
            opts = r["options"]
            for j in range(K_b):
                pair_a.append(r["input"])
                if j < len(opts):
                    pair_b.append(opts[j])
                    mask[i, j] = True
                else:
                    pair_b.append("")

        enc_ctx = tokenizer(
            ctx_texts,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(device)
        enc_ctx.pop("token_type_ids", None)

        enc_pairs = tokenizer(
            pair_a,
            pair_b,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(device)
        enc_pairs.pop("token_type_ids", None)

        with _autocast_ctx():
            ctx_hs = encoder(**enc_ctx).last_hidden_state
            ctx_p = _mean_pool(ctx_hs, enc_ctx["attention_mask"])  # (B, D) fp32
            pair_hs = encoder(**enc_pairs).last_hidden_state
            pair_p = _mean_pool(pair_hs, enc_pairs["attention_mask"]).view(B, K_b, -1)
        return ctx_p, pair_p, mask, gold_idx

    def _encode_single_pairs(
        inputs_a: List[str],
        inputs_b: List[str],
    ) -> torch.Tensor:
        """Encode a list of single (input, distractor) pairs into fp32 embeddings."""
        enc = tokenizer(
            inputs_a,
            inputs_b,
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        ).to(device)
        enc.pop("token_type_ids", None)
        with _autocast_ctx():
            hs = encoder(**enc).last_hidden_state
            return _mean_pool(hs, enc["attention_mask"])  # (M, D) fp32

    # ------------------------------------------------------------------ Training Loop
    train_wall_sec = 0.0
    if not zero_shot and effective_train_cap > 0:
        t_train0 = time.perf_counter()
        opt_params = [
            {"params": encoder.parameters(), "lr": lr_enc, "weight_decay": 0.01},
            {"params": fw.parameters(), "lr": lr_head, "weight_decay": 0.01},
            {"params": k1_head.parameters(), "lr": lr_head, "weight_decay": 0.01},
        ]
        all_params = (
            list(encoder.parameters())
            + list(fw.parameters())
            + list(k1_head.parameters())
        )
        optimizer = torch.optim.AdamW(opt_params)

        rng = np.random.default_rng(seed)
        train_pool = _build_distractor_pool(train_rows)
        use_distractor_drop = len(train_pool) >= 3

        steps_per_ep = math.ceil(effective_train_cap / float(micro_bs * grad_accum))
        total_steps = max(epochs * steps_per_ep, 1)
        step_num = 0

        for _ep in range(epochs):
            encoder.train()
            fw.train()
            k1_head.train()
            order = rng.permutation(len(train_rows))[:effective_train_cap]
            optimizer.zero_grad(set_to_none=True)

            # Group micro-batches into exact accumulation windows for exact gradient scaling
            micro_batches = [
                [int(i) for i in order[st : st + micro_bs]]
                for st in range(0, len(order), micro_bs)
            ]
            for win_start in range(0, len(micro_batches), grad_accum):
                window = micro_batches[win_start : win_start + grad_accum]
                win_len = float(len(window))

                for batch_global_indices in window:
                    batch_rows = [train_rows[g_i] for g_i in batch_global_indices]
                    ctx_p, pair_p, mask, gold_idx = _encode_batch_pairs(batch_rows)
                    B_b, K_b, _ = pair_p.shape

                    if variant == "k1_baseline":
                        scores = k1_head(pair_p).squeeze(-1).masked_fill(~mask, -1e9)
                        loss = F.cross_entropy(scores, gold_idx)
                    else:
                        gold_embs = pair_p[torch.arange(B_b, device=device), gold_idx]
                        opt_reprs = fw.propose(
                            ctx_p, pair_p, memory_key_padding_mask=~mask
                        )
                        tau = annealed_tau(
                            step_num, total_steps, tau_start=2.0, tau_end=0.05
                        )
                        if variant == "wo_amcl":
                            qn = F.normalize(opt_reprs.float(), dim=-1)
                            gn = F.normalize(gold_embs.float(), dim=-1)
                            prop_loss = (
                                (1.0 - (qn * gn.unsqueeze(1)).sum(-1)).mean()
                                + 1.0 * _diversity_penalty(opt_reprs)
                            )
                        else:
                            prop_loss = annealed_mcl_loss(
                                opt_reprs, gold_embs, tau=tau, beta_bal=0.15
                            )["loss"]

                        # Realistic 25% synthetic gold-drop for Null-Slot training (constant-K, zero cardinality leak)
                        drop_flags = rng.random(B_b) < 0.25
                        drop_rows: List[int] = []
                        dist_a: List[str] = []
                        dist_b: List[str] = []
                        for ii in range(B_b):
                            if drop_flags[ii] and int(mask[ii].sum()) >= 2:
                                if use_distractor_drop:
                                    d_txt = _pick_distractor(batch_rows[ii], train_pool, rng)
                                    if d_txt is None:
                                        d_txt = _pick_binary_donor_distractor(
                                            batch_global_indices[ii], train_rows, rng
                                        )
                                else:
                                    d_txt = _pick_binary_donor_distractor(
                                        batch_global_indices[ii], train_rows, rng
                                    )
                                drop_rows.append(ii)
                                dist_a.append(batch_rows[ii]["input"])
                                dist_b.append(d_txt)
                        pair_p_ver = pair_p.clone()
                        drop_gold = gold_idx.clone()
                        drop_mask = mask.clone()
                        if drop_rows:
                            dist_embs = _encode_single_pairs(dist_a, dist_b)
                            for pos, ii in enumerate(drop_rows):
                                pair_p_ver[ii, gold_idx[ii]] = dist_embs[pos]
                                drop_gold[ii] = K_b

                        ver_logits = fw.verify(pair_p_ver, ctx_p, candidate_mask=drop_mask)
                        v_loss = verifier_loss(ver_logits, drop_gold, brier_weight=0.5)["loss"]
                        aux_scores = k1_head(pair_p).squeeze(-1).masked_fill(~mask, -1e9)
                        aux_loss = F.cross_entropy(aux_scores, gold_idx)
                        loss = prop_loss + v_loss + aux_loss

                    scaled_loss = loss / win_len
                    if scaler is not None:
                        scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()

                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step_num += 1

        train_wall_sec = round(time.perf_counter() - t_train0, 2)
        del optimizer

    # ------------------------------------------------------------------ Scoring Helper
    @torch.no_grad()
    def _score_embeddings(
        pair_p: torch.Tensor,
        ctx_p: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute (B, K+1) logits from (pair_p, ctx_p, mask)."""
        B_b, K_b, _ = pair_p.shape
        if zero_shot:
            pn = F.normalize(pair_p.float(), dim=-1)
            cn = F.normalize(ctx_p.float(), dim=-1).unsqueeze(1)
            cos = (pn * cn).sum(dim=-1)  # (B, K) in [-1, 1]
            real_logits = (10.0 * cos).masked_fill(~mask, -1e9)
            if variant == "k1_baseline":
                null_col = torch.full((B_b, 1), -10.0, device=device, dtype=torch.float32)
            else:
                max_cos = cos.masked_fill(~mask, -1.0).max(dim=1, keepdim=True).values
                null_col = 10.0 * (1.0 - max_cos)
            return torch.cat([real_logits, null_col], dim=1)

        if variant == "k1_baseline":
            sc = k1_head(pair_p).squeeze(-1).masked_fill(~mask, -1e9)
            null_col = torch.full((B_b, 1), -10.0, device=device, dtype=torch.float32)
            return torch.cat([sc, null_col], dim=1)

        return fw.verify(pair_p, ctx_p, candidate_mask=mask)

    @torch.no_grad()
    def _predict_closed_and_open(
        rows_list: List[Dict[str, Any]],
        os_plan: Dict[str, Any],
        split_label: str,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
        """Run batched closed-set AND controlled open-set inference without double-encoding."""
        encoder.eval()
        fw.eval()
        k1_head.eval()

        N = len(rows_list)
        max_k_split = max(max_k, max(len(r["options"]) for r in rows_list))
        cl_logits_list: List[np.ndarray] = []
        cl_gold_list: List[np.ndarray] = []

        os_logits_list: List[np.ndarray] = []
        os_gold_list: List[np.ndarray] = []
        os_embs_list: List[np.ndarray] = []
        os_ctx_list: List[np.ndarray] = []
        os_mask_list: List[np.ndarray] = []

        replace_texts: Dict[int, str] = os_plan["replace_texts"]
        drop_cols: Dict[int, int] = os_plan["drop_cols"]
        hits_all: np.ndarray = os_plan["hits"]

        t_inf0 = time.perf_counter()
        log_every = 2000 if N >= 4000 else 0

        for start in range(0, N, eval_bs):
            end = min(start + eval_bs, N)
            b_rows = rows_list[start:end]
            ctx_p, pair_p, mask, g_idx = _encode_batch_pairs(b_rows)
            B_b, K_b, D_b = pair_p.shape

            # (a) Closed-set logits
            cl_logits = _score_embeddings(pair_p, ctx_p, mask)
            if K_b < max_k_split:
                pad_k = max_k_split - K_b
                pad_l = torch.full((B_b, pad_k), -1e9, device=device, dtype=cl_logits.dtype)
                cl_logits = torch.cat([cl_logits[:, :K_b], pad_l, cl_logits[:, K_b:]], dim=1)
            cl_logits_list.append(cl_logits.float().cpu().numpy())
            cl_gold_list.append(g_idx.cpu().numpy())

            # (b) Controlled open-set pass (only re-encodes the ~25% single distractor pairs!)
            os_pair_p = pair_p.clone()
            os_mask = mask.clone()
            os_g = g_idx.clone()

            rep_local_rows: List[int] = []
            rep_a: List[str] = []
            rep_b: List[str] = []
            for ii in range(B_b):
                global_i = start + ii
                if global_i in replace_texts:
                    rep_local_rows.append(ii)
                    rep_a.append(b_rows[ii]["input"])
                    rep_b.append(replace_texts[global_i])
                if global_i in drop_cols:
                    col = drop_cols[global_i]
                    if col < K_b:
                        os_mask[ii, col] = False
                if not bool(hits_all[global_i]):
                    os_g[ii] = K_b

            if rep_local_rows:
                rep_embs = _encode_single_pairs(rep_a, rep_b)
                for pos, ii in enumerate(rep_local_rows):
                    os_pair_p[ii, g_idx[ii]] = rep_embs[pos]

            os_logits = _score_embeddings(os_pair_p, ctx_p, os_mask)
            if K_b < max_k_split:
                pad_k = max_k_split - K_b
                pad_l = torch.full((B_b, pad_k), -1e9, device=device, dtype=os_logits.dtype)
                os_logits = torch.cat([os_logits[:, :K_b], pad_l, os_logits[:, K_b:]], dim=1)
                pad_e = torch.zeros((B_b, pad_k, D_b), device=device, dtype=os_pair_p.dtype)
                os_pair_p = torch.cat([os_pair_p, pad_e], dim=1)
                pad_m = torch.zeros((B_b, pad_k), dtype=torch.bool, device=device)
                os_mask = torch.cat([os_mask, pad_m], dim=1)
                os_g = torch.where(os_g == K_b, torch.full_like(os_g, max_k_split), os_g)

            os_logits_list.append(os_logits.float().cpu().numpy())
            os_gold_list.append(os_g.cpu().numpy())
            os_embs_list.append(os_pair_p.float().cpu().numpy())
            os_ctx_list.append(ctx_p.float().cpu().numpy())
            os_mask_list.append(os_mask.cpu().numpy())

            if log_every and (end % log_every < eval_bs or end == N):
                print(
                    f"  [stage3a:{family}:{variant}:s{seed}] {split_label} "
                    f"{end}/{N} ({time.perf_counter() - t_inf0:.1f}s)",
                    flush=True,
                )

        closed_out = {
            "logits": np.concatenate(cl_logits_list, axis=0),
            "gold": np.concatenate(cl_gold_list, axis=0),
        }
        open_out = {
            "logits": np.concatenate(os_logits_list, axis=0),
            "gold": np.concatenate(os_gold_list, axis=0),
            "hits": hits_all.astype(bool),
            "embs": np.concatenate(os_embs_list, axis=0),
            "ctx": np.concatenate(os_ctx_list, axis=0),
            "valid_mask": np.concatenate(os_mask_list, axis=0),
        }
        return closed_out, open_out

    # Deterministic per-split open-set plans (independent of batch size & GPU type)
    dev_plan = build_open_set_plan(dev_rows, miss_rate=miss_rate, seed=seed * 1000 + 11)
    cal_plan = build_open_set_plan(cal_rows, miss_rate=miss_rate, seed=seed * 1000 + 22)
    eval_plan = build_open_set_plan(eval_rows, miss_rate=miss_rate, seed=seed * 1000 + 33)

    t_eval0 = time.perf_counter()
    dev_cl, dev_os = _predict_closed_and_open(dev_rows, dev_plan, "dev")
    _, cal_os = _predict_closed_and_open(cal_rows, cal_plan, "cal")
    eval_cl, eval_os = _predict_closed_and_open(eval_rows, eval_plan, "eval")
    eval_wall_sec = round(time.perf_counter() - t_eval0, 2)

    # Free GPU memory before NumPy bootstrap/conformal calibration
    del encoder, fw, k1_head
    if device == "cuda":
        torch.cuda.empty_cache()

    closed_report = evaluate_closed_set_calibration(
        dev_cl["logits"], dev_cl["gold"], eval_cl["logits"], eval_cl["gold"]
    )
    open_report = evaluate_open_set_suite(
        dev_os,
        cal_os,
        eval_os,
        variant=variant,
        seed=seed,
        alphas=DEFAULT_ALPHAS,
        delta=LTT_DELTA,
        miss_mode=eval_plan["mode"],
    )

    return {
        "schema_version": CELL_SCHEMA_VERSION,
        "status": "ok",
        "stage": "stage3a_firewall_matrix",
        "family": family,
        "variant": variant,
        "seed": int(seed),
        "evaluation_mode": eval_mode,
        "train_source_family": train_source_family,
        "native_train_fit_n": int(len(native_train_rows)),
        "effective_train_cap": int(effective_train_cap),
        "n_dev": int(len(dev_rows)),
        "n_cal": int(len(cal_rows)),
        "n_eval": int(len(eval_rows)),
        "eval_sha256": splits.get("eval_sha256", ""),
        "hyperparams": {
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "micro_bs": int(micro_bs),
            "grad_accum": int(grad_accum),
            "eval_bs": int(eval_bs),
            "lr_enc": float(lr_enc),
            "lr_head": float(lr_head),
            "max_len": int(max_len),
            "miss_rate_target": float(miss_rate),
            "amp_dtype": str(amp_dt).replace("torch.", ""),
            "use_grad_scaler": bool(use_scaler),
            "gradient_checkpointing": bool(not zero_shot),
        },
        "train_wall_seconds": train_wall_sec,
        "eval_wall_seconds": eval_wall_sec,
        "closed_set": closed_report,
        "open_set": open_report,
    }


# ------------------------------------------------------------------ Summary & Aggregation
def _strip_per_item(cell: Dict[str, Any]) -> Dict[str, Any]:
    """Return a compact copy of a cell report without large ``per_item_*`` arrays."""
    out = copy.deepcopy(cell)
    if "closed_set" in out and isinstance(out["closed_set"], dict):
        out["closed_set"] = {
            k: v for k, v in out["closed_set"].items() if not k.startswith("per_item_")
        }
    if "open_set" in out and isinstance(out["open_set"], dict):
        out["open_set"] = {
            k: v for k, v in out["open_set"].items() if not k.startswith("per_item_")
        }
    return out


def _mean_std(vals: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n_seeds": int(len(arr)),
        "mean": round(float(arr.mean()), 6) if len(arr) else 0.0,
        "std": round(float(arr.std(ddof=1)), 6) if len(arr) > 1 else 0.0,
    }


def build_stage3a_summary(
    outdir: Path,
    families: Sequence[str],
    variants: Sequence[str],
    seeds: Sequence[int],
    *,
    stopped_by_wall_guard: bool,
    wall_seconds: float,
) -> Dict[str, Any]:
    """Assemble ``stage3a_summary.json`` from all completed cell checkpoints in ``outdir``."""
    full_cells: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    compact_cells: List[Dict[str, Any]] = []

    for fam in families:
        for var in variants:
            for seed in seeds:
                p = outdir / f"stage3a_{fam}_{var}_s{seed}.json"
                if not p.is_file():
                    continue
                try:
                    data = json.loads(p.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if data.get("status") == "ok":
                    full_cells[(fam, var, seed)] = data
                    compact_cells.append(_strip_per_item(data))

    # Aggregate across seeds per (family, variant)
    aggregated: Dict[str, Dict[str, Any]] = {}
    for fam in families:
        fam_agg: Dict[str, Any] = {}
        for var in variants:
            group = [
                full_cells[(fam, var, s)]
                for s in seeds
                if (fam, var, s) in full_cells
            ]
            if not group:
                continue
            def _ctrl_entry(cell: Dict[str, Any], ctrl: str) -> Dict[str, Any]:
                a10 = cell["open_set"]["by_alpha"]["alpha_0.10"]
                if ctrl in a10:
                    return a10[ctrl]
                if ctrl == "os_ltt_1d_bonf5":
                    return a10["os_ltt_1d_fst5"]
                if ctrl == "os_ltt_1d_fst5":
                    return a10["os_ltt_1d_bonf5"]
                raise KeyError(ctrl)

            fam_agg[var] = {
                "seeds_completed": [int(c["seed"]) for c in group],
                "evaluation_mode": group[0].get("evaluation_mode"),
                "n_eval": int(group[0]["n_eval"]),
                "closed_accuracy": _mean_std([c["closed_set"]["accuracy"] for c in group]),
                "closed_top1_ece": _mean_std([c["closed_set"]["top1_ece"] for c in group]),
                "closed_debiased_ece": _mean_std([c["closed_set"]["debiased_ece"] for c in group]),
                "closed_brier": _mean_std([c["closed_set"]["brier"] for c in group]),
                "open_miss_auroc_full": _mean_std(
                    [c["open_set"]["miss_detection_auroc_full"] for c in group]
                ),
                "open_miss_auroc_null_only": _mean_std(
                    [c["open_set"]["miss_detection_auroc_null_only"] for c in group]
                ),
                "open_alpha_0.10": {
                    ctrl: {
                        "marginal_selective_risk": _mean_std(
                            [_ctrl_entry(c, ctrl)["marginal_selective_risk"] for c in group]
                        ),
                        "conditional_selective_risk": _mean_std(
                            [_ctrl_entry(c, ctrl)["conditional_selective_risk"] for c in group]
                        ),
                        "answer_rate": _mean_std(
                            [_ctrl_entry(c, ctrl)["answer_rate"] for c in group]
                        ),
                    }
                    for ctrl in (
                        "os_crc_1d_full",
                        "os_crc_1d_null_only",
                        "baseline_1d_maxprob",
                        "legacy_closed_split_cp",
                        "os_ltt_1d_bonf5",
                        "os_ltt_1d_fst5",
                        "os_ltt_2d_bonf25",
                    )
                },
            }
        if fam_agg:
            aggregated[fam] = fam_agg

    # Paired bootstrap comparisons of candid_firewall vs other variants on closed-set accuracy
    paired_comparisons: Dict[str, Any] = {}
    pvals_for_holm: Dict[str, float] = {}
    for fam in families:
        for other in variants:
            if other == "candid_firewall":
                continue
            shared_seeds = [
                s
                for s in seeds
                if (fam, "candid_firewall", s) in full_cells and (fam, other, s) in full_cells
            ]
            if not shared_seeds:
                continue
            # Average item-level correctness across shared seeds (same eval ordering)
            a_mat = np.mean(
                [
                    np.asarray(
                        full_cells[(fam, "candid_firewall", s)]["closed_set"]["per_item_correct"],
                        dtype=np.float64,
                    )
                    for s in shared_seeds
                ],
                axis=0,
            )
            b_mat = np.mean(
                [
                    np.asarray(
                        full_cells[(fam, other, s)]["closed_set"]["per_item_correct"],
                        dtype=np.float64,
                    )
                    for s in shared_seeds
                ],
                axis=0,
            )
            key = f"{fam}__candid_firewall_vs_{other}"
            test = paired_bootstrap_test(
                a_mat,
                b_mat,
                n_resamples=BOOTSTRAP_RESAMPLES,
                seed=BOOTSTRAP_SEED,
                alternative="two-sided",
            )
            test["shared_seeds"] = shared_seeds
            paired_comparisons[key] = test
            pvals_for_holm[key] = float(test["p_value"])

    holm_adj = (
        holm_bonferroni(pvals_for_holm, alpha_fwer=HOLM_ALPHA_FWER)
        if pvals_for_holm
        else {}
    )

    requested_cells = len(families) * len(variants) * len(seeds)
    completed_cells = len(full_cells)

    return {
        "schema_version": "candid_phase2_stage3a_summary_v1",
        "stage": "stage3a_firewall_matrix",
        "families": list(families),
        "variants": list(variants),
        "seeds": [int(s) for s in seeds],
        "requested_cells": requested_cells,
        "completed_cells": completed_cells,
        "complete": bool(completed_cells == requested_cells),
        "stopped_by_wall_guard": bool(stopped_by_wall_guard),
        "wall_seconds": round(float(wall_seconds), 2),
        "aggregated_by_family_variant": aggregated,
        "paired_closed_accuracy_bootstrap": paired_comparisons,
        "paired_holm_bonferroni": holm_adj,
        "cells": compact_cells,
    }


# ------------------------------------------------------------------ CLI Entrypoint
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 3a: Resumable Strict T=1 CANDID-Firewall 6-Family x 3-Seed Matrix."
    )
    ap.add_argument("--outdir", required=True, help="Output directory for checkpoints & manifest.")
    ap.add_argument(
        "--families",
        default=",".join(ALL_FAMILIES),
        help="Comma-separated families (default: all 6 Phase 2 families).",
    )
    ap.add_argument(
        "--seeds",
        default=",".join(str(s) for s in PHASE2_SEEDS),
        help="Comma-separated integer seeds (default: 0,1,2).",
    )
    ap.add_argument(
        "--variants",
        default=",".join(VALID_VARIANTS),
        help="Comma-separated variants (default: candid_firewall,wo_stop_grad,wo_amcl,k1_baseline).",
    )
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr-enc", type=float, default=2e-5)
    ap.add_argument("--lr-head", type=float, default=3e-4)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument(
        "--train-cap",
        type=int,
        default=0,
        help="Max training rows per epoch (0 = auto: 1200 on <20GB VRAM, 2000 on >=20GB).",
    )
    ap.add_argument("--miss-rate", type=float, default=0.25)
    ap.add_argument(
        "--humaneval-mode",
        choices=["transfer_cruxeval", "zero_shot"],
        default="transfer_cruxeval",
        help="Handling for 0-train_fit HumanEval: train on disjoint CRUXEval train_fit or zero-shot.",
    )
    ap.add_argument(
        "--wall-guard-sec",
        type=float,
        default=float(COLAB_BURST_WALL_GUARD_SEC),
        help="Hard internal wall-clock ceiling in seconds (default: 2400.0).",
    )
    ap.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run cells even if valid atomic checkpoints already exist.",
    )
    ap.add_argument(
        "--force-cells",
        default="",
        help="Comma-separated family:variant:seed triples to overwrite even if cached (e.g. gsm8k:candid_firewall:0).",
    )
    ap.add_argument(
        "--force-families",
        default="",
        help="Comma-separated family names to overwrite even if cached (e.g. sst2).",
    )
    return ap.parse_args(argv)


def _parse_force_specs(
    force_cells_arg: str,
    force_families_arg: str,
) -> Tuple[set[Tuple[str, str, int]], set[str]]:
    """Parse and validate ``--force-cells`` and ``--force-families`` CLI specs."""
    force_cells: set[Tuple[str, str, int]] = set()
    for raw in force_cells_arg.split(","):
        tok = raw.strip()
        if not tok:
            continue
        parts = [p.strip() for p in tok.split(":")]
        if len(parts) != 3:
            raise ValueError(
                f"Invalid --force-cells entry {tok!r}; expected family:variant:seed"
            )
        fam, var, seed_s = parts
        if fam not in ALL_FAMILIES:
            raise ValueError(f"Unknown family in --force-cells: {fam!r}")
        if var not in VALID_VARIANTS:
            raise ValueError(f"Unknown variant in --force-cells: {var!r}")
        try:
            seed_i = int(seed_s)
        except ValueError as exc:
            raise ValueError(f"Invalid integer seed in --force-cells: {tok!r}") from exc
        force_cells.add((fam, var, seed_i))

    force_families: set[str] = set()
    for raw in force_families_arg.split(","):
        fam = raw.strip()
        if not fam:
            continue
        if fam not in ALL_FAMILIES:
            raise ValueError(f"Unknown family in --force-families: {fam!r}")
        force_families.add(fam)

    return force_cells, force_families


def _should_force_cell(
    family: str,
    variant: str,
    seed: int,
    *,
    overwrite: bool,
    force_cells: set[Tuple[str, str, int]],
    force_families: set[str],
) -> bool:
    return bool(
        overwrite
        or family in force_families
        or (family, variant, int(seed)) in force_cells
    )


def _cell_checkpoint_valid(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("status") == "ok" and "closed_set" in data and "open_set" in data:
            return data
    except (OSError, json.JSONDecodeError):
        return None
    return None


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    guard = WallClockGuard(args.wall_guard_sec)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    families = [f.strip() for f in args.families.split(",") if f.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]

    for fam in families:
        if fam not in ALL_FAMILIES:
            raise ValueError(f"Unknown family {fam!r}; valid families: {ALL_FAMILIES}")
    for var in variants:
        if var not in VALID_VARIANTS:
            raise ValueError(f"Unknown variant {var!r}; valid variants: {VALID_VARIANTS}")

    force_cells, force_families = _parse_force_specs(args.force_cells, args.force_families)

    # Check if every requested cell is already completed before loading ModernBERT-large
    pending_cells: List[Tuple[str, str, int]] = []
    for fam in families:
        for seed in seeds:
            for var in variants:
                ckpt = outdir / f"stage3a_{fam}_{var}_s{seed}.json"
                if (
                    _should_force_cell(
                        fam,
                        var,
                        seed,
                        overwrite=args.overwrite,
                        force_cells=force_cells,
                        force_families=force_families,
                    )
                    or _cell_checkpoint_valid(ckpt) is None
                ):
                    pending_cells.append((fam, var, seed))

    stopped_by_guard = False
    if pending_cells:
        # Lazy HuggingFace import strictly inside execution path (zero top-level heavy deps)
        from transformers import AutoModel, AutoTokenizer

        mb_spec = MODELS["modernbert_large"]
        print(
            f"[stage3a] Loading {mb_spec.repo_id}@{mb_spec.revision[:10]} "
            f"(pending={len(pending_cells)} cells, guard={args.wall_guard_sec:.0f}s)...",
            flush=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(mb_spec.repo_id, revision=mb_spec.revision)
        # Keep fp32 master weights so fp16+GradScaler on T4 (sm_75) & bf16 on L4/A100 both work cleanly
        base_model = AutoModel.from_pretrained(
            mb_spec.repo_id,
            revision=mb_spec.revision,
            torch_dtype=torch.float32,
            reference_compile=False,
        )
        base_state = {k: v.cpu().clone() for k, v in base_model.state_dict().items()}
        base_cfg = copy.deepcopy(base_model.config)
        base_cfg.reference_compile = False
        del base_model

        def encoder_builder() -> nn.Module:
            return AutoModel.from_config(base_cfg).to(dtype=torch.float32)

        cruxeval_train_cache: Optional[List[Dict[str, Any]]] = None

        for fam in families:
            fam_pending = [
                (var, seed)
                for (f_p, var, seed) in pending_cells
                if f_p == fam
            ]
            if not fam_pending:
                print(f"[stage3a] {fam}: all requested cells already cached; skipping.", flush=True)
                continue
            if guard.should_stop(150.0):
                print(
                    f"[stage3a] Wall-clock guard reached before {fam} "
                    f"({guard.remaining():.1f}s remaining); saving partial summary.",
                    flush=True,
                )
                stopped_by_guard = True
                break

            splits = load_family_splits(fam)
            if fam == "cruxeval" and splits["train_fit"]:
                cruxeval_train_cache = splits["train_fit"]

            transfer_rows: Optional[List[Dict[str, Any]]] = None
            if fam == "humaneval" and args.humaneval_mode == "transfer_cruxeval":
                if cruxeval_train_cache is None:
                    cruxeval_train_cache = load_family_splits("cruxeval")["train_fit"]
                transfer_rows = cruxeval_train_cache

            for seed in seeds:
                if stopped_by_guard:
                    break
                for var in variants:
                    ckpt_path = outdir / f"stage3a_{fam}_{var}_s{seed}.json"
                    if (
                        not _should_force_cell(
                            fam,
                            var,
                            seed,
                            overwrite=args.overwrite,
                            force_cells=force_cells,
                            force_families=force_families,
                        )
                        and _cell_checkpoint_valid(ckpt_path) is not None
                    ):
                        continue
                    # Give HellaSwag extra margin so we never abort mid-10,034-eval
                    margin = 240.0 if fam == "hellaswag" else 120.0
                    if guard.should_stop(margin):
                        print(
                            f"[stage3a] Wall-clock guard reached before {fam}/{var}/s{seed} "
                            f"({guard.remaining():.1f}s remaining); checkpointing & exiting.",
                            flush=True,
                        )
                        stopped_by_guard = True
                        break

                    t0 = time.perf_counter()
                    res = run_firewall_cell(
                        fam,
                        splits,
                        base_state,
                        encoder_builder,
                        tokenizer,
                        variant=var,
                        seed=seed,
                        epochs=args.epochs,
                        batch_size=args.batch_size,
                        lr_enc=args.lr_enc,
                        lr_head=args.lr_head,
                        max_len=args.max_len,
                        train_cap=args.train_cap,
                        miss_rate=args.miss_rate,
                        humaneval_mode=args.humaneval_mode,
                        transfer_train_rows=transfer_rows,
                    )
                    res["wall_seconds"] = round(time.perf_counter() - t0, 2)
                    atomic_write_json(ckpt_path, res)

                    cl = res["closed_set"]
                    os10 = res["open_set"]["by_alpha"]["alpha_0.10"]["os_crc_1d_full"]
                    print(
                        f"[stage3a] {fam} | {var} | s{seed} ({res['evaluation_mode']}): "
                        f"acc={cl['accuracy']:.4f} ece={cl['top1_ece']:.4f} "
                        f"dece={cl['debiased_ece']:.4f} brier={cl['brier']:.4f} | "
                        f"os_auroc={res['open_set']['miss_detection_auroc_full']:.4f} "
                        f"crc10_risk={os10['marginal_selective_risk']:.4f} "
                        f"crc10_ans={os10['answer_rate']:.4f} ({res['wall_seconds']}s)",
                        flush=True,
                    )
    else:
        print("[stage3a] All requested cells already exist; rebuilding summary & manifest.", flush=True)

    summary = build_stage3a_summary(
        outdir,
        families,
        variants,
        seeds,
        stopped_by_wall_guard=stopped_by_guard,
        wall_seconds=guard.elapsed(),
    )
    atomic_write_json(outdir / "stage3a_summary.json", summary)
    write_stage_manifest(
        outdir,
        stage="stage3a_firewall_matrix",
        extra={
            "families": families,
            "variants": variants,
            "seeds": seeds,
            "completed_cells": summary["completed_cells"],
            "requested_cells": summary["requested_cells"],
            "complete": summary["complete"],
            "stopped_by_wall_guard": stopped_by_guard,
            "humaneval_mode": args.humaneval_mode,
            "miss_rate": args.miss_rate,
        },
        wall_seconds=guard.elapsed(),
    )
    print(
        f"[stage3a] DONE: {summary['completed_cells']}/{summary['requested_cells']} cells "
        f"(complete={summary['complete']}, wall={guard.elapsed():.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
