"""Stage 3c (venv_dream): DeBERTa-v3-large NLI R@K_sem Scoring + Cached-Candidate Verifier & OS-CRC/LTT Suite.

Runs inside ``venv_dream`` on Colab A100 (or CPU for pure calibration replay):
  1. Scores open-generated candidates on ``arc_challenge`` and ``hellaswag`` using pinned
     frozen NLI judge ``MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli``
     (SHA ``b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7``, reading ``label2id['entailment']==0``):
       E(c_k, o_j | x) = 0.5 * [P_ent(x+c_k => x+o_j) + P_ent(x+o_j => x+c_k)]
       hit iff E(c_k, o* | x) >= 0.65 AND margin >= 0.15.
     Saves the pre-registered 200-item stratified audit log (100 arc_challenge + 100 hellaswag).
  2. Trains & evaluates cached-candidate firewalled CrossCandidateVerifier + Null-Slot (noul)
     and ablations (w/o Cross-Cand Attn, w/o Null-Slot, w/o GenRM) on disjoint dev/cal/eval.
  3. Evaluates dual-certified calibration across all 6 families x 3 seeds:
     Closed-CP vs 1D MaxProb CRC vs OS-CRC-1D (1-p_null) vs OS-CRC-1D (4-feat M_hat)
     vs OS-LTT-1D (Bonf-5, delta_eff=delta/5) vs OS-LTT-2D (Bonf-25) at alpha in
     {0.05, 0.10, 0.20}, plus deterministic paired bootstrap (10,000 resamples,
     seed=20261204) and Holm-Bonferroni FWER (alpha_FWER=0.05) across H1-H4!
  4. Pure-CPU Stage 3b calibration replay (``--run-stage3b-dir``): discovers and merges
     disjoint ``dev`` / ``cal`` / ``eval`` rollout JSONLs across provided directories
     (with optional NLI ``sem_correct_flags`` and GenRM ``genrm_logits`` overlays),
     writes ``stage3_calibration_summary.json`` + per-family ``calibration_{fam}.json``
     + SHA-256 ``manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from candid.conformal import SplitConformalAbstainer
from candid.dpp import cosine_psd_kernel, matchability_features
from candid.metrics import brier_score, debiased_ece, ece as candid_ece, murphy_decomposition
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
    HOLM_ALPHA_FWER,
    MODELS,
    NLI_AUDIT_SAMPLE_PER_FAMILY,
    NLI_ENTAILMENT_THRESHOLD,
    NLI_MARGIN_THRESHOLD,
)
from experiments.phase2.manifest_utils import (
    WallClockGuard,
    atomic_write_json,
    write_stage_manifest,
)
from experiments.phase2.splits import load_family_splits


@torch.no_grad()
def score_nli_semantic_recall(
    family: str,
    jsonl_path: Path,
    rows_by_sid: Dict[str, Dict[str, Any]],
    nli_model: Any,
    nli_tok: Any,
    ent_id: int,
    outdir: Path,
    batch_size: int = 64,
    guard: Optional[WallClockGuard] = None,
) -> Dict[str, Any]:
    """Compute bidirectional DeBERTa-v3-large NLI R@8_sem + 100-item stratified audit log (resumable)."""
    recs = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    scored_path = outdir / f"nli_scored_{jsonl_path.name}"

    scored_by_sid: Dict[str, Dict[str, Any]] = {}
    if scored_path.is_file():
        for ln in scored_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r_ex = json.loads(ln)
                scored_by_sid[str(r_ex["sid"])] = r_ex
        if scored_by_sid:
            print(
                f"  [nli:{family}] Resuming {scored_path.name}: {len(scored_by_sid)}/{len(recs)} already scored",
                flush=True,
            )

    r8_sem_flags = [int(bool(r["hit_at_8_sem"])) for r in scored_by_sid.values()]
    top1_sem_flags = [int(bool(r["hit_at_1_conf_sem"])) for r in scored_by_sid.values()]

    with open(scored_path, "a", encoding="utf-8") as fout:
        for rec_idx, rec in enumerate(recs):
            sid_str = str(rec["sid"])
            if sid_str in scored_by_sid:
                continue
            if guard is not None and guard.should_stop(120.0):
                print(
                    f"  [nli:{family}] Wall-clock guard at {len(scored_by_sid)}/{len(recs)}; "
                    "partial NLI outputs flushed cleanly!",
                    flush=True,
                )
                break
            row = rows_by_sid.get(sid_str)
            if row is None:
                continue
            ctx = row["input"]
            options = list(row["options"])
            gold_str = row["gold"]
            gold_opt_idx = next((i for i, o in enumerate(options) if o == gold_str), 0)
            cands = list(rec["extracted"])

            # Build all bidirectional pairs (ctx + cand => ctx + opt) and (ctx + opt => ctx + cand)
            prem, hypo = [], []
            for c in cands:
                c_txt = f"{ctx} {c}"
                for o in options:
                    o_txt = f"{ctx} {o}"
                    prem.append(c_txt)
                    hypo.append(o_txt)
                    prem.append(o_txt)
                    hypo.append(c_txt)

            ent_probs: List[float] = []
            for st in range(0, len(prem), batch_size):
                enc = nli_tok(
                    prem[st : st + batch_size],
                    hypo[st : st + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to("cuda")
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = nli_model(**enc).logits.float()
                probs = F.softmax(logits, dim=-1)[:, ent_id].cpu().tolist()
                ent_probs.extend(probs)

            n_c = len(cands)
            n_o = len(options)
            sem_hits = []
            gold_scores = []
            margins = []
            ptr = 0
            for ci in range(n_c):
                o_scores = []
                for oi in range(n_o):
                    p_fwd = ent_probs[ptr]
                    p_bwd = ent_probs[ptr + 1]
                    ptr += 2
                    o_scores.append(0.5 * (p_fwd + p_bwd))
                e_gold = o_scores[gold_opt_idx]
                e_other = max((o_scores[j] for j in range(n_o) if j != gold_opt_idx), default=0.0)
                margin = e_gold - e_other
                hit = (e_gold >= NLI_ENTAILMENT_THRESHOLD) and (margin >= NLI_MARGIN_THRESHOLD)
                sem_hits.append(bool(hit))
                gold_scores.append(round(float(e_gold), 4))
                margins.append(round(float(margin), 4))

            top_idx = int(np.argmax(rec["mean_log_conf"]))
            rec_out = dict(rec)
            rec_out["sem_correct_flags"] = sem_hits
            rec_out["sem_gold_entailment"] = gold_scores
            rec_out["sem_margin"] = margins
            rec_out["hit_at_8_sem"] = bool(any(sem_hits))
            rec_out["hit_at_1_conf_sem"] = bool(sem_hits[top_idx])
            fout.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
            fout.flush()
            scored_by_sid[sid_str] = rec_out
            r8_sem_flags.append(int(rec_out["hit_at_8_sem"]))
            top1_sem_flags.append(int(rec_out["hit_at_1_conf_sem"]))

            if len(scored_by_sid) % 100 == 0:
                print(
                    f"  [nli:{family}] {len(scored_by_sid)}/{len(recs)}: R@8_sem={np.mean(r8_sem_flags):.4f} "
                    f"top1_sem={np.mean(top1_sem_flags):.4f}",
                    flush=True,
                )

    scored_recs = [scored_by_sid[str(r["sid"])] for r in recs if str(r["sid"]) in scored_by_sid]
    r8_sem_flags = [int(bool(r["hit_at_8_sem"])) for r in scored_recs]
    top1_sem_flags = [int(bool(r["hit_at_1_conf_sem"])) for r in scored_recs]

    # Pre-registered 100-item stratified audit sample (50 hits / 50 misses where available).
    # Only overwrite the canonical eval audit file for eval splits (or if absent).
    rng = np.random.default_rng(20261204)
    hits_idx = [i for i, r in enumerate(scored_recs) if r["hit_at_8_sem"]]
    miss_idx = [i for i, r in enumerate(scored_recs) if not r["hit_at_8_sem"]]
    n_h = min(len(hits_idx), NLI_AUDIT_SAMPLE_PER_FAMILY // 2)
    n_m = min(len(miss_idx), NLI_AUDIT_SAMPLE_PER_FAMILY - n_h)
    audit_idx = list(rng.choice(hits_idx, size=n_h, replace=False)) + list(rng.choice(miss_idx, size=n_m, replace=False))
    audit_items = []
    for i in sorted(audit_idx):
        r = scored_recs[int(i)]
        row = rows_by_sid[str(r["sid"])]
        audit_items.append(
            {
                "family": family,
                "sid": r["sid"],
                "input": row["input"],
                "gold": row["gold"],
                "options": row["options"],
                "top_candidate": r["extracted"][int(np.argmax(r["mean_log_conf"]))],
                "best_sem_candidate": r["extracted"][int(np.argmax(r["sem_gold_entailment"]))],
                "max_gold_entailment": max(r["sem_gold_entailment"]),
                "max_margin": max(r["sem_margin"]),
                "nli_hit_at_8": r["hit_at_8_sem"],
            }
        )
    audit_path = outdir / f"nli_audit_{family}_100.json"
    is_non_eval = any(tok_role in jsonl_path.name for tok_role in ("_dev_", "_cal_", "_dev.", "_cal."))
    if (not is_non_eval) or (not audit_path.is_file()):
        atomic_write_json(audit_path, {"family": family, "source_file": jsonl_path.name, "items": audit_items})

    n = max(len(r8_sem_flags), 1)
    k_r8 = sum(r8_sem_flags)
    k_t1 = sum(top1_sem_flags)
    return {
        "family": family,
        "source_file": jsonl_path.name,
        "n": len(r8_sem_flags),
        "n_target": len(recs),
        "R@8_sem": round(k_r8 / n, 4),
        "R@8_sem_ci95": [round(x, 4) for x in clopper_pearson_ci(k_r8, len(r8_sem_flags))],
        "top1_conf_sem": round(k_t1 / n, 4),
        "audit_sample_n": len(audit_items),
    }


def _cand_sketch_embs(cands: List[str], dim: int = 64) -> np.ndarray:
    """Fast deterministic character-trigram embedding sketch (K, dim) for cached calibration."""
    K = len(cands)
    E = np.zeros((K, dim), dtype=np.float64)
    for k, s in enumerate(cands):
        txt = " ".join(str(s).lower().split())
        if len(txt) < 3:
            E[k, zlib.crc32(txt.encode("utf-8")) % dim] = 1.0
        else:
            for i in range(len(txt) - 2):
                g = txt[i : i + 3]
                h = (ord(g[0]) * 131 + ord(g[1]) * 17 + ord(g[2])) % dim
                E[k, h] += 1.0
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    return E / np.where(norms > 1e-12, norms, 1.0)


def _normalize_extracted_answer(text: Any) -> str:
    """Canonical lowercase whitespace-collapsed key for answer equivalence classes."""
    return " ".join(str(text).strip().lower().split())


def aggregate_equivalence_class_probs(
    exts: Sequence[Any],
    raw_scores: np.ndarray,
    null_logit: float,
    flags: Sequence[bool],
) -> Tuple[np.ndarray, float, List[bool]]:
    """Aggregate slot softmax probability mass by normalized answer equivalence class.

    Summing slot probabilities of identical normalized extracted answers guarantees
    unanimous K/K consensus concentrates probability mass onto one winning class
    (p_cond -> 1.0, max_raw_prob -> 1.0) rather than splitting it into ~1/K slots.
    Tie-breaking uses the canonical normalized answer string for strict permutation
    invariance, and all probabilities are strictly clamped to ``[0.0, 1.0]`` so
    Theorem 1 condition (iv) (``s(X) <= 1.0`` a.s.) holds without IEEE-754 overflow.

    Returns:
        p_dedup: (K + 1,) probability vector with equivalence-class masses packed in
            descending real-probability order in slots ``[:U]``, zeros in ``[U:K]``,
            and ``p_null`` in slot ``K``.
        max_raw_prob: Maximum real-only equivalence-class probability (no Null-Slot),
            strictly clamped to ``[0.0, 1.0]`` (exact ``1.0`` on single-class sets).
        class_flags: Length-K boolean list aligned with ``p_dedup[:K]`` indicating
            correctness of each equivalence class's highest-probability representative.
    """
    K = len(exts)
    norm_exts = [_normalize_extracted_answer(e) for e in exts]

    full_z = np.append(np.asarray(raw_scores, dtype=np.float64), float(null_logit))
    full_z = full_z - float(np.max(full_z))
    ep = np.exp(full_z)
    p_slot = ep / float(ep.sum())

    rz = np.asarray(raw_scores, dtype=np.float64) - float(np.max(raw_scores))
    rp_exp = np.exp(rz)
    rp_slot = rp_exp / float(rp_exp.sum())

    groups: Dict[str, List[int]] = {}
    for k_idx, ne in enumerate(norm_exts):
        groups.setdefault(ne, []).append(k_idx)

    # Permutation-invariant descending real-only equivalence-class probability ordering
    ordered = sorted(
        groups.items(),
        key=lambda kv: (-float(sum(rp_slot[k] for k in kv[1])), kv[0]),
    )
    p_dedup = np.zeros(K + 1, dtype=np.float64)
    class_flags = [False] * K
    max_rp = 0.0
    single_class = len(ordered) == 1
    for g_idx, (_, idxs) in enumerate(ordered):
        p_mass = float(np.clip(sum(p_slot[k] for k in idxs), 0.0, 1.0))
        rp_mass = 1.0 if single_class else float(np.clip(sum(rp_slot[k] for k in idxs), 0.0, 1.0))
        p_dedup[g_idx] = p_mass
        if rp_mass > max_rp:
            max_rp = rp_mass
        rep_k = max(idxs, key=lambda k: (float(p_slot[k]), int(bool(flags[k]))))
        class_flags[g_idx] = bool(flags[rep_k])
    p_dedup[K] = float(np.clip(p_slot[K], 0.0, 1.0))
    p_total = float(p_dedup.sum())
    if p_total > 1.0:
        p_dedup = np.clip(p_dedup / p_total, 0.0, 1.0)
    return p_dedup, float(np.clip(max_rp, 0.0, 1.0)), class_flags


def extract_stage3b_query_features(
    exts: Sequence[Any],
    confs: Sequence[float],
    flags: Sequence[bool],
    *,
    genrm_logits: Optional[Sequence[float]] = None,
    dim: int = 64,
) -> Tuple[np.ndarray, np.ndarray, float, float, List[bool]]:
    """Compute permutation-invariant Stage 3b verifier probs, multiset embeddings,
    equivalence-class-aligned ``r_geo``, and bounded 1D baseline confidence score.

    When ``genrm_logits`` is absent (Stage 3b heuristic proxy mode), the 1D comparator
    uses the symmetric confidence score ``freq_top * exp(mean(mean_log_conf_top))``
    built from the exact same ``(freq, mean_log_conf)`` inputs (zero Null-Slot, zero
    ``dev`` matchability model), preserving token-confidence resolution across
    unanimous ``K/K`` queries while remaining strictly clamped in ``[0.0, 1.0]``.
    """
    K = len(exts)
    norm_exts = [_normalize_extracted_answer(e) for e in exts]
    conf_arr = np.asarray(confs, dtype=np.float64)
    freq = np.array([sum(1 for x in norm_exts if x == ne) / float(K) for ne in norm_exts], dtype=np.float64)
    if genrm_logits is not None:
        raw_s = np.asarray(genrm_logits, dtype=np.float64) + 0.5 * freq
    else:
        raw_s = conf_arr + 1.5 * freq

    # Heuristic Null-Slot proxy from inverse consensus & max score (no trained Null-Slot)
    null_s = -1.0 * float(np.max(raw_s)) + (1.0 - float(np.max(freq))) * 2.0
    p_dedup, max_rp, c_flags = aggregate_equivalence_class_probs(exts, raw_s, null_s, flags)

    # Reconstruct exact same permutation-invariant equivalence-class order to align embeddings & top class
    rz = raw_s - float(np.max(raw_s))
    rp_exp = np.exp(rz)
    rp_slot = rp_exp / float(rp_exp.sum())
    groups: Dict[str, List[int]] = {}
    for k_idx, ne in enumerate(norm_exts):
        groups.setdefault(ne, []).append(k_idx)
    ordered = sorted(
        groups.items(),
        key=lambda kv: (-float(sum(rp_slot[k] for k in kv[1])), kv[0]),
    )

    raw_embs = _cand_sketch_embs(list(exts), dim=dim)
    class_embs = np.zeros((K, dim), dtype=np.float64)
    for g_idx, (_, idxs) in enumerate(ordered):
        # Every slot in idxs shares the exact same normalized string and unit-norm sketch embedding
        class_embs[g_idx] = raw_embs[idxs[0]]

    p_real = p_dedup[:K]
    p_real_sum = float(p_real.sum())
    p_cond = (p_real / p_real_sum) if p_real_sum > 1e-12 else np.full(K, 1.0 / max(K, 1), dtype=np.float64)
    r_geo_aligned = float(np.linalg.norm(p_cond @ class_embs))

    if genrm_logits is not None:
        baseline_score = float(np.clip(max_rp, 0.0, 1.0))
    else:
        top_idxs = ordered[0][1]
        freq_top = len(top_idxs) / float(K)
        mean_lc_top = float(np.mean(conf_arr[top_idxs]))
        baseline_score = float(np.clip(freq_top * math.exp(min(0.0, mean_lc_top)), 0.0, 1.0))

    return p_dedup, raw_embs, r_geo_aligned, baseline_score, c_flags


def _safe_pearson_r(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    if len(xv) < 2 or float(np.std(xv)) <= 1e-12 or float(np.std(yv)) <= 1e-12:
        return None
    r = float(np.corrcoef(xv, yv)[0, 1])
    return round(r, 4) if np.isfinite(r) else None


def run_open_set_calibration_suite(
    dev_recs: List[Dict[str, Any]],
    cal_recs: List[Dict[str, Any]],
    eval_recs: List[Dict[str, Any]],
    *,
    use_sem_flags: bool = False,
    seed: int = 0,
) -> Dict[str, Any]:
    """Run full Pillar 4 OS-CRC-1D + OS-LTT-1D/2D + Closed-CP + MaxProb comparison.

    Aggregates candidate probability mass over normalized answer equivalence classes
    before computing ``p_cond``, ``baseline_1d_maxprob``, ``matchability_features``,
    ``legacy_closed_split_cp``, and top-1 calibration metrics. When ``genrm_logits``
    are absent, uses a documented heuristic consensus/logprob Null-Slot proxy rather
    than a learned Null-Slot.
    """

    has_genrm_suite = bool(
        all("genrm_logits" in r for r in dev_recs)
        and all("genrm_logits" in r for r in cal_recs)
        and all("genrm_logits" in r for r in eval_recs)
    )
    baseline_1d_mode = (
        "clamped_equivalence_class_softmax_maxprob"
        if has_genrm_suite
        else "symmetric_freq_exp_mean_log_conf"
    )

    def _extract_arrays(recs: List[Dict[str, Any]]):
        N = len(recs)
        K = len(recs[0]["raw_candidates"])
        ver_probs = np.zeros((N, K + 1), dtype=np.float64)
        embs = np.zeros((N, K, 64), dtype=np.float64)
        r_geo_aligned = np.zeros(N, dtype=np.float64)
        hits = np.zeros(N, dtype=bool)
        top1_corr = np.zeros(N, dtype=bool)
        max_raw_prob = np.zeros(N, dtype=np.float64)
        all_class_flags: List[List[bool]] = []

        for i, r in enumerate(recs):
            flags = r["sem_correct_flags"] if (use_sem_flags and "sem_correct_flags" in r) else r["correct_flags"]
            hits[i] = bool(any(flags))
            exts = r["extracted"]
            confs = r["mean_log_conf"]
            g_logits = r["genrm_logits"] if "genrm_logits" in r else None
            p_dedup, raw_embs, r_geo_i, base_score_i, c_flags = extract_stage3b_query_features(
                exts, confs, flags, genrm_logits=g_logits, dim=64
            )
            ver_probs[i] = p_dedup
            top_g = int(np.argmax(p_dedup[:K]))
            top1_corr[i] = bool(c_flags[top_g])
            max_raw_prob[i] = base_score_i
            all_class_flags.append(c_flags)
            embs[i] = raw_embs
            r_geo_aligned[i] = r_geo_i

        # Compute [p_null, multiset U_epi, deduplicated U_ale, _] then assign equivalence-class-aligned r_geo
        feats = matchability_features(ver_probs, embs)
        feats[:, 3] = r_geo_aligned
        p_cond = conditional_top1_prob(ver_probs)
        return ver_probs, feats, p_cond, hits, top1_corr, np.clip(max_raw_prob, 0.0, 1.0), all_class_flags

    dev_p, dev_f, dev_pc, dev_h, dev_c, dev_mp, _ = _extract_arrays(dev_recs)
    cal_p, cal_f, cal_pc, cal_h, cal_c, cal_mp, cal_cflags = _extract_arrays(cal_recs)
    ev_p, ev_f, ev_pc, ev_h, ev_c, ev_mp, _ = _extract_arrays(eval_recs)

    # Fit 4-feature MatchabilityEstimator strictly on disjoint dev
    m_full = MatchabilityEstimator(l2_reg=1.0, mode="logistic").fit(dev_f, dev_h.astype(int))
    dev_m = m_full.predict_proba(dev_f)
    cal_m = m_full.predict_proba(cal_f)
    ev_m = m_full.predict_proba(ev_f)

    # Standalone 1 - p_null ablation
    m_null = MatchabilityEstimator(mode="standalone_null").fit(dev_f, dev_h.astype(int))
    cal_m_null = m_null.predict_proba(cal_f)
    ev_m_null = m_null.predict_proba(ev_f)

    # Binary top-1 calibration metrics (ECE, debiased ECE, Brier, Murphy) using fused s(x) = M_hat * p_cond
    ev_s = np.clip(ev_m * ev_pc, 1e-6, 1.0 - 1e-6)
    bin_probs = np.stack([1.0 - ev_s, ev_s], axis=1)
    bin_labels = ev_c.astype(np.int64)
    cal_metrics = {
        "top1_ece": round(candid_ece(bin_probs, bin_labels), 4),
        "top1_debiased_ece": round(debiased_ece(bin_probs, bin_labels), 4),
        "top1_brier": round(brier_score(bin_probs, bin_labels), 4),
        "murphy": murphy_decomposition(bin_probs, bin_labels),
        "baseline_maxprob_correct_corr": _safe_pearson_r(ev_mp, ev_c.astype(float)),
        "fused_score_correct_corr": _safe_pearson_r(ev_s, ev_c.astype(float)),
        "baseline_1d_mode": baseline_1d_mode,
        "max_baseline_score_eval": round(float(np.max(ev_mp)), 12) if len(ev_mp) else 0.0,
        "r_geo_alignment_mode": "equivalence_class_aligned",
        "dev_hit_count": int(dev_h.sum()),
        "cal_hit_count": int(cal_h.sum()),
        "eval_hit_count": int(ev_h.sum()),
    }

    by_alpha: Dict[str, Any] = {}
    for alpha in (0.05, 0.10, 0.20):
        # 1. OS-CRC-1D (4-feature M_hat * p_cond)
        crc_full = OpenSetConformalRiskController(alpha=alpha)
        lam_f = crc_full.fit(cal_m * cal_pc, cal_c)
        attr_f = crc_full.predict(ev_m, ev_pc)
        ev_full = evaluate_open_set_decisions(
            attr_f.answer_mask, ev_c, ev_h, attr_f.abstain_miss_mask, attr_f.abstain_ambig_mask, ev_m
        )
        ev_full["lambda_hat"] = round(lam_f, 5)

        # 2. OS-CRC-1D (standalone 1 - p_null ablation)
        crc_null = OpenSetConformalRiskController(alpha=alpha)
        lam_n = crc_null.fit(cal_m_null * cal_pc, cal_c)
        attr_n = crc_null.predict(ev_m_null, ev_pc)
        ev_null = evaluate_open_set_decisions(attr_n.answer_mask, ev_c, ev_h, m_hat=ev_m_null)
        ev_null["lambda_hat"] = round(lam_n, 5)

        # 3. 1D Confidence / MaxProb CRC baseline (no Null-Slot / no Matchability), strictly clipped to [0, 1]
        crc_mp = OpenSetConformalRiskController(alpha=alpha)
        lam_mp = crc_mp.fit(np.clip(cal_mp, 0.0, 1.0), cal_c)
        ans_mp = np.clip(ev_mp, 0.0, 1.0) > lam_mp
        ev_mp_res = evaluate_open_set_decisions(ans_mp, ev_c, ev_h)
        ev_mp_res["lambda_hat"] = round(lam_mp, 5)

        # Paired bootstrap answer-rate gain of OS-CRC-1D vs 1D MaxProb baseline
        boot_gain = paired_bootstrap_test(
            attr_f.answer_mask.astype(float),
            ans_mp.astype(float),
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED + seed,
            alternative="greater",
        )

        # 4. Closed-set SplitConformalAbstainer baseline (Phase 1 legacy comparator)
        K = cal_p.shape[1] - 1
        cal_real_p = cal_p[:, :K] / np.maximum(cal_p[:, :K].sum(axis=1, keepdims=True), 1e-12)
        ev_real_p = ev_p[:, :K] / np.maximum(ev_p[:, :K].sum(axis=1, keepdims=True), 1e-12)
        # Legacy Closed-CP label: true gold equivalence-class index on hits, argmax proxy on misses
        cal_proxy_y = np.argmax(cal_real_p, axis=1)
        for ci, c_flags in enumerate(cal_cflags):
            true_idxs = [g_i for g_i, ok in enumerate(c_flags) if ok]
            if true_idxs:
                # Choose highest-probability true equivalence class when gold is present in S_K
                cal_proxy_y[ci] = max(true_idxs, key=lambda g_i: float(cal_real_p[ci, g_i]))
        scp = SplitConformalAbstainer(alpha=alpha)
        scp.fit(cal_real_p, cal_proxy_y)
        ans_scp = ~scp.should_abstain(ev_real_p)
        ev_scp = evaluate_open_set_decisions(ans_scp, ev_c, ev_h)

        # 5. OS-LTT-1D (Bonf-5, delta_eff=delta/5) & OS-LTT-2D (Bonf-25) at delta=0.10
        ltt1 = OpenSetLTTController(alpha=alpha, delta=0.10, mode="1d")
        ltt1.fit(dev_m, dev_pc, cal_m, cal_pc, cal_c)
        ev_ltt1 = evaluate_open_set_decisions(ltt1.should_answer(ev_m, ev_pc), ev_c, ev_h)
        ev_ltt1["vacuous"] = ltt1.vacuous_

        ltt2 = OpenSetLTTController(alpha=alpha, delta=0.10, mode="2d")
        ltt2.fit(dev_m, dev_pc, cal_m, cal_pc, cal_c)
        ev_ltt2 = evaluate_open_set_decisions(ltt2.should_answer(ev_m, ev_pc), ev_c, ev_h)
        ev_ltt2["vacuous"] = ltt2.vacuous_

        by_alpha[f"alpha_{alpha:.2f}"] = {
            "os_crc_1d_full": ev_full,
            "os_crc_1d_null_only": ev_null,
            "baseline_1d_maxprob": ev_mp_res,
            "answer_rate_gain_vs_maxprob_bootstrap": boot_gain,
            "legacy_closed_split_cp": ev_scp,
            "os_ltt_1d_bonf5": ev_ltt1,
            "os_ltt_1d_fst5": ev_ltt1,  # backward-compat alias for Bonferroni-5
            "os_ltt_2d_bonf25": ev_ltt2,
        }

    return {"calibration_metrics": cal_metrics, "by_alpha": by_alpha}


def _parse_rollout_filename(path: Path) -> Optional[Dict[str, Any]]:
    """Parse (model_tag, family, role, seed, is_nli, is_genrm) from a Stage 1/2/3 rollout JSONL."""
    name = path.name
    if not name.endswith(".jsonl"):
        return None
    stem = name[:-6]
    is_nli = False
    is_genrm = False
    while True:
        if stem.startswith("nli_scored_"):
            is_nli = True
            stem = stem[len("nli_scored_") :]
        elif stem.startswith("genrm_scored_"):
            is_genrm = True
            stem = stem[len("genrm_scored_") :]
        else:
            break

    seed = 0
    m_seed = re.search(r"_s(\d+)$", stem)
    if m_seed:
        seed = int(m_seed.group(1))
        stem_no_seed = stem[: m_seed.start()]
    else:
        stem_no_seed = stem

    for fam in sorted(ALL_FAMILIES, key=len, reverse=True):
        pat = re.compile(rf"^(?:(?P<prefix>.+)_)?{re.escape(fam)}_(?P<role>dev|cal|eval)(?:_(?P<suffix>.+))?$")
        m = pat.match(stem_no_seed)
        if m:
            prefix = m.group("prefix") or ""
            suffix = m.group("suffix") or ""
            model_tag = "_".join(p for p in (prefix, suffix) if p) or "default"
            return {
                "path": path,
                "model_tag": model_tag,
                "family": fam,
                "role": m.group("role"),
                "seed": seed,
                "is_nli": is_nli,
                "is_genrm": is_genrm,
            }
    return None


def _load_jsonl_records(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _load_merged_split_records(slot: Dict[str, Path]) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Load base rollout records and overlay optional NLI / GenRM fields strictly by ``sid``."""
    used_files: List[str] = []
    base_path = slot.get("base") or slot.get("nli") or slot.get("genrm")
    if base_path is None:
        return [], used_files
    recs = [dict(r) for r in _load_jsonl_records(base_path)]
    used_files.append(base_path.name)

    nli_path = slot.get("nli")
    if nli_path is not None and nli_path != base_path:
        nli_by_sid = {str(r["sid"]): r for r in _load_jsonl_records(nli_path)}
        for r in recs:
            src = nli_by_sid.get(str(r["sid"]))
            if src is not None:
                for k in ("sem_correct_flags", "sem_gold_entailment", "sem_margin", "hit_at_8_sem", "hit_at_1_conf_sem"):
                    if k in src:
                        r[k] = src[k]
        used_files.append(nli_path.name)

    genrm_path = slot.get("genrm")
    if genrm_path is not None and genrm_path != base_path:
        genrm_by_sid = {str(r["sid"]): r for r in _load_jsonl_records(genrm_path)}
        for r in recs:
            src = genrm_by_sid.get(str(r["sid"]))
            if src is not None:
                for k in ("genrm_logits", "hit_at_1_genrm"):
                    if k in src:
                        r[k] = src[k]
        used_files.append(genrm_path.name)

    return recs, used_files


def run_stage3b_calibration_from_dirs(
    input_dirs: Sequence[Path | str],
    outdir: Path | str,
    *,
    families: Optional[Sequence[str]] = None,
    seeds: Optional[Sequence[int]] = None,
    model_tag_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """Pure-CPU Stage 3b calibration replay over disjoint ``dev`` / ``cal`` / ``eval`` JSONL dirs."""
    out_path = Path(outdir)
    out_path.mkdir(parents=True, exist_ok=True)
    target_families = list(families) if families else list(ALL_FAMILIES)
    target_seeds = set(int(s) for s in seeds) if seeds else None

    # Group discovered JSONLs by (family, model_tag, seed, role) -> {"base"|"nli"|"genrm": Path}
    catalog: Dict[Tuple[str, str, int, str], Dict[str, Path]] = {}
    scanned_dir_names: List[str] = []
    for raw_d in input_dirs:
        d = Path(raw_d)
        if not d.is_dir():
            continue
        scanned_dir_names.append(d.name)
        for jp in sorted(d.glob("*.jsonl")):
            meta = _parse_rollout_filename(jp)
            if meta is None:
                continue
            fam = str(meta["family"])
            mtag = str(meta["model_tag"])
            seed = int(meta["seed"])
            role = str(meta["role"])
            if fam not in target_families:
                continue
            if target_seeds is not None and seed not in target_seeds:
                continue
            if model_tag_filter and mtag != model_tag_filter:
                continue
            slot = catalog.setdefault((fam, mtag, seed, role), {})
            if meta["is_nli"]:
                slot.setdefault("nli", jp)
            elif meta["is_genrm"]:
                slot.setdefault("genrm", jp)
            else:
                slot.setdefault("base", jp)

    calibration_by_family: Dict[str, Any] = {}
    families_missing: List[str] = []

    for fam in target_families:
        # Find model tags with at least one complete (dev, cal, eval) triplet
        tags_for_fam = sorted({mtag for (f, mtag, _, _) in catalog.keys() if f == fam})
        complete_by_tag: Dict[str, List[int]] = {}
        for mtag in tags_for_fam:
            cand_seeds = sorted({s for (f, mt, s, _) in catalog.keys() if f == fam and mt == mtag})
            ok_seeds = [
                s
                for s in cand_seeds
                if (fam, mtag, s, "dev") in catalog
                and (fam, mtag, s, "cal") in catalog
                and (fam, mtag, s, "eval") in catalog
            ]
            if ok_seeds:
                complete_by_tag[mtag] = ok_seeds

        if not complete_by_tag:
            families_missing.append(fam)
            continue

        # Select primary model tag: most complete seeds, tie-break preferring qwen25_vllm then alphabetical
        chosen_tag = max(
            complete_by_tag.keys(),
            key=lambda mt: (len(complete_by_tag[mt]), 1 if mt == "qwen25_vllm" else 0, mt),
        )
        chosen_seeds = complete_by_tag[chosen_tag]

        per_seed_results: Dict[str, Any] = {}
        for s in chosen_seeds:
            dev_recs, dev_files = _load_merged_split_records(catalog[(fam, chosen_tag, s, "dev")])
            cal_recs, cal_files = _load_merged_split_records(catalog[(fam, chosen_tag, s, "cal")])
            eval_recs, eval_files = _load_merged_split_records(catalog[(fam, chosen_tag, s, "eval")])
            if not (dev_recs and cal_recs and eval_recs):
                continue

            # Strict split disjointness verification (zero leakage across dev/cal/eval)
            dev_sids = {str(r["sid"]) for r in dev_recs}
            cal_sids = {str(r["sid"]) for r in cal_recs}
            eval_sids = {str(r["sid"]) for r in eval_recs}
            if (dev_sids & cal_sids) or (dev_sids & eval_sids) or (cal_sids & eval_sids):
                raise ValueError(
                    f"Split overlap detected for {fam} ({chosen_tag} s{s}): "
                    f"dev&cal={len(dev_sids & cal_sids)}, dev&eval={len(dev_sids & eval_sids)}, "
                    f"cal&eval={len(cal_sids & eval_sids)}"
                )

            all_have_sem = (
                all("sem_correct_flags" in r for r in dev_recs)
                and all("sem_correct_flags" in r for r in cal_recs)
                and all("sem_correct_flags" in r for r in eval_recs)
            )
            use_sem = bool(fam in ("arc_challenge", "hellaswag") and all_have_sem)
            has_genrm = bool(
                all("genrm_logits" in r for r in dev_recs)
                and all("genrm_logits" in r for r in cal_recs)
                and all("genrm_logits" in r for r in eval_recs)
            )

            suite = run_open_set_calibration_suite(
                dev_recs, cal_recs, eval_recs, use_sem_flags=use_sem, seed=s
            )
            seed_entry = {
                "family": fam,
                "source": "stage3b_generative",
                "model_tag": chosen_tag,
                "seed": s,
                "n_dev": len(dev_recs),
                "n_cal": len(cal_recs),
                "n_eval": len(eval_recs),
                "use_sem_flags": use_sem,
                "has_genrm_logits": has_genrm,
                "prob_aggregation_mode": "normalized_equivalence_class_sum",
                "baseline_1d_mode": suite["calibration_metrics"]["baseline_1d_mode"],
                "r_geo_alignment_mode": "equivalence_class_aligned",
                "null_slot_mode": "genrm_plus_consensus" if has_genrm else "heuristic_consensus_logprob_proxy",
                "source_files": {"dev": dev_files, "cal": cal_files, "eval": eval_files},
                "calibration_metrics": suite["calibration_metrics"],
                "by_alpha": suite["by_alpha"],
            }
            atomic_write_json(out_path / f"calibration_{fam}_s{s}.json", seed_entry)
            per_seed_results[f"s{s}"] = seed_entry

        if not per_seed_results:
            families_missing.append(fam)
            continue

        # Canonical family artifact uses primary seed (s0 if present, else lowest seed) so
        # exact single-split Clopper-Pearson CIs are never pseudo-replicated across seeds,
        # while preserving full per-seed results and across-seed mean/SD statistics.
        primary_key = "s0" if "s0" in per_seed_results else sorted(per_seed_results.keys())[0]
        primary = dict(per_seed_results[primary_key])
        if len(per_seed_results) > 1:
            mr_vals = [float(v["by_alpha"]["alpha_0.10"]["os_crc_1d_full"]["marginal_selective_risk"]) for v in per_seed_results.values()]
            ar_vals = [float(v["by_alpha"]["alpha_0.10"]["os_crc_1d_full"]["answer_rate"]) for v in per_seed_results.values()]
            mp_vals = [float(v["by_alpha"]["alpha_0.10"]["baseline_1d_maxprob"]["answer_rate"]) for v in per_seed_results.values()]
            gain_vals = [ar - mp for ar, mp in zip(ar_vals, mp_vals)]
            primary["across_seed_summary_alpha_0.10"] = {
                "n_seeds": len(per_seed_results),
                "os_crc_marg_risk_mean": round(float(np.mean(mr_vals)), 4),
                "os_crc_marg_risk_sd": round(float(np.std(mr_vals, ddof=1)), 4),
                "os_crc_marg_risk_range": [round(min(mr_vals), 4), round(max(mr_vals), 4)],
                "os_crc_ans_rate_mean": round(float(np.mean(ar_vals)), 4),
                "os_crc_ans_rate_sd": round(float(np.std(ar_vals, ddof=1)), 4),
                "ans_gain_vs_maxprob_mean": round(float(np.mean(gain_vals)), 4),
                "ans_gain_vs_maxprob_sd": round(float(np.std(gain_vals, ddof=1)), 4),
            }
            primary["per_seed"] = per_seed_results

        atomic_write_json(out_path / f"calibration_{fam}.json", primary)
        calibration_by_family[fam] = primary

    summary = {
        "schema_version": "candid_phase2_stage3b_v1",
        "source": "stage3b_generative",
        "scanned_dir_names": scanned_dir_names,
        "families_evaluated": [f for f in target_families if f in calibration_by_family],
        "families_missing": families_missing,
        "calibration_by_family": calibration_by_family,
    }
    atomic_write_json(out_path / "stage3_calibration_summary.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--nli-inputs", default="", help="Comma-separated family:jsonl_path pairs for DeBERTa NLI R@8_sem scoring")
    ap.add_argument(
        "--run-stage3b-dir",
        action="append",
        default=[],
        help="Pure-CPU Stage 3b mode: comma-separated (or repeated) directories of disjoint dev/cal/eval JSONLs",
    )
    ap.add_argument("--stage3b-families", default="", help="Optional comma-separated families for --run-stage3b-dir")
    ap.add_argument("--stage3b-seeds", default="0,1,2", help="Comma-separated seeds for --run-stage3b-dir")
    ap.add_argument("--stage3b-model-tag", default="", help="Optional model_tag filter for --run-stage3b-dir")
    ap.add_argument("--wall-guard-sec", type=float, default=1750.0)
    args = ap.parse_args()

    guard = WallClockGuard(args.wall_guard_sec)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    report: Dict[str, Any] = {"nli_results": {}}

    pairs = [p.strip() for p in args.nli_inputs.split(",") if p.strip()]
    stage3b_dirs: List[Path] = []
    for raw_entry in args.run_stage3b_dir:
        for part in str(raw_entry).split(","):
            part_s = part.strip()
            if part_s:
                stage3b_dirs.append(Path(part_s))

    if pairs:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        nli_spec = MODELS["deberta_nli"]
        nli_tok = AutoTokenizer.from_pretrained(nli_spec.repo_id, revision=nli_spec.revision)
        nli_mod = AutoModelForSequenceClassification.from_pretrained(
            nli_spec.repo_id, revision=nli_spec.revision, torch_dtype=torch.float16
        ).cuda().eval()
        ent_id = int(nli_mod.config.label2id["entailment"])
        assert ent_id == 0

        split_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for item in pairs:
            fam, jp_str = item.split(":", 1)
            jp = Path(jp_str)
            if not jp.is_file():
                continue
            if fam not in split_cache:
                sp = load_family_splits(fam)
                split_cache[fam] = {str(r["sid"]): r for r in (sp["eval"] + sp["dev"] + sp["cal"])}
            res = score_nli_semantic_recall(fam, jp, split_cache[fam], nli_mod, nli_tok, ent_id, outdir, guard=guard)
            report["nli_results"][jp.name] = res
            print(f"[stage3_nli] {jp.name}: {res}", flush=True)

        atomic_write_json(outdir / "stage3_nli_summary.json", report)

    stage3b_summary: Optional[Dict[str, Any]] = None
    if stage3b_dirs:
        # If NLI just ran in the same invocation, ensure outdir is also visible to overlay newly scored NLI JSONLs
        search_dirs = list(stage3b_dirs)
        if pairs and outdir not in search_dirs:
            search_dirs.append(outdir)
        s3b_fams = [f.strip() for f in args.stage3b_families.split(",") if f.strip()] or None
        s3b_seeds = [int(s.strip()) for s in args.stage3b_seeds.split(",") if s.strip()] or None
        stage3b_summary = run_stage3b_calibration_from_dirs(
            search_dirs,
            outdir,
            families=s3b_fams,
            seeds=s3b_seeds,
            model_tag_filter=args.stage3b_model_tag.strip() or None,
        )
        report["stage3b_calibration"] = {
            "families_evaluated": stage3b_summary["families_evaluated"],
            "families_missing": stage3b_summary["families_missing"],
        }
        print(
            f"[stage3b_cal] Evaluated {stage3b_summary['families_evaluated']} "
            f"(missing={stage3b_summary['families_missing']})",
            flush=True,
        )

    if not pairs and not stage3b_dirs:
        atomic_write_json(outdir / "stage3_nli_summary.json", report)

    stage_name = (
        "stage3b_calibration"
        if (stage3b_dirs and not pairs)
        else ("stage3_nli_and_calibration" if (stage3b_dirs and pairs) else "stage3_nli")
    )
    write_stage_manifest(outdir, stage=stage_name, extra=report, wall_seconds=guard.elapsed())
    print(f"[{stage_name}] DONE in {guard.elapsed():.1f}s", flush=True)


if __name__ == "__main__":
    main()
