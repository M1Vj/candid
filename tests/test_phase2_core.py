"""Comprehensive offline CPU unit tests for CANDID Phase 2 v2.1.

Covers all Phase 2 engineering invariants and all 4 v2.1 Spec P0-1/P0-2/P1-1/P1-2 requirements:
  1. Pillar 1: exact stop_gradient zero-grad firewall (nabla_proposer L_ver === 0),
     aMCL batch-utilization balance gradient flow, trained Null-Slot (noul) supervision.
  2. Pillar 2 (P0-1): Partition-DPP (D5P4) greedy Cholesky selection, Reward-Masked DQO
     correct-manifold gating, Dream 1-token logit shift, vectorized multi-batch Fast-dLLM
     decoder at batch_size=16 (no batch-0 hang!) + KV-cache survivor gathering (16 -> 8)
     + exact global block-level pruning schedule + dual_cache=True rejection.
  3. Pillar 2 (P0-2): Venv isolation contract (venv_dream pins transformers==4.49.0 and
     excludes vllm; venv_vllm isolated).
  4. Pillar 3: Right-continuous OS-CRC-1D tie-safe calibration, exact Theorem 1 finite-sample
     guarantee even when proposal recall M < 1 - alpha, humaneval n_cal=20 k_max=0 boundary,
     OS-LTT-1D & OS-LTT-2D exact binomial p-values & vacuity floor n_min=45 > 20, zero-leakage
     ABSTAIN_MISS vs ABSTAIN_AMBIG attribution, MatchabilityEstimator on disjoint dev.
  5. Statistical rigor (P1-2): Clopper-Pearson exact CIs, deterministic paired bootstrap,
     Holm-Bonferroni FWER adjustment, Stage 3b ablation scope, P04 SHA-256 eval parity
     including openai/gsm8k config="socratic", MBPP AST/13-gram/token dedup, and sandbox
     timeout/network isolation.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from candid.dpp import (
    cosine_psd_kernel,
    dream_shift_logits,
    matchability_features,
    partition_dpp_greedy_map,
    reward_masked_dqo_reward,
    von_neumann_kernel_entropy,
)
from candid.firewall import (
    CandidFirewallModel,
    CrossCandidateVerifier,
    OptionQueryModuleV2,
    annealed_mcl_loss,
    annealed_tau,
    apply_synthetic_gold_drop,
    verifier_loss,
)
from candid.open_conformal import (
    MatchabilityEstimator,
    OpenSetConformalRiskController,
    OpenSetLTTController,
    conditional_top1_prob,
    evaluate_open_set_decisions,
    exact_binom_cdf,
)
from candid.stats import clopper_pearson_ci, holm_bonferroni, paired_bootstrap_test
from experiments.phase2.config import (
    ALL_FAMILIES,
    BLOCK_SIZE,
    FAMILY_DATASET_SPECS,
    MAX_NEW_TOKENS,
    SIM_FAMILIES,
    STAGE3B_ABLATION_SCOPE,
    d5p4_prune_schedule,
)
from experiments.phase2.dream_fast_dllm import (
    EULER_MASCHERONI,
    crop_past_key_values,
    dream_block_generate_batch,
    gather_past_key_values,
    vectorized_select_transfer_indices,
)
from experiments.phase2.stage0_firewall import _sample_non_gold_negatives
from experiments.phase2.stage3a_firewall_matrix import (
    _parse_force_specs,
    _should_force_cell,
    build_open_set_plan,
    evaluate_open_set_suite,
    parse_args as stage3a_parse_args,
)
from experiments.phase2.stage3_nli_and_calibration import (
    aggregate_equivalence_class_probs,
    extract_stage3b_query_features,
    run_open_set_calibration_suite,
)
from experiments.phase2.sandbox import (
    evaluate_humaneval_candidate,
    evaluate_mbpp_candidate,
    run_python_sandbox,
)
from experiments.phase2.splits import (
    deduplicate_mbpp_against_eval,
    stratified_hellaswag_indices,
    verify_disjoint_ranges,
    verify_p04_eval_spec_parity,
)
from experiments.phase2.venv_bootstrap import (
    VENV_DREAM_PACKAGES,
    build_venv_bootstrap_shell,
)


# ------------------------------------------------------------------ Pillar 1: Firewall & aMCL
def test_stop_gradient_firewall_exact_zero_proposer_grad():
    torch.manual_seed(0)
    model = CandidFirewallModel(dim=32, n_options=8, n_heads=4, firewall=True, seed=0)
    pooled = torch.randn(4, 32, requires_grad=True)
    memory = torch.randn(4, 10, 32, requires_grad=True)
    out = model(pooled, memory)

    gold_idx = torch.tensor([0, 3, 7, 8], dtype=torch.long)  # index 8 = Null-Slot
    loss_dict = verifier_loss(out.verifier_logits, gold_idx)
    loss_dict["loss"].backward()

    # Exact zero gradient on proposer AND upstream encoder inputs
    for name, p in model.proposer.named_parameters():
        assert p.grad is None or torch.all(p.grad == 0), f"Firewall breached on proposer.{name}"
    assert pooled.grad is None or torch.all(pooled.grad == 0)
    assert memory.grad is None or torch.all(memory.grad == 0)

    # Verifier & null_mlp MUST receive non-zero task gradient (fixes D7!)
    null_grads = [p.grad.abs().max().item() for p in model.verifier.null_mlp.parameters() if p.grad is not None]
    assert null_grads and max(null_grads) > 0.0


def test_firewall_disabled_ablation_propagates_grad_to_proposer():
    torch.manual_seed(0)
    model = CandidFirewallModel(dim=32, n_options=8, n_heads=4, firewall=False, seed=0)
    pooled = torch.randn(4, 32)
    memory = torch.randn(4, 10, 32)
    out = model(pooled, memory)
    loss_dict = verifier_loss(out.verifier_logits, torch.tensor([0, 1, 2, 8]))
    loss_dict["loss"].backward()

    prop_max = max(
        p.grad.abs().max().item()
        for p in model.proposer.parameters()
        if p.grad is not None
    )
    assert prop_max > 0.0


def test_amcl_batch_balance_and_synthetic_gold_drop():
    torch.manual_seed(1)
    proposer = OptionQueryModuleV2(dim=32, n_options=8, n_heads=4, seed=1)
    pooled = torch.randn(16, 32)
    memory = torch.randn(16, 12, 32)
    golds = torch.randn(16, 32)
    negs = torch.randn(20, 32)

    opts = proposer(pooled, memory)
    tau = annealed_tau(step=5, total_steps=20, tau_start=2.0, tau_end=0.05)
    assert 0.05 <= tau <= 2.0
    res = annealed_mcl_loss(opts, golds, tau=tau, beta_bal=0.2, negative_embs=negs)
    res["loss"].backward()
    assert res["effective_slots"].item() >= 1.0
    assert proposer.query_embed.grad is not None
    assert proposer.query_embed.grad.abs().max().item() > 0.0

    # Synthetic gold-drop converts ~25% of closed-set gold rows into Null-Slot (index K)
    # preserving constant cardinality via cross-batch negative replacement when B >= 2
    g_idx = torch.zeros(200, dtype=torch.long)
    cands = torch.randn(200, 4, 32)
    gen = torch.Generator().manual_seed(42)
    new_cands, new_g, new_mask = apply_synthetic_gold_drop(cands, g_idx, drop_prob=0.25, generator=gen)
    dropped = new_g == 4
    assert 30 <= int(dropped.sum()) <= 70
    assert bool(new_mask.all())  # constant cardinality preserved (Audit P1-2)
    assert not torch.allclose(new_cands[dropped, 0], cands[dropped, 0])


# ------------------------------------------------------------------ Pillar 2: D5P4, DQO & Multi-Batch Fast-dLLM
def test_partition_dpp_selects_one_per_group_and_prefers_diverse_high_quality():
    # 4 groups of 2 -> M=8, K=4
    # Group 0 has high-quality vec [1,0,0,0]; Group 1 has duplicate [1,0,0,0] vs orthogonal [0,1,0,0]
    embs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],  # g0:0 (high Q)
            [1.0, 0.0, 0.0, 0.0],  # g0:1 (low Q)
            [1.0, 0.0, 0.0, 0.0],  # g1:2 (duplicate of g0:0)
            [0.0, 1.0, 0.0, 0.0],  # g1:3 (orthogonal!)
            [0.0, 0.0, 1.0, 0.0],  # g2:4 (orthogonal!)
            [1.0, 0.0, 0.0, 0.0],  # g2:5 (duplicate)
            [0.0, 0.0, 0.0, 1.0],  # g3:6 (orthogonal!)
            [0.0, 1.0, 0.0, 0.0],  # g3:7 (duplicate of g1:3)
        ],
        dtype=np.float64,
    )
    quality = np.array([1.0, -2.0, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9])
    groups = [[0, 1], [2, 3], [4, 5], [6, 7]]
    sim = cosine_psd_kernel(embs)
    chosen = partition_dpp_greedy_map(quality, sim, groups, beta=1.0)
    assert chosen == [0, 3, 4, 6]


def test_reward_masked_dqo_confines_diversity_to_correct_manifold():
    # Two orthogonal wrong answers give ZERO diversity bonus; two orthogonal correct answers give > 0
    embs = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    all_wrong = reward_masked_dqo_reward(torch.tensor([0.0, 0.0, 0.0, 0.0]), embs, eta=0.5, gamma=2.0)
    assert abs(all_wrong["logdet_bonus"].item()) < 1e-3
    assert torch.allclose(all_wrong["marginal_diversity"], torch.zeros(4), atol=1e-4)

    # Identical correct answers vs orthogonal correct answers
    dup_embs = torch.ones(4, 4)
    dup_res = reward_masked_dqo_reward(torch.tensor([1.0, 1.0, 0.0, 0.0]), dup_embs, eta=0.5, gamma=2.0)
    div_res = reward_masked_dqo_reward(torch.tensor([1.0, 1.0, 0.0, 0.0]), embs, eta=0.5, gamma=2.0)
    assert div_res["logdet_bonus"].item() > dup_res["logdet_bonus"].item() + 0.2
    # Wrong candidates (indices 2, 3) get zero marginal diversity credit
    assert div_res["marginal_diversity"][2].item() == pytest.approx(0.0, abs=1e-4)
    assert div_res["marginal_diversity"][3].item() == pytest.approx(0.0, abs=1e-4)


def test_dream_shift_logits_exact():
    x = torch.arange(2 * 5 * 3).view(2, 5, 3).float()
    shifted = dream_shift_logits(x)
    assert torch.equal(shifted[:, 0, :], x[:, 0, :])
    assert torch.equal(shifted[:, 1:, :], x[:, :-1, :])


class _MockDynamicCache:
    """Minimal HF DynamicCache-compatible mock that mutates in-place on update."""

    def __init__(self) -> None:
        self.key_cache: list[torch.Tensor] = []
        self.value_cache: list[torch.Tensor] = []
        self._seen_tokens: int = 0

    def update(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int) -> None:
        while len(self.key_cache) <= layer_idx:
            self.key_cache.append(k)
            self.value_cache.append(v)
        else:
            self.key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], k], dim=2)
            self.value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], v], dim=2)
        self._seen_tokens = self.key_cache[0].shape[2]


class _MockDreamModel(nn.Module):
    """Lightweight deterministic Dream-7B mock with Prefix KV-cache verification."""

    def __init__(self, vocab_size: int = 64, dim: int = 16, n_layers: int = 2) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_layers = n_layers
        self.emb = nn.Embedding(vocab_size, dim)
        self.proj = nn.Linear(dim, vocab_size)

    def forward(self, input_ids: torch.Tensor, past_key_values=None, use_cache: bool = False):
        B, L = input_ids.shape
        h = self.emb(input_ids)
        logits = self.proj(h)
        k_new = h.unsqueeze(1)
        v_new = h.unsqueeze(1)
        if past_key_values is not None:
            # Verify batch dimension matches existing cache strictly (catches any missing KV gather!)
            if hasattr(past_key_values, "key_cache") and len(past_key_values.key_cache) > 0:
                assert past_key_values.key_cache[0].shape[0] == B
            elif hasattr(past_key_values, "layers") and len(past_key_values.layers) > 0:
                k0 = getattr(past_key_values.layers[0], "keys", None)
                if k0 is not None:
                    assert k0.shape[0] == B
            for layer_idx in range(self.n_layers):
                past_key_values.update(k_new, v_new, layer_idx)
            # Simulate DreamModel.forward returning MaskedLMOutput WITHOUT past_key_values field!
            return {"logits": logits, "last_hidden_state": h}
        elif use_cache:
            pkv = _MockDynamicCache()
            for layer_idx in range(self.n_layers):
                pkv.update(k_new, v_new, layer_idx)
            return {"logits": logits, "last_hidden_state": h, "past_key_values": pkv}
        return {"logits": logits, "last_hidden_state": h, "past_key_values": None}


def test_vectorized_fast_dllm_multibatch_16_to_8_with_kv_gather():
    """v2.1 Spec P0-1 proof: batch_size=16 unmasks ALL rows (zero hang) & gathers KV 16->8."""
    torch.manual_seed(7)
    mask_id = 63
    model = _MockDreamModel(vocab_size=64, dim=16, n_layers=2)
    prompt = torch.randint(0, 50, (1, 12)).expand(16, 12).clone()

    # Multi-block (max_new_tokens=64 -> 2 blocks of 32; global D5P4 prune after block 0)
    out = dream_block_generate_batch(
        model,
        prompt,
        mask_token_id=mask_id,
        max_new_tokens=64,
        steps_per_block=4,
        block_size=32,
        use_cache=True,
        dual_cache=False,
        confidence_threshold=0.95,
        temperature=0.8,
        gumbel_noise_scale=0.25,
        use_d5p4=True,
        d5p4_keep_k=8,
        seed=42,
    )
    assert out.d5p4_applied is True
    assert out.prune_block_idx == 0
    assert out.generated_tokens.shape == (8, 64)
    assert out.sequences.shape == (8, 12 + 64)
    # Zero remaining masks across ALL 8 surviving rows
    assert not bool((out.generated_tokens == mask_id).any())
    # Exactly 1 survivor per pair [(0,1), (2,3), ..., (14,15)]
    assert len(out.survivor_indices) == 8
    for g_idx, chosen in enumerate(out.survivor_indices):
        assert chosen in (2 * g_idx, 2 * g_idx + 1)

    # Verify dual_cache=True is explicitly forbidden (NVlabs/Fast-dLLM#66)
    with pytest.raises(ValueError, match="dual_cache=True is forbidden"):
        dream_block_generate_batch(
            model, prompt[:2], mask_token_id=mask_id, max_new_tokens=32, dual_cache=True
        )

    # Verify single-block (sst2 max_new_tokens=32) also prunes cleanly
    out_single = dream_block_generate_batch(
        model,
        prompt,
        mask_token_id=mask_id,
        max_new_tokens=32,
        steps_per_block=4,
        block_size=32,
        use_cache=True,
        dual_cache=False,
        use_d5p4=True,
        d5p4_keep_k=8,
        seed=42,
    )
    assert out_single.d5p4_applied is True
    assert out_single.generated_tokens.shape == (8, 32)
    assert not bool((out_single.generated_tokens == mask_id).any())


def test_vectorized_select_transfer_never_stalls_non_zero_rows():
    conf = torch.tensor([[0.99, 0.1, 0.1], [0.05, 0.04, 0.03], [0.02, 0.01, 0.0]])
    mask = torch.ones((3, 3), dtype=torch.bool)
    quota = torch.tensor([1, 1, 1])
    tr = vectorized_select_transfer_indices(conf, mask, quota, threshold=0.9)
    # Row 0..2 MUST each unmask >= 1 token (upstream Fast-dLLM L517-520 froze rows 1 and 2!)
    assert bool((tr.sum(dim=1) >= 1).all())


def test_gather_and_crop_tuple_kv_cache():
    pkv = tuple((torch.randn(16, 4, 20, 8), torch.randn(16, 4, 20, 8)) for _ in range(3))
    idx = torch.tensor([0, 3, 4, 7, 8, 11, 12, 15])
    gathered = gather_past_key_values(pkv, idx)
    assert len(gathered) == 3
    assert gathered[0][0].shape == (8, 4, 20, 8)
    assert torch.equal(gathered[0][0][1], pkv[0][0][3])
    cropped = crop_past_key_values(gathered, 12)
    assert cropped[0][0].shape == (8, 4, 12, 8)


def test_p0_2_venv_isolation_contract():
    assert "transformers==4.49.0" in VENV_DREAM_PACKAGES
    assert not any("vllm" in pkg.lower() for pkg in VENV_DREAM_PACKAGES)
    dream_sh = build_venv_bootstrap_shell("venv_dream")
    vllm_sh = build_venv_bootstrap_shell("venv_vllm")
    assert "transformers==4.49.0" in dream_sh and "vllm" not in dream_sh
    assert "vllm" in vllm_sh


# ------------------------------------------------------------------ Pillar 3: OS-CRC-1D & OS-LTT
def test_os_crc_1d_strict_inequality_ties_and_open_set_guarantee():
    rng = np.random.default_rng(123)
    # Synthetic open-set regime where proposal recall M = 0.60 < 1 - alpha (0.90)
    # Closed-set Split-CP breaks here; OS-CRC-1D MUST maintain E[ans & wrong] <= alpha
    violations = []
    for rep in range(60):
        n_cal, n_eval = 300, 400
        hit = rng.random(n_cal + n_eval) < 0.60
        m_hat = np.clip(np.where(hit, rng.beta(5, 2, n_cal + n_eval), rng.beta(2, 5, n_cal + n_eval)), 0.01, 0.99)
        p_cond = np.clip(rng.beta(4, 2, n_cal + n_eval), 0.01, 0.99)
        correct = hit & (rng.random(n_cal + n_eval) < p_cond)
        scores = m_hat * p_cond

        crc = OpenSetConformalRiskController(alpha=0.10)
        crc.fit(scores[:n_cal], correct[:n_cal])
        pred = crc.predict(m_hat[n_cal:], p_cond[n_cal:])
        marg_risk = float(np.mean(pred.answer_mask & (~correct[n_cal:])))
        violations.append(marg_risk)

    assert np.mean(violations) <= 0.105

    # Tie-safety stress test (many tied error scores)
    cal_s = np.array([0.5, 0.5, 0.5, 0.8, 0.8, 0.9, 0.2, 0.2, 0.95, 0.99])
    cal_c = np.array([False, False, True, False, False, True, True, True, True, True])
    crc_tie = OpenSetConformalRiskController(alpha=0.20)
    lam = crc_tie.fit(cal_s, cal_c)
    assert int(np.sum((cal_s > lam) & (~cal_c))) <= crc_tie.k_max_


def test_humaneval_n_cal_20_boundary_and_ltt_vacuity_floor():
    # n_cal=20, alpha=0.05 -> floor(21 * 0.05) - 1 = 0 (k_max = 0!)
    s = np.linspace(0.1, 0.95, 20)
    c = np.ones(20, dtype=bool)
    c[10] = False  # 1 error at score s[10]
    crc = OpenSetConformalRiskController(alpha=0.05)
    lam = crc.fit(s, c)
    assert crc.k_max_ == 0
    assert lam == pytest.approx(s[10])

    # Verify k_max < 0 (n_cal=10, alpha=0.05 -> floor(11*0.05)-1 = -1) returns lam=1.0 cleanly (Audit P1-4)
    crc_tiny = OpenSetConformalRiskController(alpha=0.05)
    assert crc_tiny.fit(np.linspace(0.1, 0.9, 10), np.ones(10, dtype=bool)) == 1.0
    assert crc_tiny.k_max_ == -1

    # Exact binomial LTT vacuity floor at alpha=0.05, delta=0.10 -> ceil(ln(0.1)/ln(0.95)) = 45 > 20
    assert OpenSetLTTController.min_n_zero_error(0.05, 0.10) == 45
    ltt = OpenSetLTTController(alpha=0.05, delta=0.10, mode="1d")
    res = ltt.fit(s, np.ones(20), s, np.ones(20), np.ones(20, dtype=bool))
    assert res is None and ltt.vacuous_ is True

    # Large-cal family (n_cal=500) certifies non-vacuously when high-score region has risk < alpha
    rng = np.random.default_rng(99)
    n = 500
    dm = rng.uniform(0.2, 0.99, n)
    dp = rng.uniform(0.2, 0.99, n)
    cm = rng.uniform(0.2, 0.99, n)
    cp = rng.uniform(0.2, 0.99, n)
    high_conf = (cm * cp) > 0.50
    cc = np.where(high_conf, rng.random(n) < 0.99, rng.random(n) < 0.60)
    ltt1 = OpenSetLTTController(alpha=0.10, delta=0.10, mode="1d")
    t1 = ltt1.fit(dm, dp, cm, cp, cc)
    assert t1 is not None and not ltt1.vacuous_
    ltt2 = OpenSetLTTController(alpha=0.10, delta=0.10, mode="2d")
    t2 = ltt2.fit(dm, dp, cm, cp, cc)
    assert t2 is not None and not ltt2.vacuous_


def test_matchability_estimator_and_zero_leakage_attribution():
    rng = np.random.default_rng(7)
    N, K, D = 200, 4, 8
    logits = rng.normal(size=(N, K + 1))
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    embs = rng.normal(size=(N, K, D))
    ctx = rng.normal(size=(N, D))
    feats = matchability_features(probs, embs, ctx)
    assert feats.shape == (N, 4)
    hits = (feats[:, 0] < np.median(feats[:, 0])).astype(np.int64)

    est = MatchabilityEstimator(l2_reg=1.0, mode="logistic").fit(feats[:100], hits[:100])
    m_hat = est.predict_proba(feats[100:])
    p_cond = conditional_top1_prob(probs[100:])
    assert np.all((m_hat > 0) & (m_hat < 1))
    assert np.all((p_cond >= 0) & (p_cond <= 1))

    crc = OpenSetConformalRiskController(alpha=0.15)
    corr = hits[100:].astype(bool) & (p_cond > 0.4)
    crc.fit(m_hat[:50] * p_cond[:50], corr[:50])
    attr = crc.predict(m_hat[50:], p_cond[50:])
    # Exact partition: answered + abstain_miss + abstain_ambig == all items
    assert np.array_equal(
        attr.answer_mask | attr.abstain_miss_mask | attr.abstain_ambig_mask,
        np.ones(50, dtype=bool),
    )
    assert not np.any(attr.abstain_miss_mask & attr.abstain_ambig_mask)
    ev = evaluate_open_set_decisions(
        attr.answer_mask, corr[50:], hits[150:].astype(bool),
        attr.abstain_miss_mask, attr.abstain_ambig_mask, m_hat[50:],
    )
    assert "abstain_attribution_confusion" in ev
    assert 0.0 <= ev["miss_detection_auroc"] <= 1.0


# ------------------------------------------------------------------ P1-2: Stats, Splits, Dedup & Sandbox
def test_stats_clopper_pearson_bootstrap_holm():
    lo, hi = clopper_pearson_ci(0, 20, alpha=0.05)
    assert lo == 0.0
    assert hi == pytest.approx(1.0 - 0.025 ** (1.0 / 20.0), rel=1e-4)

    a = np.array([1, 1, 1, 1, 1, 1, 1, 1, 0, 1] * 10, dtype=float)
    b = np.array([0, 1, 0, 1, 0, 0, 1, 0, 0, 1] * 10, dtype=float)
    r1 = paired_bootstrap_test(a, b, n_resamples=2000, seed=20261204)
    r2 = paired_bootstrap_test(a, b, n_resamples=2000, seed=20261204)
    assert r1 == r2  # exact determinism
    assert r1["delta"] > 0.4 and r1["p_value"] < 0.01

    adj = holm_bonferroni({"H1": 0.001, "H2": 0.018, "H3": 0.04, "H4": 0.20}, alpha_fwer=0.05)
    assert adj["H1"]["reject_null"] is True
    assert adj["H2"]["reject_null"] is False  # 0.018 > 0.05/3 = 0.01667
    assert adj["H3"]["reject_null"] is False
    assert adj["H4"]["reject_null"] is False


def test_p04_eval_sha256_parity_and_disjoint_splits():
    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = repo_root / "results" / "p04" / "fetch_manifest.json"
    report = verify_p04_eval_spec_parity(manifest_path)
    assert set(report.keys()) == set(ALL_FAMILIES)
    assert report["gsm8k"]["config"] == "socratic"

    # Verify exact pairwise disjointness across official dataset sizes
    official_sizes = {
        "sst2": {"train": 67349, "validation": 872},
        "arc_challenge": {"train": 1119, "validation": 299, "test": 1172},
        "hellaswag": {"train": 39905, "validation": 10042},
        "gsm8k": {"train": 7473, "test": 1319},
        "cruxeval": {"test": 800},
        "humaneval": {"test": 164},
    }
    for fam, sizes in official_sizes.items():
        res = verify_disjoint_ranges(fam, sizes)
        assert res["splits"]["eval"]["count"] == FAMILY_DATASET_SPECS[fam]["expected_eval_n"]
    # Zero HumanEval RL rows
    assert FAMILY_DATASET_SPECS["humaneval"]["train_fit"] is None
    assert FAMILY_DATASET_SPECS["humaneval"]["oof_ver"] is None
    # Stage 3b w/o DQO is simulation families only (P1-2)
    assert set(STAGE3B_ABLATION_SCOPE["wo_dqo"]["families"]) == set(SIM_FAMILIES)
    # D5P4 prune schedule well-defined for all families (P0-1)
    for fam in ALL_FAMILIES:
        sched = d5p4_prune_schedule(MAX_NEW_TOKENS[fam], BLOCK_SIZE)
        assert sched["num_blocks"] >= 1

    # Stratified HellaSwag 1500 subsample is balanced & deterministic
    labels = [i % 4 for i in range(10034)]
    idx1 = stratified_hellaswag_indices(labels, n_target=1500, seed=20261204)
    idx2 = stratified_hellaswag_indices(labels, n_target=1500, seed=20261204)
    assert idx1 == idx2 and len(idx1) == 1500


def test_mbpp_deduplication_and_sandbox_isolation():
    mbpp = [
        {"task_id": 1, "text": "Write a function to add two numbers.", "code": "def add(a, b):\n    return a + b"},
        {"task_id": 2, "text": "Compute prime factorization uniquely.", "code": "def primes(n):\n    out=[]\n    d=2\n    while d*d<=n:\n        while n%d==0:\n            out.append(d); n//=d\n        d+=1\n    if n>1: out.append(n)\n    return out"},
    ]
    protected = ["def sum_two(x, y):\n    return x + y"]  # alpha-renamed AST match to task 1!
    clean, removed = deduplicate_mbpp_against_eval(mbpp, protected)
    assert len(removed) == 1 and removed[0]["task_id"] == 1
    assert len(clean) == 1 and clean[0]["task_id"] == 2

    # Sandbox passes valid code, fails wrong code, times out infinite loop, blocks sockets
    ok = evaluate_humaneval_candidate(
        "def add(a, b):\n", "    return a + b\n", "def check(fn):\n    assert fn(2, 3) == 5\n", "add"
    )
    assert ok.passed is True
    bad = evaluate_mbpp_candidate("def add(a, b): return a - b", ["assert add(2, 3) == 5"])
    assert bad.passed is False
    inf = run_python_sandbox("while True: pass", timeout_sec=0.5, cpu_sec=1)
    assert inf.passed is False and inf.timed_out is True
    net = run_python_sandbox("import socket; socket.socket()", timeout_sec=1.5)
    assert net.passed is False and "network disabled" in (net.error or "")


# ------------------------------------------------------------------ Core Phase 2 Invariant Regressions
class _EarlyEosMockDreamModel(_MockDreamModel):
    """Mock Dream model that forces EOS token emission in block 0 across all rows."""

    def __init__(self, eos_token_id: int = 2, vocab_size: int = 64, dim: int = 16, n_layers: int = 2) -> None:
        super().__init__(vocab_size=vocab_size, dim=dim, n_layers=n_layers)
        self.eos_token_id = int(eos_token_id)

    def forward(self, input_ids: torch.Tensor, past_key_values=None, use_cache: bool = False):
        out = super().forward(input_ids, past_key_values=past_key_values, use_cache=use_cache)
        logits = torch.full_like(out["logits"], -20.0)
        logits[..., self.eos_token_id] = 20.0
        out["logits"] = logits
        return out


def test_d5p4_early_eos_always_prunes_to_exact_keep_k():
    """Early EOS before prune_after_block_idx MUST still run D5P4 16->8."""
    torch.manual_seed(11)
    mask_id = 63
    eos_id = 2
    model = _EarlyEosMockDreamModel(eos_token_id=eos_id, vocab_size=64, dim=16, n_layers=2)
    prompt = torch.randint(5, 50, (1, 10)).expand(16, 10).clone()

    # HumanEval-like schedule: max_new_tokens=256, block_size=32 -> 8 blocks, prune_after_block_idx=3.
    # EOS triggers immediately in block 0 (< 3), yet D5P4 MUST prune 16 -> 8 before returning!
    out = dream_block_generate_batch(
        model,
        prompt,
        mask_token_id=mask_id,
        max_new_tokens=256,
        steps_per_block=4,
        block_size=32,
        use_cache=True,
        dual_cache=False,
        confidence_threshold=0.9,
        temperature=0.7,
        gumbel_noise_scale=0.25,
        use_d5p4=True,
        d5p4_keep_k=8,
        seed=99,
        eos_token_id=eos_id,
    )
    assert out.d5p4_applied is True
    assert out.prune_block_idx == 3
    assert out.generated_tokens.shape[0] == 8
    assert out.sequences.shape[0] == 8
    assert out.generated_tokens.shape[1] == 32  # stopped early after block 0
    assert len(out.survivor_indices) == 8
    for g_idx, chosen in enumerate(out.survivor_indices):
        assert chosen in (2 * g_idx, 2 * g_idx + 1)
    assert EULER_MASCHERONI == pytest.approx(0.5772156649015329, rel=1e-12)


def test_verifier_use_mem_attn_unconfounded_firewall_toggle_and_infonce_no_gold_collision():
    """Identical forward with use_mem_attn=True; zero proposer/memory grad iff firewall=True."""
    dim = 32
    torch.manual_seed(13)
    m_fw = CandidFirewallModel(dim=dim, n_options=8, n_heads=4, firewall=True, use_mem_attn=True, seed=13)
    torch.manual_seed(13)
    m_nofw = CandidFirewallModel(dim=dim, n_options=8, n_heads=4, firewall=False, use_mem_attn=True, seed=13)

    assert m_fw.verifier.ver_mem_attn is not None and m_fw.verifier.ver_mem_norm is not None
    assert m_nofw.verifier.ver_mem_attn is not None and m_nofw.verifier.ver_mem_norm is not None
    assert [n for n, _ in m_fw.named_parameters()] == [n for n, _ in m_nofw.named_parameters()]
    for (_, p1), (_, p2) in zip(m_fw.named_parameters(), m_nofw.named_parameters()):
        assert torch.equal(p1, p2)

    torch.manual_seed(5)
    base_pooled = torch.randn(4, dim)
    base_mem = torch.randn(4, 16, dim)
    gold_idx = torch.tensor([0, 2, 5, 8], dtype=torch.long)

    p_fw = base_pooled.clone().requires_grad_(True)
    mem_fw = base_mem.clone().requires_grad_(True)
    out_fw = m_fw(p_fw, mem_fw)

    p_nofw = base_pooled.clone().requires_grad_(True)
    mem_nofw = base_mem.clone().requires_grad_(True)
    out_nofw = m_nofw(p_nofw, mem_nofw)

    # Identical forward structure & outputs before backward
    assert torch.allclose(out_fw.verifier_logits, out_nofw.verifier_logits, atol=1e-6)

    # Backward with firewall=True: zero proposer/pooled/memory grads, non-zero ver_mem_attn grads
    verifier_loss(out_fw.verifier_logits, gold_idx)["loss"].backward()
    for name, p in m_fw.proposer.named_parameters():
        assert p.grad is None or torch.all(p.grad == 0), f"Firewall leaked into proposer.{name}"
    assert p_fw.grad is None or torch.all(p_fw.grad == 0)
    assert mem_fw.grad is None or torch.all(mem_fw.grad == 0)
    mem_attn_max_fw = max(
        p.grad.abs().max().item()
        for p in m_fw.verifier.ver_mem_attn.parameters()
        if p.grad is not None
    )
    assert mem_attn_max_fw > 0.0

    # Backward with firewall=False: non-zero proposer AND memory grads
    verifier_loss(out_nofw.verifier_logits, gold_idx)["loss"].backward()
    prop_max_nofw = max(
        p.grad.abs().max().item()
        for p in m_nofw.proposer.parameters()
        if p.grad is not None
    )
    assert prop_max_nofw > 0.0
    assert p_nofw.grad is not None and p_nofw.grad.abs().max().item() > 0.0
    assert mem_nofw.grad is not None and mem_nofw.grad.abs().max().item() > 0.0

    # Direct CrossCandidateVerifier(..., use_mem_attn=True) test with explicit candidate_reprs & token_memory
    v_fw = CrossCandidateVerifier(dim=dim, n_heads=4, firewall=True, use_mem_attn=True, seed=21)
    v_nofw = CrossCandidateVerifier(dim=dim, n_heads=4, firewall=False, use_mem_attn=True, seed=21)
    cands_1 = torch.randn(3, 4, dim, requires_grad=True)
    ctx_1 = torch.randn(3, dim, requires_grad=True)
    tmem_1 = torch.randn(3, 8, dim, requires_grad=True)
    cands_2 = cands_1.detach().clone().requires_grad_(True)
    ctx_2 = ctx_1.detach().clone().requires_grad_(True)
    tmem_2 = tmem_1.detach().clone().requires_grad_(True)
    z1 = v_fw(cands_1, ctx_1, token_memory=tmem_1)
    z2 = v_nofw(cands_2, ctx_2, token_memory=tmem_2)
    assert torch.allclose(z1, z2, atol=1e-6)
    z1.sum().backward()
    z2.sum().backward()
    assert cands_1.grad is None and ctx_1.grad is None and tmem_1.grad is None
    assert cands_2.grad is not None and cands_2.grad.abs().max().item() > 0.0
    assert tmem_2.grad is not None and tmem_2.grad.abs().max().item() > 0.0

    # InfoNCE gold-collision guard: zero collisions across 256 rows x 64 negatives
    gen = torch.Generator().manual_seed(77)
    bg_ids = torch.randint(0, 120, (256,), generator=gen)
    neg_idx = _sample_non_gold_negatives(bg_ids, vocab_size=120, n_neg=64, generator=gen)
    assert neg_idx is not None and neg_idx.shape == (256, 64)
    assert not bool((neg_idx == bg_ids.unsqueeze(1)).any())
    assert int(neg_idx.min()) >= 0 and int(neg_idx.max()) < 120


def test_binary_sst2_constant_k2_donor_replacement_and_force_cli():
    """Binary K=2 miss injection preserves exact K=2 on 100% of rows + CLI force flags."""
    rows = [
        {
            "sid": f"sst2-eval-{i}",
            "input": f"this clever cinema piece number {i} offers crisp direction",
            "gold": "positive" if (i % 2 == 0) else "negative",
            "options": ["negative", "positive"],
        }
        for i in range(200)
    ]
    plan = build_open_set_plan(rows, miss_rate=0.25, seed=0)
    assert plan["mode"] == "constant_k_donor_replacement"
    assert plan["drop_cols"] == {}
    assert plan["n_miss"] == 50
    assert plan["miss_rate_actual"] == pytest.approx(0.25)
    assert len(plan["replace_texts"]) == 50

    for idx, r in enumerate(rows):
        opts = list(r["options"])
        if idx in plan["replace_texts"]:
            g_col = 1 if r["gold"] == "positive" else 0
            rep = plan["replace_texts"][idx]
            assert rep.strip().lower() not in {"negative", "positive"}
            opts[g_col] = rep
            assert r["gold"] not in opts
            assert not bool(plan["hits"][idx])
        else:
            assert bool(plan["hits"][idx])
        # Every single row (hit and miss) retains exact cardinality K=2
        assert len(opts) == 2 and len(set(opts)) == 2

    # Verify CLI --force-cells and --force-families parsing and matching
    ns = stage3a_parse_args(
        [
            "--outdir",
            "/tmp/stage3a_test",
            "--force-cells",
            "gsm8k:candid_firewall:0,arc_challenge:wo_stop_grad:2",
            "--force-families",
            "sst2",
        ]
    )
    f_cells, f_fams = _parse_force_specs(ns.force_cells, ns.force_families)
    assert _should_force_cell("gsm8k", "candid_firewall", 0, overwrite=False, force_cells=f_cells, force_families=f_fams) is True
    assert _should_force_cell("gsm8k", "candid_firewall", 1, overwrite=False, force_cells=f_cells, force_families=f_fams) is False
    assert _should_force_cell("sst2", "wo_stop_grad", 2, overwrite=False, force_cells=f_cells, force_families=f_fams) is True
    assert _should_force_cell("hellaswag", "candid_firewall", 0, overwrite=False, force_cells=f_cells, force_families=f_fams) is False

    # Verify evaluate_open_set_suite emits both os_ltt_1d_bonf5 and os_ltt_1d_fst5 identically
    rng = np.random.default_rng(19)

    def _mk_split(n: int) -> dict[str, np.ndarray]:
        hits = rng.random(n) >= 0.25
        logits = rng.normal(size=(n, 3))
        gold = np.where(hits, rng.integers(0, 2, size=n), 2)
        embs = rng.normal(size=(n, 2, 8))
        ctx = rng.normal(size=(n, 8))
        valid_mask = np.ones((n, 2), dtype=bool)
        return {"logits": logits, "gold": gold, "hits": hits, "embs": embs, "ctx": ctx, "valid_mask": valid_mask}

    os_res = evaluate_open_set_suite(
        _mk_split(80),
        _mk_split(80),
        _mk_split(80),
        variant="candid_firewall",
        seed=0,
        miss_mode=plan["mode"],
    )
    assert os_res["miss_injection_mode"] == "constant_k_donor_replacement"
    a10 = os_res["by_alpha"]["alpha_0.10"]
    assert "os_ltt_1d_bonf5" in a10 and "os_ltt_1d_fst5" in a10
    assert a10["os_ltt_1d_bonf5"] == a10["os_ltt_1d_fst5"]
    assert a10["os_ltt_1d_bonf5"]["delta_eff"] == pytest.approx(0.02)
    assert a10["os_ltt_2d_bonf25"]["delta_eff"] == pytest.approx(0.004)


def test_open_set_ltt_bonf5_and_bonf25_exact_delta_eff():
    """OS-LTT-1D (Bonf-5) uses delta/5=0.02 (n_min=38) and 2D (Bonf-25) uses delta/25=0.004 (n_min=53)."""
    rng = np.random.default_rng(314)
    n = 500
    dm = rng.uniform(0.3, 0.99, n)
    dp = rng.uniform(0.3, 0.99, n)
    cm = rng.uniform(0.3, 0.99, n)
    cp = rng.uniform(0.3, 0.99, n)
    cc = np.where((cm * cp) > 0.5, rng.random(n) < 0.99, rng.random(n) < 0.5)

    ltt1 = OpenSetLTTController(alpha=0.10, delta=0.10, mode="1d")
    ltt1.fit(dm, dp, cm, cp, cc)
    assert ltt1.delta_eff_ == pytest.approx(0.02)
    assert OpenSetLTTController.min_n_zero_error(0.10, ltt1.delta_eff_) == 38
    assert ltt1.vacuous_ is False

    ltt2 = OpenSetLTTController(alpha=0.10, delta=0.10, mode="2d")
    ltt2.fit(dm, dp, cm, cp, cc)
    assert ltt2.delta_eff_ == pytest.approx(0.004)
    assert OpenSetLTTController.min_n_zero_error(0.10, ltt2.delta_eff_) == 53
    assert ltt2.vacuous_ is False


def test_stage3b_equivalence_class_dedup_prevents_consensus_inversion():
    """Identical K=8 candidates MUST aggregate probability mass, never dilute to 1/8."""
    # Unanimous 8/8 consensus on "42" vs. completely split 8-way disagreement
    unanimous_scores = np.zeros(8, dtype=np.float64)
    p_dedup_u, max_rp_u, flags_u = aggregate_equivalence_class_probs(
        ["42"] * 8,
        unanimous_scores,
        null_logit=-4.0,
        flags=[True] * 8,
    )
    assert max_rp_u == pytest.approx(1.0, abs=1e-9)
    assert float(p_dedup_u[0] / (1.0 - p_dedup_u[8])) == pytest.approx(1.0, abs=1e-9)
    assert flags_u[0] is True
    assert np.allclose(p_dedup_u[1:8], 0.0, atol=1e-12)

    split_scores = np.array([0.8, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    p_dedup_s, max_rp_s, flags_s = aggregate_equivalence_class_probs(
        [str(i) for i in range(8)],
        split_scores,
        null_logit=-1.0,
        flags=[i == 0 for i in range(8)],
    )
    assert max_rp_s < 0.30
    assert flags_s[0] is True
    # Unanimous consensus strictly exceeds split disagreement (no consensus-probability inversion!)
    assert max_rp_u > max_rp_s + 0.70

    # End-to-end Stage 3b suite on synthetic consensus-correlated rollouts (no GenRM logits)
    rng = np.random.default_rng(2026)

    def _mk_records(n: int) -> list[dict]:
        rows: list[dict] = []
        for idx in range(n):
            high_consensus = idx % 5 != 0  # 80% high consensus (usually correct), 20% split (usually wrong)
            if high_consensus:
                correct = rng.random() < 0.94
                ext = ["42"] * 7 + (["42"] if rng.random() < 0.7 else ["41"])
                cflags = [correct if e == "42" else False for e in ext]
                logps = [-0.20 + float(rng.normal(0.0, 0.03)) for _ in range(8)]
            else:
                correct = rng.random() < 0.15
                ext = [f"v{j}" for j in range(8)]
                cflags = [correct if j == 0 else False for j in range(8)]
                logps = [-1.40 + float(rng.normal(0.0, 0.25)) for _ in range(8)]
            rows.append(
                {
                    "sid": f"syn-{idx}",
                    "raw_candidates": [f"answer {e}" for e in ext],
                    "extracted": ext,
                    "correct_flags": cflags,
                    "mean_log_conf": logps,
                    "hit_at_8": any(cflags),
                }
            )
        return rows

    suite = run_open_set_calibration_suite(
        _mk_records(120),
        _mk_records(120),
        _mk_records(240),
        use_sem_flags=False,
        seed=0,
    )
    assert set(suite.keys()) == {"calibration_metrics", "by_alpha"}
    cm = suite["calibration_metrics"]
    assert cm["baseline_maxprob_correct_corr"] > 0.30
    assert cm["fused_score_correct_corr"] > 0.30
    assert cm["top1_ece"] < 0.15
    assert cm["top1_brier"] < 0.25
    assert suite["by_alpha"]["alpha_0.10"]["os_crc_1d_full"]["marginal_selective_risk"] <= 0.15


def test_stage3b_r_geo_and_ver_probs_permutation_invariance():
    """Stage 3b r_geo and ver_probs MUST be strictly permutation-invariant across slot orderings."""
    exts_block = ["alpha answer"] * 4 + ["beta reply"] * 4
    exts_interleaved = ["alpha answer", "beta reply"] * 4
    exts_reversed = ["beta reply"] * 4 + ["alpha answer"] * 4

    confs_block = [-0.15, -0.25, -0.20, -0.18, -0.15, -0.25, -0.20, -0.18]
    confs_interleaved = [-0.15, -0.15, -0.25, -0.25, -0.20, -0.20, -0.18, -0.18]
    confs_reversed = [-0.15, -0.25, -0.20, -0.18, -0.15, -0.25, -0.20, -0.18]

    flags_block = [True] * 4 + [False] * 4
    flags_interleaved = [True, False] * 4
    flags_reversed = [False] * 4 + [True] * 4

    p1, emb1, rg1, b1, cf1 = extract_stage3b_query_features(exts_block, confs_block, flags_block)
    p2, emb2, rg2, b2, cf2 = extract_stage3b_query_features(exts_interleaved, confs_interleaved, flags_interleaved)
    p3, emb3, rg3, b3, cf3 = extract_stage3b_query_features(exts_reversed, confs_reversed, flags_reversed)

    assert np.allclose(p1, p2, atol=1e-12)
    assert np.allclose(p1, p3, atol=1e-12)
    assert rg1 == pytest.approx(rg2, abs=1e-12)
    assert rg1 == pytest.approx(rg3, abs=1e-12)
    assert b1 == pytest.approx(b2, abs=1e-12)
    assert b1 == pytest.approx(b3, abs=1e-12)
    assert cf1 == cf2 == cf3
    # Distinct 4-vs-4 answers MUST yield strictly < 1.0 aligned centroid norm (never misaligned 1.0)
    assert 0.0 < rg1 < 0.999

    # Multiset U_epi is also permutation-invariant via eigenvalue invariance of cosine PSD kernel
    f1 = matchability_features(p1[None, :], emb1[None, :, :])[0]
    f2 = matchability_features(p2[None, :], emb2[None, :, :])[0]
    assert f1[0] == pytest.approx(f2[0], abs=1e-12)
    assert f1[1] == pytest.approx(f2[1], abs=1e-12)
    assert f1[2] == pytest.approx(f2[2], abs=1e-12)


def test_stage3b_strict_unit_interval_clamp_and_symmetric_unanimous_resolution():
    """Verify 0 <= score <= 1 strictly (no lam_mp=1.0 overflow) and unanimous mean_log_conf resolution."""
    # Unanimous 8/8 slots with identical floating scores must never exceed 1.0
    for val in (-0.123456789, -0.333333333, 0.0, -2.718281828):
        scores = np.full(8, val, dtype=np.float64)
        p_u, max_rp, _ = aggregate_equivalence_class_probs(["42"] * 8, scores, -1.5, [True] * 8)
        assert 0.0 <= max_rp <= 1.0
        assert max_rp == 1.0
        assert float(np.max(p_u)) <= 1.0

    # Symmetric 1D confidence baseline preserves mean_log_conf resolution on unanimous 8/8 queries
    _, _, _, s_high, _ = extract_stage3b_query_features(["42"] * 8, [-0.04] * 8, [True] * 8)
    _, _, _, s_low, _ = extract_stage3b_query_features(["42"] * 8, [-1.35] * 8, [False] * 8)
    assert 0.0 <= s_low < s_high <= 1.0
    assert (s_high - s_low) > 0.50

    # End-to-end check: when all calibration errors sit at score 1.0 -> lam_mp == 1.0 -> 0 eval answers
    def _mk_all_wrong(n: int) -> list[dict]:
        return [
            {
                "sid": f"w-{i}",
                "raw_candidates": ["wrong"] * 8,
                "extracted": ["wrong"] * 8,
                "correct_flags": [False] * 8,
                "mean_log_conf": [0.0] * 8,
                "hit_at_8": False,
            }
            for i in range(n)
        ]

    res = run_open_set_calibration_suite(_mk_all_wrong(40), _mk_all_wrong(40), _mk_all_wrong(40), seed=0)
    mp10 = res["by_alpha"]["alpha_0.10"]["baseline_1d_maxprob"]
    assert res["calibration_metrics"]["max_baseline_score_eval"] <= 1.0
    assert mp10["lambda_hat"] == pytest.approx(1.0, abs=1e-9)
    assert mp10["answer_rate"] == 0.0
