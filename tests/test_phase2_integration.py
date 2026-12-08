"""End-to-end offline integration tests for CANDID Phase 2 v2.1.

Covers:
  1. ``experiments/phase2/prompts.py`` answer extraction (gsm8k, sst2, cruxeval,
     humaneval, mbpp, majority_vote_index) and exact/sandbox verification.
  2. ``experiments/phase2/stage3_nli_and_calibration.py:run_open_set_calibration_suite``
     on synthetic multi-family dev/cal/eval rollouts (OS-CRC-1D marginal risk control,
     OS-LTT-1D/2D conditional risk certification, Closed-CP failure on open-set misses,
     paired bootstrap answer-rate gain vs 1D MaxProb, and ABSTAIN_MISS/AMBIG confusion).
  3. ``experiments/phase2/aggregate_results.py`` on temporary synthetic results/phase2
     trees (PASS, PENDING, PARTIAL, and KILLED kill gates; Holm-Bonferroni FWER table;
     deterministic CSV/MD tables; generate_figures.py schema parity; SHA-256 manifest;
     and automatic Stage 3 JSONL calibration replay).
  4. ``experiments/phase2/manifest_utils.py`` (atomic_write_json, write_stage_manifest,
     sha256_file, WallClockGuard).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from candid.stats import holm_bonferroni
from experiments.phase2.aggregate_results import aggregate_phase2_results
from experiments.phase2.config import ALL_FAMILIES, BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED
from experiments.phase2.generate_figures import generate_all_figures
from experiments.phase2.manifest_utils import (
    WallClockGuard,
    atomic_write_json,
    sha256_file,
    write_stage_manifest,
)
from experiments.phase2.prompts import (
    build_user_prompt,
    extract_candidate_answer,
    extract_cruxeval_answer,
    extract_gsm8k_answer,
    extract_python_code,
    extract_sst2_answer,
    majority_vote_index,
    verify_candidate_exact,
)
from experiments.phase2.stage3_nli_and_calibration import run_open_set_calibration_suite


# ------------------------------------------------------------------ 1. prompts.py
def test_prompts_extraction_and_majority_vote():
    # GSM8K extraction: #### format, currency/commas, boxed, and fallback number
    assert extract_gsm8k_answer("Step 1: 600 + 634 = 1234.\n#### $1,234") == "1234"
    assert extract_gsm8k_answer("Therefore #### -42.5") == "-42.5"
    assert extract_gsm8k_answer("Final result is \\boxed{99}.") == "99"
    assert extract_gsm8k_answer("She ends up with 17 apples total.") == "17"

    # SST-2 extraction
    assert extract_sst2_answer("Positive.") == "positive"
    assert extract_sst2_answer("This review is clearly negative") == "negative"
    assert extract_sst2_answer("Pos!") == "positive"
    assert extract_sst2_answer("Neg, not good") == "negative"

    # CRUXEval extraction: tagged [ANSWER] and fenced fallback
    assert extract_cruxeval_answer("Reasoning...\n[ANSWER]'abc'[/ANSWER]") == "'abc'"
    assert extract_cruxeval_answer("```python\nOutput: [1, 2, 3]\n```") == "[1, 2, 3]"

    # HumanEval / Python code extraction
    code_md = "Here is the solution:\n```python\ndef inc(x):\n    return x + 1\n```\nDone."
    assert extract_python_code(code_md).strip() == "def inc(x):\n    return x + 1"
    assert extract_candidate_answer("gsm8k", "#### 42") == "42"
    assert extract_candidate_answer("sst2", "Positive") == "positive"
    assert extract_candidate_answer("cruxeval", "[ANSWER]True[/ANSWER]") == "True"
    assert "return x + 1" in extract_candidate_answer("humaneval", code_md)
    assert extract_candidate_answer("arc_challenge", "Photosynthesis\nExtra explanation") == "Photosynthesis"

    # Prompt builders cover all 6 families + mbpp
    assert "positive" in build_user_prompt("sst2", {"input": "Great film!"})
    assert "A." in build_user_prompt(
        "arc_challenge", {"input": "Q?", "options": ["opt1", "opt2"]}, closed_options=True
    )
    assert "A." not in build_user_prompt("arc_challenge", {"input": "Q?", "options": ["opt1"]}, closed_options=False)
    assert "B." in build_user_prompt(
        "hellaswag", {"input": "Ctx", "options": ["c1", "c2"]}, closed_options=True
    )
    assert "#### <number>" in build_user_prompt("gsm8k", {"input": "2+2?"})
    assert "[ANSWER]" in build_user_prompt("cruxeval", {"code": "def f(x): return x", "call_input": "1"})
    assert "def foo" in build_user_prompt("humaneval", {"input": "def foo(x):\n"})
    assert "assert foo(1)" in build_user_prompt("mbpp", {"text": "Add 1", "test_list": ["assert foo(1) == 2"]})
    with pytest.raises(ValueError, match="Unknown family"):
        build_user_prompt("unknown_fam", {})

    # Majority vote: clear winner, tie broken by earliest index, empty strings don't coalesce
    assert majority_vote_index(["10", "42", "42", "7"]) == 1
    assert majority_vote_index(["7", "42", "42", "7"]) == 0
    assert majority_vote_index(["", "", "5", "5"]) == 2


def test_verify_candidate_exact_across_families():
    # GSM8K
    ok, ext = verify_candidate_exact("gsm8k", {"gold": "1200"}, "Work...\n#### $1,200")
    assert ok is True and ext == "1200"
    ok_bad, _ = verify_candidate_exact("gsm8k", {"gold": "1200"}, "#### 1199")
    assert ok_bad is False

    # SST-2
    ok, ext = verify_candidate_exact("sst2", {"gold": "positive"}, "Positive!")
    assert ok is True and ext == "positive"
    ok_bad, _ = verify_candidate_exact("sst2", {"gold": "positive"}, "negative")
    assert ok_bad is False

    # CRUXEval (Python literal quote & spacing normalization via ast.literal_eval)
    ok, _ = verify_candidate_exact("cruxeval", {"gold": '"hello"'}, "[ANSWER]'hello'[/ANSWER]")
    assert ok is True
    ok_list, _ = verify_candidate_exact("cruxeval", {"gold": "[1, 2, 3]"}, "[ANSWER][1,2,3][/ANSWER]")
    assert ok_list is True
    ok_wrong, _ = verify_candidate_exact("cruxeval", {"gold": "[1, 2, 3]"}, "[ANSWER][1, 2][/ANSWER]")
    assert ok_wrong is False

    # HumanEval sandbox execution
    he_row = {
        "input": "def double(n: int) -> int:\n",
        "test": "def check(fn):\n    assert fn(3) == 6\n    assert fn(-2) == -4\n",
        "entry_point": "double",
    }
    ok_he, _ = verify_candidate_exact("humaneval", he_row, "```python\n    return n * 2\n```")
    assert ok_he is True
    bad_he, _ = verify_candidate_exact("humaneval", he_row, "```python\n    return n + 2\n```")
    assert bad_he is False

    # MBPP sandbox execution
    mbpp_row = {"test_list": ["assert sq(4) == 16", "assert sq(-3) == 9"], "test_setup_code": ""}
    ok_mbpp, _ = verify_candidate_exact("mbpp", mbpp_row, "def sq(x):\n    return x * x\n")
    assert ok_mbpp is True
    bad_mbpp, _ = verify_candidate_exact("mbpp", mbpp_row, "def sq(x):\n    return x * 2\n")
    assert bad_mbpp is False


# ------------------------------------------------------------------ 2. stage3_nli_and_calibration.py
def _make_synthetic_rollouts(
    n: int,
    *,
    family: str,
    miss_rate: float = 0.38,
    seed: int = 0,
    use_sem_flags: bool = False,
) -> List[Dict[str, Any]]:
    """Generate realistic K=8 open-set rollouts with clear hit/miss & ambiguity structure.

    - Misses (prob = miss_rate): K=8 distinct wrong candidates where one spurious wrong
      candidate still has a moderately peaked raw logit (making 1D MaxProb & Closed-CP
      overconfident on misses, while low consensus + negative max logit raise p_null
      and U_epi for MatchabilityEstimator + OS-CRC-1D).
    - Ambiguous hits (~20% of hits): gold is present but split against a strong rival.
    - Clean hits (~80% of hits): 5-7/8 consensus on gold with high GenRM logits.
    """
    rng = np.random.default_rng(seed)
    K = 8
    recs: List[Dict[str, Any]] = []
    for i in range(n):
        is_miss = bool(rng.random() < miss_rate)
        gold = f"gold_{family}_{i}"
        if is_miss:
            extracted = [f"miss_{family}_{i}_cand_{k}" for k in range(K)]
            flags = [False] * K
            # One spurious candidate has higher raw logit than the other 7 -> high MaxProb
            # over real candidates, yet low absolute logit & zero consensus -> high p_null!
            genrm_logits = [-2.2 + float(rng.normal(0.0, 0.2)) for _ in range(K)]
            genrm_logits[0] = 1.6 + float(rng.normal(0.0, 0.25))
            confs = [-1.4 + float(rng.normal(0.0, 0.15)) for _ in range(K)]
            confs[0] = -0.35 + float(rng.normal(0.0, 0.1))
        elif rng.random() < 0.22:
            # Ambiguous hit: split between gold and a rival distractor
            rival = f"rival_{family}_{i}"
            extracted = [gold, gold, gold, rival, rival, rival, f"alt1_{i}", f"alt2_{i}"]
            flags = [True, True, True, False, False, False, False, False]
            # Sometimes rival edges out gold on logit
            rival_wins = bool(rng.random() < 0.45)
            base_g = 0.8 if not rival_wins else 0.4
            base_r = 0.4 if not rival_wins else 0.9
            genrm_logits = [
                base_g + float(rng.normal(0.0, 0.15)) if k < 3
                else (base_r + float(rng.normal(0.0, 0.15)) if k < 6 else -1.8)
                for k in range(K)
            ]
            confs = [-0.6 + float(rng.normal(0.0, 0.1)) for _ in range(K)]
        else:
            # Clean high-consensus hit with a clear top-scoring verified candidate
            n_agree = int(rng.integers(5, 8))
            extracted = [gold] * n_agree + [f"noise_{i}_{k}" for k in range(K - n_agree)]
            flags = [True] * n_agree + [False] * (K - n_agree)
            genrm_logits = [
                4.2 + float(rng.normal(0.0, 0.2)) if k == 0
                else (0.6 + float(rng.normal(0.0, 0.2)) if k < n_agree else -2.5 + float(rng.normal(0.0, 0.2)))
                for k in range(K)
            ]
            confs = [
                -0.08 + float(rng.normal(0.0, 0.03)) if k == 0
                else (-0.25 + float(rng.normal(0.0, 0.05)) if k < n_agree else -1.5)
                for k in range(K)
            ]

        rec: Dict[str, Any] = {
            "sid": f"{family}_{i}",
            "family": family,
            "gold": gold,
            "raw_candidates": list(extracted),
            "extracted": extracted,
            "correct_flags": [False] * K if use_sem_flags else flags,
            "mean_log_conf": [round(c, 4) for c in confs],
            "genrm_logits": [round(g, 4) for g in genrm_logits],
            "hit_at_8": bool(any(flags)),
            "hit_at_1_conf": bool(flags[int(np.argmax(confs))]),
            "hit_at_1_maj": bool(flags[majority_vote_index(extracted)]),
            "hit_at_1_genrm": bool(flags[int(np.argmax(genrm_logits))]),
            "unique_extracted": len(set(extracted)),
        }
        if use_sem_flags:
            rec["sem_correct_flags"] = flags
        recs.append(rec)
    return recs


def test_run_open_set_calibration_suite_end_to_end_multi_family():
    # Family 1: exact-verified simulation family (gsm8k) with M ~ 0.62 < 1 - alpha (0.90)
    dev_g = _make_synthetic_rollouts(250, family="gsm8k", miss_rate=0.38, seed=101)
    cal_g = _make_synthetic_rollouts(350, family="gsm8k", miss_rate=0.38, seed=102)
    eval_g = _make_synthetic_rollouts(400, family="gsm8k", miss_rate=0.38, seed=103)

    res_g = run_open_set_calibration_suite(dev_g, cal_g, eval_g, use_sem_flags=False, seed=0)
    assert set(res_g.keys()) == {"calibration_metrics", "by_alpha"}
    assert set(res_g["by_alpha"].keys()) == {"alpha_0.05", "alpha_0.10", "alpha_0.20"}
    assert 0.0 <= res_g["calibration_metrics"]["top1_ece"] <= 1.0
    assert 0.0 <= res_g["calibration_metrics"]["top1_brier"] <= 1.0

    a10 = res_g["by_alpha"]["alpha_0.10"]
    os_crc = a10["os_crc_1d_full"]
    closed_cp = a10["legacy_closed_split_cp"]
    maxprob = a10["baseline_1d_maxprob"]
    boot_gain = a10["answer_rate_gain_vs_maxprob_bootstrap"]
    ltt1 = a10["os_ltt_1d_fst5"]
    ltt2 = a10["os_ltt_2d_bonf25"]

    # 1. OS-CRC-1D controls marginal selective risk near/below alpha=0.10 even when M=0.62 < 0.90
    assert os_crc["proposal_recall"] < 0.75
    assert os_crc["marginal_selective_risk_ci95"][0] <= 0.10
    assert os_crc["marginal_selective_risk"] <= 0.13
    assert os_crc["miss_detection_auroc"] >= 0.85

    # 2. Legacy Closed Split-CP fails dramatically under open-set misses
    assert closed_cp["marginal_selective_risk"] > 0.20

    # 3. OS-CRC-1D achieves strictly higher answer rate than deduplicated 1D MaxProb baseline via bootstrap
    assert os_crc["answer_rate"] > maxprob["answer_rate"] + 0.05
    assert boot_gain["delta"] > 0.05
    assert boot_gain["p_value"] < 0.01
    assert boot_gain["n_resamples"] == BOOTSTRAP_RESAMPLES

    # 4. OS-LTT-1D and OS-LTT-2D certify non-vacuously on n_cal=350 with controlled conditional risk
    assert ltt1["vacuous"] is False
    assert ltt1["conditional_selective_risk_ci95"][0] <= 0.10
    assert ltt2["vacuous"] is False
    assert ltt2["conditional_selective_risk_ci95"][0] <= 0.10

    # 5. Attribution confusion matrix partitions all n_eval items cleanly and catches true misses
    conf = os_crc["abstain_attribution_confusion"]
    total_cells = sum(
        sum(row.values()) for row in conf.values()
    )
    assert total_cells == len(eval_g)
    assert conf["ABSTAIN_MISS"]["true_miss"] > conf["ANSWERED"]["true_miss"]

    # Family 2: semantic NLI family (arc_challenge with use_sem_flags=True)
    # Note correct_flags are all False while sem_correct_flags hold the true hits!
    dev_a = _make_synthetic_rollouts(200, family="arc_challenge", miss_rate=0.35, seed=201, use_sem_flags=True)
    cal_a = _make_synthetic_rollouts(300, family="arc_challenge", miss_rate=0.35, seed=202, use_sem_flags=True)
    eval_a = _make_synthetic_rollouts(300, family="arc_challenge", miss_rate=0.35, seed=203, use_sem_flags=True)

    res_a = run_open_set_calibration_suite(dev_a, cal_a, eval_a, use_sem_flags=True, seed=1)
    a10_a = res_a["by_alpha"]["alpha_0.10"]["os_crc_1d_full"]
    assert a10_a["proposal_recall"] > 0.50  # Proves sem_correct_flags were read!
    assert a10_a["marginal_selective_risk_ci95"][0] <= 0.10


# ------------------------------------------------------------------ 3. aggregate_results.py
def _write_jsonl(path: Path, recs: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


def test_aggregate_results_full_passing_synthetic_tree(tmp_path: Path):
    res_dir = tmp_path / "phase2"

    # --- Stage 0 (H1 PASS): smoke + closed + phrasetable with clear recall lift & preserved accuracy
    atomic_write_json(
        res_dir / "stage0" / "smoke" / "stage0_smoke_report.json",
        {"smoke_passed": True, "checks": {"venv_dream": {"gpu_name": "NVIDIA A100"}}},
    )
    n_h1 = 120
    k1_corr = [1] * 96 + [0] * 24  # 0.80
    fw_corr = [1] * 97 + [0] * 23  # 0.8083
    div_corr = [1] * 72 + [0] * 48  # 0.60 (Phase 1 diversity collapse)
    ctrl_hit = [1] * 60 + [0] * 60  # 0.50
    fw_hit = [1] * 102 + [0] * 18  # 0.85 (+0.35 recall lift!)

    atomic_write_json(
        res_dir / "stage0" / "firewall" / "closed_sst2_k1_baseline_s0.json",
        {
            "family": "sst2",
            "regime": "0-Closed",
            "variant": "k1_baseline",
            "seed": 0,
            "n_eval": n_h1,
            "accuracy": sum(k1_corr) / n_h1,
            "ece": 0.03,
            "brier": 0.14,
            "per_item_correct": k1_corr,
        },
    )
    atomic_write_json(
        res_dir / "stage0" / "firewall" / "closed_sst2_candid_firewall_s0.json",
        {
            "family": "sst2",
            "regime": "0-Closed",
            "variant": "candid_firewall",
            "seed": 0,
            "n_eval": n_h1,
            "accuracy": sum(fw_corr) / n_h1,
            "ece": 0.02,
            "brier": 0.12,
            "os_crc_1d": {"alpha_0.10": {"marginal_selective_risk": 0.08}},
            "per_item_correct": fw_corr,
        },
    )
    atomic_write_json(
        res_dir / "stage0" / "firewall" / "phrasetable_sst2_s0.json",
        {
            "family": "sst2",
            "regime": "0-PhraseTable",
            "seed": 0,
            "phrase_table_size": 512,
            "table_gold_coverage": 1.0,
            "variants": {
                "phase1_control": {
                    "K": 8,
                    "recall": sum(ctrl_hit) / n_h1,
                    "accuracy": 0.78,
                    "mean_unique_options": 1.2,
                    "per_item_hit": ctrl_hit,
                    "per_item_correct": [1] * 94 + [0] * 26,
                },
                "phase1_diverse": {
                    "K": 8,
                    "recall": 0.76,
                    "accuracy": sum(div_corr) / n_h1,
                    "mean_unique_options": 7.5,
                    "per_item_hit": [1] * 91 + [0] * 29,
                    "per_item_correct": div_corr,
                },
                "candid_firewall_k1": {
                    "K": 1,
                    "recall": 0.80,
                    "accuracy": sum(k1_corr) / n_h1,
                    "mean_unique_options": 1.0,
                    "per_item_hit": k1_corr,
                    "per_item_correct": k1_corr,
                },
                "candid_firewall_k8": {
                    "K": 8,
                    "recall": sum(fw_hit) / n_h1,
                    "accuracy": sum(fw_corr) / n_h1,
                    "mean_unique_options": 7.8,
                    "os_crc_1d_alpha_0.10": {"marginal_selective_risk": 0.075},
                    "per_item_hit": fw_hit,
                    "per_item_correct": fw_corr,
                },
            },
        },
    )

    # --- Stage 1 & Stage 1 vLLM (H2 PASS): latency parity (>=1.5x) + matched rollouts
    atomic_write_json(
        res_dir / "stage1" / "latency_parity_pytorch.json",
        {
            "gpu_name": "NVIDIA H100",
            "dream_fast_dllm_d5p4": {
                "tok64_T4": {"max_new_tokens": 64, "steps_per_block": 4, "bs1_bo8_p50_ms": 220.0, "bs1_bo8_p95_ms": 240.0, "bs32_p50_ms": 480.0, "bs32_per_query_bo8_ms": 120.0},
                "tok256_T8": {"max_new_tokens": 256, "steps_per_block": 8, "bs1_bo8_p50_ms": 950.0, "bs1_bo8_p95_ms": 1020.0, "bs32_p50_ms": 2200.0, "bs32_per_query_bo8_ms": 550.0},
            },
            "qwen25_pytorch_sdpa_ar": {
                "tok64": {"max_new_tokens": 64, "bs1_bo8_p50_ms": 620.0, "bs1_bo8_p95_ms": 680.0, "bs32_p50_ms": 1200.0, "bs32_per_query_bo8_ms": 300.0},
                "tok256": {"max_new_tokens": 256, "bs1_bo8_p50_ms": 2470.0, "bs1_bo8_p95_ms": 2600.0, "bs32_p50_ms": 4800.0, "bs32_per_query_bo8_ms": 1200.0},
            },
            "speedup_vs_pytorch_sdpa_ar": {
                "tok64_T4": {"bs1_speedup_vs_pytorch_ar": 2.818, "bs32_speedup_vs_pytorch_ar": 2.5},
                "tok256_T8": {"bs1_speedup_vs_pytorch_ar": 2.6, "bs32_speedup_vs_pytorch_ar": 2.182},
            },
        },
    )
    atomic_write_json(
        res_dir / "stage1_vllm" / "latency_ceiling_vllm.json",
        {
            "tok64": {"max_new_tokens": 64, "bs1_bo8_p50_ms": 190.0, "bs1_bo8_p95_ms": 210.0, "bs32_total_p50_ms": 380.0, "bs32_per_query_bo8_ms": 95.0},
            "tok256": {"max_new_tokens": 256, "bs1_bo8_p50_ms": 740.0, "bs1_bo8_p95_ms": 790.0, "bs32_total_p50_ms": 1520.0, "bs32_per_query_bo8_ms": 380.0},
        },
    )
    dream_recs, qwen_recs = [], []
    for i in range(100):
        d_r8 = i < 82
        q_r8 = i < 84
        q_p1 = i < 55
        dream_recs.append(
            {
                "sid": f"gsm_{i}",
                "family": "gsm8k",
                "hit_at_8": d_r8,
                "hit_at_1_conf": i < 65,
                "hit_at_1_maj": i < 72,
                "unique_extracted": 4,
                "wall_ms": 940.0,
            }
        )
        qwen_recs.append(
            {
                "sid": f"gsm_{i}",
                "family": "gsm8k",
                "hit_at_8": q_r8,
                "hit_at_1_k0": q_p1,
                "hit_at_1_conf": i < 66,
                "hit_at_1_maj": i < 74,
                "unique_extracted": 3,
            }
        )
    _write_jsonl(res_dir / "stage1" / "dream_base_gsm8k_eval_T8_d5p4_s0.jsonl", dream_recs)
    _write_jsonl(res_dir / "stage1_vllm" / "qwen25_vllm_gsm8k_eval_s0.jsonl", qwen_recs)

    # --- Stage 2 (H3 PASS): DQO RL + OOF GenRM beating majority vote
    atomic_write_json(
        res_dir / "stage2" / "stage2_dqo_reward_masked_dqo_s0_summary.json",
        {
            "variant": "reward_masked_dqo",
            "seed": 0,
            "steps_completed": 160,
            "pool_meta": {"gsm8k_train_fit": 5973, "mbpp_rl": 750, "cruxeval_train_fit": 260, "humaneval_rl_rows": 0},
            "mean_R@8_first20": 0.65,
            "mean_R@8_last20": 0.78,
            "mean_pass1_first20": 0.35,
            "mean_pass1_last20": 0.44,
            "mean_entropy_last20": 0.42,
            "entropy_collapsed": False,
            "peak_vram_gb": 31.4,
            "lora_dir": "lora_reward_masked_dqo_s0",
        },
    )
    atomic_write_json(
        res_dir / "stage2" / "stage2_oof_genrm_s0_summary.json",
        {
            "seed": 0,
            "n_oof_prompts": 490,
            "natural_oof_miss_rate": 0.275,
            "n_balanced_genrm_pairs": 1800,
            "genrm_k8_batch_p50_ms": 62.5,
            "genrm_lora_dir": "genrm_lora_s0",
            "eval_scores": {
                "gsm8k_eval.jsonl": {
                    "n": 100,
                    "top1_genrm": 0.82,
                    "top1_maj": 0.64,
                    "top1_conf": 0.58,
                    "delta_genrm_vs_maj": 0.18,
                }
            },
        },
    )
    genrm_scored = [
        {
            "sid": f"g_{i}",
            "family": "gsm8k",
            "hit_at_1_genrm": i < 82,
            "hit_at_1_maj": i < 64,
            "hit_at_1_conf": i < 58,
        }
        for i in range(100)
    ]
    _write_jsonl(res_dir / "stage2" / "genrm_scored_gsm8k_eval.jsonl", genrm_scored)

    # --- Stage 3 (H4 PASS): all 6 families calibrated (5 pre-computed + 1 replayed from JSONL)
    atomic_write_json(
        res_dir / "stage3" / "stage3_nli_summary.json",
        {"nli_results": {"arc_eval.jsonl": {"family": "arc_challenge", "n": 300, "R@8_sem": 0.74}}},
    )
    for idx, fam in enumerate(ALL_FAMILIES):
        use_sem = fam in ("arc_challenge", "hellaswag")
        dev_r = _make_synthetic_rollouts(180, family=fam, miss_rate=0.36, seed=300 + idx * 10, use_sem_flags=use_sem)
        cal_r = _make_synthetic_rollouts(240, family=fam, miss_rate=0.36, seed=301 + idx * 10, use_sem_flags=use_sem)
        ev_r = _make_synthetic_rollouts(240, family=fam, miss_rate=0.36, seed=302 + idx * 10, use_sem_flags=use_sem)
        if fam == "humaneval":
            # Verify automatic deterministic JSONL replay inside aggregate_results.py!
            _write_jsonl(res_dir / "stage3" / f"{fam}_dev.jsonl", dev_r)
            _write_jsonl(res_dir / "stage3" / f"{fam}_cal.jsonl", cal_r)
            _write_jsonl(res_dir / "stage3" / f"{fam}_eval.jsonl", ev_r)
        else:
            suite = run_open_set_calibration_suite(dev_r, cal_r, ev_r, use_sem_flags=use_sem, seed=idx)
            atomic_write_json(res_dir / "stage3" / f"calibration_{fam}.json", suite)

    # Run aggregation
    rep = aggregate_phase2_results(
        res_dir,
        bootstrap_resamples=BOOTSTRAP_RESAMPLES,
        bootstrap_seed=BOOTSTRAP_SEED,
        alpha_fwer=0.05,
    )

    # 1. Verify final report JSON & generate_figures.py schema parity
    report_path = res_dir / "phase2_final_report.json"
    assert report_path.is_file()
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == "candid_phase2_final_report_v1"
    assert set(loaded["calibration_by_family"].keys()) == set(ALL_FAMILIES)
    for fam in ALL_FAMILIES:
        entry = loaded["calibration_by_family"][fam]
        assert "marginal_selective_risk" in entry["os_crc_1d_alpha_0.10"]
        assert "answer_rate" in entry["os_crc_1d_alpha_0.10"]
        assert "marginal_selective_risk" in entry["legacy_closed_split_cp_alpha_0.10"]
        assert "answer_rate" in entry["baseline_1d_maxprob_alpha_0.10"]

    # 2. Verify all 4 kill gates PASS and Holm-Bonferroni matches candid.stats.holm_bonferroni
    for h in ("H1", "H2", "H3", "H4"):
        assert rep["hypotheses"][h]["status"] == "PASS", f"{h} failed: {rep['hypotheses'][h]}"
        assert rep["holm_bonferroni_fwer"][h]["reject_null"] is True
    raw_ps = {h: rep["holm_bonferroni_fwer"][h]["raw_p"] for h in ("H1", "H2", "H3", "H4")}
    expected_holm = holm_bonferroni(raw_ps, alpha_fwer=0.05)
    for h in ("H1", "H2", "H3", "H4"):
        assert rep["holm_bonferroni_fwer"][h]["adjusted_p"] == pytest.approx(expected_holm[h]["adjusted_p"])
        assert rep["holm_bonferroni_fwer"][h]["holm_threshold"] == pytest.approx(expected_holm[h]["holm_threshold"])

    # 3. Verify all CSV & Markdown tables exist and are deterministic on re-run
    tables_dir = res_dir / "tables"
    expected_stems = [
        "hypothesis_adjudication",
        "stage0_h1_firewall",
        "stage1_h2_latency_parity",
        "stage1_h2_rollouts",
        "stage2_h3_dqo_genrm",
        "stage3a_firewall_matrix",
        "stage3a_open_set_calibration",
        "stage3_h4_calibration",
    ]
    before_contents = {}
    for stem in expected_stems:
        csv_p = tables_dir / f"{stem}.csv"
        md_p = tables_dir / f"{stem}.md"
        assert csv_p.is_file() and md_p.is_file()
        before_contents[csv_p.name] = csv_p.read_text(encoding="utf-8")
        before_contents[md_p.name] = md_p.read_text(encoding="utf-8")
        with open(csv_p, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) >= 1

    # Re-run to confirm exact deterministic tables
    aggregate_phase2_results(res_dir, bootstrap_resamples=BOOTSTRAP_RESAMPLES, bootstrap_seed=BOOTSTRAP_SEED)
    for fname, prev_txt in before_contents.items():
        assert (tables_dir / fname).read_text(encoding="utf-8") == prev_txt

    # 4. Verify SHA-256 manifest covers report + all tables with matching digests
    manifest_path = res_dir / "manifest.json"
    assert manifest_path.is_file()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "candid_phase2_manifest_v1"
    assert "phase2_final_report.json" in manifest["files"]
    for stem in expected_stems:
        assert f"tables/{stem}.csv" in manifest["files"]
        assert f"tables/{stem}.md" in manifest["files"]
    for rel, meta in manifest["files"].items():
        assert sha256_file(res_dir / rel) == meta["sha256"]


def test_aggregate_results_pending_partial_and_killed_adjudication(tmp_path: Path):
    # Case A: Completely empty results dir -> zero fabrication, all PENDING / null
    empty_dir = tmp_path / "empty_p2"
    rep_empty = aggregate_phase2_results(empty_dir, bootstrap_resamples=500)
    for h in ("H1", "H2", "H3", "H4"):
        assert rep_empty["hypotheses"][h]["status"] == "PENDING"
        assert rep_empty["holm_bonferroni_fwer"][h]["raw_p"] is None
        assert rep_empty["holm_bonferroni_fwer"][h]["reject_null"] is None
    assert rep_empty["calibration_by_family"] == {}
    with open(empty_dir / "tables" / "stage3_h4_calibration.csv", encoding="utf-8") as f:
        cal_rows = list(csv.DictReader(f))
    assert len(cal_rows) == len(ALL_FAMILIES)
    assert all(r["status"] == "PENDING" and r["os_crc_marg_risk_0.10"] == "null" for r in cal_rows)
    assert (empty_dir / "manifest.json").is_file()

    # Case B: Killed H1/H2/H3 + Partial H4 (only 2 of 6 families present)
    mixed_dir = tmp_path / "mixed_p2"
    # H1 KILLED: recall lift = +0.01 (< 0.05)
    atomic_write_json(
        mixed_dir / "stage0" / "firewall" / "phrasetable_sst2_s0.json",
        {
            "family": "sst2",
            "seed": 0,
            "variants": {
                "phase1_control": {"K": 8, "recall": 0.50, "accuracy": 0.80},
                "candid_firewall_k1": {"K": 1, "recall": 0.50, "accuracy": 0.80},
                "candid_firewall_k8": {"K": 8, "recall": 0.51, "accuracy": 0.79},
            },
        },
    )
    # H2 KILLED: Dream slower than PyTorch-SDPA AR (< 1.0x)
    atomic_write_json(
        mixed_dir / "stage1" / "latency_parity_pytorch.json",
        {
            "dream_fast_dllm_d5p4": {
                "tok256_T8": {"max_new_tokens": 256, "steps_per_block": 8, "bs1_bo8_p50_ms": 3000.0},
            },
            "qwen25_pytorch_sdpa_ar": {
                "tok256": {"max_new_tokens": 256, "bs1_bo8_p50_ms": 2400.0},
            },
            "speedup_vs_pytorch_sdpa_ar": {
                "tok256_T8": {"bs1_speedup_vs_pytorch_ar": 0.80},
            },
        },
    )
    # H3 KILLED: DQO entropy collapsed
    atomic_write_json(
        mixed_dir / "stage2" / "stage2_dqo_reward_masked_dqo_s0_summary.json",
        {
            "variant": "reward_masked_dqo",
            "seed": 0,
            "steps_completed": 50,
            "pool_meta": {"humaneval_rl_rows": 0},
            "mean_R@8_first20": 0.60,
            "mean_R@8_last20": 0.50,
            "mean_entropy_last20": 0.01,
            "entropy_collapsed": True,
        },
    )
    # H4 PARTIAL: 2 valid families out of 6
    for idx, fam in enumerate(("gsm8k", "sst2")):
        dev_r = _make_synthetic_rollouts(120, family=fam, miss_rate=0.35, seed=500 + idx)
        cal_r = _make_synthetic_rollouts(180, family=fam, miss_rate=0.35, seed=510 + idx)
        ev_r = _make_synthetic_rollouts(180, family=fam, miss_rate=0.35, seed=520 + idx)
        suite = run_open_set_calibration_suite(dev_r, cal_r, ev_r, seed=idx)
        atomic_write_json(mixed_dir / "stage3" / f"calibration_{fam}.json", suite)

    rep_mixed = aggregate_phase2_results(mixed_dir, bootstrap_resamples=500)
    assert rep_mixed["hypotheses"]["H1"]["status"] == "KILLED"
    assert rep_mixed["hypotheses"]["H2"]["status"] == "KILLED"
    assert rep_mixed["hypotheses"]["H3"]["status"] == "KILLED"
    assert rep_mixed["hypotheses"]["H4"]["status"] == "PARTIAL"
    assert set(rep_mixed["calibration_by_family"].keys()) == {"gsm8k", "sst2"}

    # Case C: H4 KILLED when OS-CRC-1D violates alpha=0.10 beyond 95% CI
    bad_h4_dir = tmp_path / "bad_h4_p2"
    atomic_write_json(
        bad_h4_dir / "stage3" / "calibration_gsm8k.json",
        {
            "family": "gsm8k",
            "os_crc_1d_alpha_0.10": {
                "n_eval": 400,
                "n_wrong_answered": 100,
                "marginal_selective_risk": 0.25,
                "marginal_selective_risk_ci95": [0.208, 0.295],
                "answer_rate": 0.50,
                "proposal_recall": 0.60,
                "top1_accuracy": 0.45,
                "miss_detection_auroc": 0.55,
            },
            "baseline_1d_maxprob_alpha_0.10": {"marginal_selective_risk": 0.24, "answer_rate": 0.52},
            "legacy_closed_split_cp_alpha_0.10": {"marginal_selective_risk": 0.30, "answer_rate": 0.60},
            "answer_rate_gain_vs_maxprob_bootstrap": {"delta": -0.02, "p_value": 0.85},
        },
    )
    rep_bad_h4 = aggregate_phase2_results(bad_h4_dir, bootstrap_resamples=500)
    assert rep_bad_h4["hypotheses"]["H4"]["status"] == "KILLED"


def _make_stage3a_cell(
    family: str,
    variant: str,
    seed: int,
    *,
    n_eval: int = 100,
    acc: float = 0.88,
    crc10_risk: float = 0.07,
    crc10_ans: float = 0.76,
    mp10_ans: float = 0.40,
    scp10_risk: float = 0.24,
    auroc_full: float = 0.92,
    auroc_null: float = 0.85,
) -> Dict[str, Any]:
    """Build a synthetic Stage 3a per-cell dict matching the real on-disk schema."""
    n_corr = int(round(acc * n_eval))
    n_crc_ans = int(round(crc10_ans * n_eval))
    n_crc_wr = int(round(crc10_risk * n_eval))
    n_mp_ans = int(round(mp10_ans * n_eval))
    n_mp_wr = int(round(min(mp10_ans, crc10_risk + 0.01) * n_eval))
    n_scp_ans = int(round(min(0.95, crc10_ans + 0.15) * n_eval))
    n_scp_wr = int(round(scp10_risk * n_eval))
    n_ltt2_ans = int(round(0.50 * n_eval)) if family == "sst2" else 0
    n_ltt2_wr = int(round(0.02 * n_eval)) if family == "sst2" else 0

    def _ctrl(n_ans: int, n_wr: int, *, vacuous: bool | None = None, auroc: float | None = None) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "n_eval": n_eval,
            "n_answered": n_ans,
            "n_abstained": n_eval - n_ans,
            "n_wrong_answered": n_wr,
            "answer_rate": n_ans / n_eval,
            "answer_rate_ci95": [max(0.0, n_ans / n_eval - 0.05), min(1.0, n_ans / n_eval + 0.05)],
            "marginal_selective_risk": n_wr / n_eval,
            "marginal_selective_risk_ci95": [max(0.0, n_wr / n_eval - 0.03), min(1.0, n_wr / n_eval + 0.03)],
            "conditional_selective_risk": (n_wr / n_ans) if n_ans > 0 else 0.0,
            "conditional_selective_risk_ci95": [0.0, 0.10] if n_ans > 0 else [0.0, 1.0],
            "proposal_recall": 0.75,
            "top1_accuracy": acc * 0.75,
        }
        if vacuous is not None:
            d["vacuous"] = vacuous
        if auroc is not None:
            d["miss_detection_auroc"] = auroc
            d["miss_rate"] = 0.25
        return d

    by_alpha: Dict[str, Dict[str, Any]] = {}
    for alpha, scale in ((0.05, 0.7), (0.10, 1.0), (0.20, 1.3)):
        ak = f"alpha_{alpha:.2f}"
        a_crc_ans = min(n_eval, int(round(n_crc_ans * min(scale, 1.15))))
        a_crc_wr = min(a_crc_ans, int(round(n_crc_wr * scale)))
        by_alpha[ak] = {
            "os_crc_1d_full": _ctrl(a_crc_ans, a_crc_wr, auroc=auroc_full),
            "os_crc_1d_null_only": _ctrl(max(0, a_crc_ans - 2), a_crc_wr, auroc=auroc_null),
            "baseline_1d_maxprob": _ctrl(n_mp_ans, n_mp_wr),
            "os_ltt_1d_fst5": _ctrl(n_ltt2_ans, n_ltt2_wr, vacuous=(n_ltt2_ans == 0), auroc=auroc_full),
            "os_ltt_2d_bonf25": _ctrl(n_ltt2_ans, n_ltt2_wr, vacuous=(n_ltt2_ans == 0), auroc=auroc_full),
            "legacy_closed_split_cp": _ctrl(n_scp_ans, n_scp_wr),
            "answer_rate_gain_vs_maxprob_bootstrap": {
                "delta": (a_crc_ans - n_mp_ans) / n_eval,
                "p_value": 0.001,
            },
        }

    return {
        "schema_version": "candid_phase2_stage3a_cell_v1",
        "stage": "stage3a_firewall_matrix",
        "status": "ok",
        "family": family,
        "variant": variant,
        "seed": seed,
        "evaluation_mode": "transferred_from_cruxeval_train_fit" if family == "humaneval" else "fine_tuned_in_family",
        "n_dev": 80,
        "n_cal": 80,
        "n_eval": n_eval,
        "closed_set": {
            "accuracy": n_corr / n_eval,
            "n_correct": n_corr,
            "n_eval": n_eval,
            "top1_ece": 0.03,
            "debiased_ece": 0.02,
            "brier": 0.14,
            "per_item_correct": [1] * n_corr + [0] * (n_eval - n_corr),
        },
        "open_set": {
            "n_dev": 80,
            "n_cal": 80,
            "n_eval": n_eval,
            "miss_detection_auroc_full": auroc_full,
            "miss_detection_auroc_null_only": auroc_null,
            "calibration_metrics": {"top1_ece": 0.035, "debiased_ece": 0.025, "brier": 0.16},
            "per_item_os_answer_crc_010": [1] * n_crc_ans + [0] * (n_eval - n_crc_ans),
            "per_item_os_answer_maxprob_010": [1] * n_mp_ans + [0] * (n_eval - n_mp_ans),
            "by_alpha": by_alpha,
        },
    }


def test_stage3a_ingestion_bundle_fallback_and_generate_figures(tmp_path: Path):
    res_dir = tmp_path / "phase2_s3a"
    fig_dir = tmp_path / "figures"

    # 1. Put smoke + stage1 strictly inside s0s1_bundle fallback paths (no stage0/smoke or stage1)
    atomic_write_json(
        res_dir / "s0s1_bundle" / "smoke" / "stage0_smoke_report.json",
        {"smoke_passed": True, "checks": {"venv_dream": {"gpu_name": "NVIDIA L4"}}},
    )
    atomic_write_json(
        res_dir / "s0s1_bundle" / "stage1" / "latency_parity_pytorch.json",
        {
            "dream_fast_dllm_d5p4": {
                "tok64_T4": {"max_new_tokens": 64, "steps_per_block": 4, "bs1_bo8_p50_ms": 210.0, "bs1_bo8_p95_ms": 230.0, "bs32_per_query_bo8_ms": 110.0},
                "tok256_T8": {"max_new_tokens": 256, "steps_per_block": 8, "bs1_bo8_p50_ms": 920.0, "bs1_bo8_p95_ms": 980.0, "bs32_per_query_bo8_ms": 510.0},
            },
            "qwen25_pytorch_sdpa_ar": {
                "tok64": {"max_new_tokens": 64, "bs1_bo8_p50_ms": 600.0, "bs1_bo8_p95_ms": 640.0, "bs32_per_query_bo8_ms": 280.0},
                "tok256": {"max_new_tokens": 256, "bs1_bo8_p50_ms": 2400.0, "bs1_bo8_p95_ms": 2550.0, "bs32_per_query_bo8_ms": 1150.0},
            },
            "speedup_vs_pytorch_sdpa_ar": {
                "tok64_T4": {"bs1_speedup_vs_pytorch_ar": 2.857},
                "tok256_T8": {"bs1_speedup_vs_pytorch_ar": 2.609},
            },
        },
    )
    _write_jsonl(
        res_dir / "s0s1_bundle" / "stage1" / "dream_base_gsm8k_eval_T8_d5p4_s0.jsonl",
        [
            {"sid": f"g_{i}", "family": "gsm8k", "hit_at_8": i < 40, "hit_at_1_conf": i < 30, "hit_at_1_maj": i < 35, "unique_extracted": 4}
            for i in range(50)
        ],
    )

    # 2. Write real-schema Stage 3a cells + summary for 4 families x 2 variants x 2 seeds
    s3a_dir = res_dir / "stage3" / "stage3a_firewall"
    measured_fams = ("sst2", "arc_challenge", "cruxeval", "humaneval")
    summary_cells = []
    for fam in measured_fams:
        for var in ("candid_firewall", "wo_stop_grad"):
            for seed in (0, 1):
                cell = _make_stage3a_cell(
                    fam,
                    var,
                    seed,
                    n_eval=100,
                    acc=0.91 if fam in ("sst2", "cruxeval") else 0.55,
                    crc10_risk=0.07 if var == "candid_firewall" else 0.09,
                    crc10_ans=0.76 if fam in ("sst2", "cruxeval") else 0.32,
                    mp10_ans=0.10 if fam == "sst2" else 0.22,
                    scp10_risk=0.25 if fam in ("sst2", "cruxeval") else 0.04,
                    auroc_full=0.96 if var == "candid_firewall" else 0.91,
                )
                atomic_write_json(s3a_dir / f"stage3a_{fam}_{var}_s{seed}.json", cell)
                # Mirror real stage3a_summary.json where per_item_* arrays are stripped
                slim = json.loads(json.dumps(cell))
                slim["closed_set"].pop("per_item_correct", None)
                slim["open_set"].pop("per_item_os_answer_crc_010", None)
                slim["open_set"].pop("per_item_os_answer_maxprob_010", None)
                summary_cells.append(slim)
    atomic_write_json(
        s3a_dir / "stage3a_summary.json",
        {
            "schema_version": "candid_phase2_stage3a_summary_v1",
            "complete": True,
            "families": list(measured_fams),
            "variants": ["candid_firewall", "wo_stop_grad"],
            "seeds": [0, 1],
            "cells": summary_cells,
        },
    )

    rep = aggregate_phase2_results(res_dir, bootstrap_resamples=500, bootstrap_seed=BOOTSTRAP_SEED)

    # Verify s0s1_bundle fallbacks ingested
    assert rep["stage0_firewall"]["smoke_reports"]["smoke"]["smoke_passed"] is True
    assert rep["stage_status"]["stage0"] == "SMOKE_ONLY"
    assert rep["stage1_bakeoff_and_latency"]["has_latency_parity"] is True
    assert rep["stage1_bakeoff_and_latency"]["n_rollout_runs"] == 1
    assert rep["stage_status"]["stage1"] == "MEASURED"

    # Verify Stage 3a tables exist with exact required columns
    mat_csv = res_dir / "tables" / "stage3a_firewall_matrix.csv"
    mat_md = res_dir / "tables" / "stage3a_firewall_matrix.md"
    assert mat_csv.is_file() and mat_md.is_file()
    with open(mat_csv, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == [
            "family",
            "variant",
            "seeds_n",
            "mean_acc",
            "acc_ci95_pooled",
            "mean_top1_ece",
            "mean_brier",
            "mean_os_auroc_full",
            "mean_os_auroc_null",
            "crc10_risk",
            "crc10_ans",
            "ltt2d10_cond_risk",
            "ltt2d10_ans",
            "closed_cp10_risk",
        ]
        mat_rows = list(reader)
    assert len(mat_rows) == len(measured_fams) * 2
    assert all(r["seeds_n"] == "2" and r["acc_ci95_pooled"].startswith("[") for r in mat_rows)

    oscal_csv = res_dir / "tables" / "stage3a_open_set_calibration.csv"
    oscal_md = res_dir / "tables" / "stage3a_open_set_calibration.md"
    assert oscal_csv.is_file() and oscal_md.is_file()
    with open(oscal_csv, encoding="utf-8") as f:
        oscal_rows = list(csv.DictReader(f))
    assert len(oscal_rows) == len(measured_fams) * 3 * 6
    assert {r["controller"] for r in oscal_rows} == {
        "os_crc_1d",
        "os_crc_null_only",
        "baseline_1d_maxprob",
        "os_ltt_1d",
        "os_ltt_2d",
        "legacy_closed_split_cp",
    }
    assert {r["alpha"] for r in oscal_rows} == {"0.05", "0.10", "0.20"}

    # Verify calibration_by_family backfill & exact generate_figures.py schema keys
    cal_by_fam = rep["calibration_by_family"]
    assert set(cal_by_fam.keys()) == set(measured_fams)
    for fam in measured_fams:
        entry = cal_by_fam[fam]
        assert entry["source"] == "stage3a_firewall"
        for k in (
            "os_crc_1d_alpha_0.10",
            "legacy_closed_split_cp_alpha_0.10",
            "baseline_1d_maxprob_alpha_0.10",
            "os_ltt_1d_alpha_0.10",
            "os_ltt_2d_alpha_0.10",
        ):
            assert k in entry and isinstance(entry[k], dict)

    # Verify H4 strictly distinguishes Stage 3a firewall vs Stage 3b generative (PENDING)
    assert rep["hypotheses"]["H4_generative_open_set"]["status"] == "PENDING"
    assert rep["hypotheses"]["H4_firewall_open_set"]["status"] == "PARTIAL"
    assert rep["hypotheses"]["H4_firewall_open_set"]["n_families_tested"] == len(measured_fams)
    assert rep["hypotheses"]["H4_firewall_open_set"]["n_families_holm_rejected"] >= 1
    assert rep["hypotheses"]["H4"]["status"] == "PARTIAL"
    assert rep["stage_status"]["stage3b_generative"] == "PENDING"
    assert rep["stage_status"]["stage3a_firewall"] == "PARTIAL"

    # Verify generate_all_figures produces Fig 2 (from bundle fallback), Fig 3, and Fig 4 with zero crashes
    gen_figs = generate_all_figures(res_dir, fig_dir)
    gen_names = {Path(p).name for p in gen_figs}
    assert gen_names == {
        "fig2_h2_latency_parity.png",
        "fig3_h4_open_set_calibration.png",
        "fig4_stage3a_firewall_ablation.png",
    }
    for p in gen_figs:
        fp = Path(p)
        assert fp.is_file() and fp.stat().st_size > 10_000

    # Verify Stage 3b takes precedence over Stage 3a per-family when present
    dev_s = _make_synthetic_rollouts(120, family="sst2", miss_rate=0.35, seed=701)
    cal_s = _make_synthetic_rollouts(180, family="sst2", miss_rate=0.35, seed=702)
    ev_s = _make_synthetic_rollouts(180, family="sst2", miss_rate=0.35, seed=703)
    atomic_write_json(res_dir / "stage3" / "calibration_sst2.json", run_open_set_calibration_suite(dev_s, cal_s, ev_s, seed=0))
    rep_mixed_src = aggregate_phase2_results(res_dir, bootstrap_resamples=500, bootstrap_seed=BOOTSTRAP_SEED)
    assert rep_mixed_src["calibration_by_family"]["sst2"]["source"] == "stage3b_generative"
    assert rep_mixed_src["calibration_by_family"]["arc_challenge"]["source"] == "stage3a_firewall"
    assert rep_mixed_src["hypotheses"]["H4_generative_open_set"]["status"] == "PARTIAL"

    # Verify zero crashes on completely empty pending directory
    empty_figs = generate_all_figures(tmp_path / "empty_figs_in", tmp_path / "empty_figs_out")
    assert empty_figs == []


# ------------------------------------------------------------------ 4. manifest_utils.py
def test_manifest_utils_atomic_write_manifest_and_wall_clock_guard(tmp_path: Path, monkeypatch):
    # atomic_write_json creates parent dirs, sorts keys, overwrites cleanly, leaves no .tmp
    target = tmp_path / "nested" / "payload.json"
    p1 = atomic_write_json(target, {"b": 2, "a": 1})
    assert p1 == target
    assert not target.with_suffix(".json.tmp").exists()
    raw_txt = target.read_text(encoding="utf-8")
    assert raw_txt.index('"a"') < raw_txt.index('"b"')

    atomic_write_json(target, {"c": 3})
    assert json.loads(target.read_text(encoding="utf-8")) == {"c": 3}

    # Add a sibling artifact, a .tmp file, and binary weight files that must be excluded
    sub = tmp_path / "sub" / "data.txt"
    sub.parent.mkdir(parents=True, exist_ok=True)
    sub.write_text("hello candid\n", encoding="utf-8")
    (tmp_path / "ignore_me.tmp").write_text("transient", encoding="utf-8")
    (tmp_path / "adapter_model.safetensors").write_bytes(b"fake-safetensors")
    (tmp_path / "weights.bin").write_bytes(b"fake-bin")

    mpath = write_stage_manifest(tmp_path, stage="unit_test_stage", extra={"k": "v"}, wall_seconds=12.345)
    assert mpath == tmp_path / "manifest.json"
    m = json.loads(mpath.read_text(encoding="utf-8"))
    assert m["schema_version"] == "candid_phase2_manifest_v1"
    assert m["stage"] == "unit_test_stage"
    assert m["wall_seconds"] == 12.35
    assert m["metadata"] == {"k": "v"}
    assert "manifest.json" not in m["files"]
    assert "ignore_me.tmp" not in m["files"]
    assert "adapter_model.safetensors" not in m["files"]
    assert "weights.bin" not in m["files"]
    assert "nested/payload.json" in m["files"]
    assert "sub/data.txt" in m["files"]
    assert m["files"]["sub/data.txt"]["sha256"] == sha256_file(sub)
    assert m["files"]["sub/data.txt"]["bytes"] == sub.stat().st_size

    # WallClockGuard deterministic time progression via monkeypatch
    fake_now = [1000.0]
    monkeypatch.setattr("experiments.phase2.manifest_utils.time.monotonic", lambda: fake_now[0])
    guard = WallClockGuard(limit_seconds=2400.0)
    assert guard.elapsed() == pytest.approx(0.0)
    assert guard.remaining() == pytest.approx(2400.0)
    assert guard.should_stop(margin_seconds=90.0) is False

    fake_now[0] = 3315.0  # elapsed = 2315s -> remaining = 85s <= 90s
    assert guard.elapsed() == pytest.approx(2315.0)
    assert guard.remaining() == pytest.approx(85.0)
    assert guard.should_stop(margin_seconds=90.0) is True
    assert guard.should_stop(margin_seconds=60.0) is False

    fake_now[0] = 3500.0  # past limit -> remaining clamped at 0
    assert guard.remaining() == pytest.approx(0.0)
    assert guard.should_stop(margin_seconds=0.0) is True


def test_preregistered_kill_gates_cross_sku_and_broker_resolution(tmp_path: Path, monkeypatch):
    from experiments.phase2.colab_runner import resolve_lease_broker

    # 1. colab_runner requires --broker or CANDID_COLAB_BROKER (no hardcoded local broker path)
    monkeypatch.delenv("CANDID_COLAB_BROKER", raising=False)
    with pytest.raises(ValueError, match="CANDID_COLAB_BROKER"):
        resolve_lease_broker(None)
    monkeypatch.setenv("CANDID_COLAB_BROKER", "/tmp/custom_broker.py")
    assert resolve_lease_broker(None) == Path("/tmp/custom_broker.py")
    assert resolve_lease_broker("/tmp/cli_broker.py") == Path("/tmp/cli_broker.py")

    res_dir = tmp_path / "phase2_gates"
    # 2. H1 kill floor is exact -0.015 (-0.016 must trigger KILLED)
    atomic_write_json(
        res_dir / "stage0" / "firewall" / "phrasetable_sst2_s0.json",
        {
            "family": "sst2",
            "seed": 0,
            "variants": {
                "phase1_control": {"K": 8, "recall": 0.40, "accuracy": 0.80},
                "candid_firewall_k1": {"K": 1, "recall": 0.80, "accuracy": 0.800},
                "candid_firewall_k8": {"K": 8, "recall": 0.85, "accuracy": 0.784},
            },
        },
    )
    # 3. Cross-SKU / cross-precision vLLM ceiling emits None speedup (never T4 NF4 vs L4 BF16 ratio)
    atomic_write_json(
        res_dir / "stage1" / "latency_parity_pytorch.json",
        {
            "gpu_name": "Tesla T4",
            "dream_precision_mode": "nf4_4bit_fp16_compute",
            "qwen_precision_mode": "nf4_4bit_fp16_compute",
            "dream_fast_dllm_d5p4": {
                "tok64_T4": {"max_new_tokens": 64, "steps_per_block": 4, "bs1_bo8_p50_ms": 8000.0},
            },
            "qwen25_pytorch_sdpa_ar": {
                "tok64": {"max_new_tokens": 64, "bs1_bo8_p50_ms": 7800.0, "bs32_per_query_bo8_ms": 2700.0},
            },
        },
    )
    atomic_write_json(
        res_dir / "stage1_vllm" / "latency_ceiling_vllm.json",
        {
            "gpu_name": "NVIDIA L4",
            "precision": "bfloat16",
            "tok64": {"max_new_tokens": 64, "bs1_bo8_p50_ms": 3778.0, "bs32_per_query_bo8_ms": 1051.0},
        },
    )
    # 4. Stage 3a large-cal (n_cal >= 400) > 2 SE kill check at alpha=0.10
    s3a_dir = res_dir / "stage3" / "stage3a_firewall"
    c_sst = _make_stage3a_cell("sst2", "candid_firewall", 0, n_eval=864, crc10_risk=0.07)
    c_sst["n_cal"] = 500
    c_sst["open_set"]["n_cal"] = 500
    c_hs = _make_stage3a_cell("hellaswag", "candid_firewall", 0, n_eval=1000, crc10_risk=0.146)
    c_hs["n_cal"] = 500
    c_hs["open_set"]["n_cal"] = 500
    atomic_write_json(s3a_dir / "stage3a_sst2_candid_firewall_s0.json", c_sst)
    atomic_write_json(s3a_dir / "stage3a_hellaswag_candid_firewall_s0.json", c_hs)

    rep = aggregate_phase2_results(res_dir, bootstrap_resamples=300)
    assert rep["hypotheses"]["H1"]["status"] == "KILLED"
    assert "-0.015" in rep["hypotheses"]["H1"]["kill_gate_reasons"][0]

    with open(res_dir / "tables" / "stage1_h2_latency_parity.csv", encoding="utf-8") as f:
        lat_rows = list(csv.DictReader(f))
    vllm_rows = [r for r in lat_rows if r["system"] == "qwen25_7b_vllm_ceiling"]
    assert len(vllm_rows) == 1
    assert vllm_rows[0]["bs1_speedup_vs_pytorch_ar"] == "null"

    assert rep["hypotheses"]["H4_firewall_open_set"]["status"] == "KILLED"
    assert rep["hypotheses"]["H4"]["status"] == "KILLED"
    assert rep["stage3a_firewall"]["large_cal_2se_violations"] == ["hellaswag"]
    assert rep["stage3a_firewall"]["os_crc_2se_diagnostics_by_family"]["hellaswag"]["z_excess"] > 2.0
    assert rep["stage3a_firewall"]["exchangeable_subset_pass"]["passed"] is True
    assert "sst2" in rep["stage3a_firewall"]["exchangeable_subset_pass"]["families_le_alpha_0.10"]


def test_aggregator_stats_gates_and_confound_audit(tmp_path: Path):
    """Verify statistical kill gates, non-pseudo-replicated CIs, and confound audit in aggregate_results.py."""
    from candid.stats import clopper_pearson_ci
    from experiments.phase2.aggregate_results import _compute_os_crc_2se_check, _pool_stage3a_controller

    # 1. large_cal_min == 299 includes arc_challenge (n_cal=299) and excludes n_cal=298
    chk_299 = _compute_os_crc_2se_check(0.1151, n_cal=299, n_eval=1164, alpha=0.10)
    assert chk_299["is_large_cal"] is True
    assert chk_299["violates_2se"] is False  # z ~ +0.78 < 2.0
    chk_298 = _compute_os_crc_2se_check(0.25, n_cal=298, n_eval=1164, alpha=0.10)
    assert chk_298["is_large_cal"] is False
    assert chk_298["violates_2se"] is False

    # 2. Non-pseudo-replicated CIs + vacuous 0-answered seed exclusion in _pool_stage3a_controller
    s0_vac = {
        "n_eval": 200,
        "n_answered": 0,
        "n_abstained": 200,
        "n_wrong_answered": 0,
        "marginal_selective_risk": 0.0,
        "conditional_selective_risk": 0.0,
        "answer_rate": 0.0,
        "vacuous": True,
    }
    s1_nonvac = {
        "n_eval": 200,
        "n_answered": 50,
        "n_abstained": 150,
        "n_wrong_answered": 2,
        "marginal_selective_risk": 0.01,
        "conditional_selective_risk": 0.04,
        "answer_rate": 0.25,
        "vacuous": False,
    }
    pooled_mixed = _pool_stage3a_controller([s0_vac, s1_nonvac], seeds=[0, 1])
    assert pooled_mixed["conditional_selective_risk"] == pytest.approx(0.04, abs=1e-6)
    assert pooled_mixed["non_vacuous_seeds"] == "1/2"
    assert pooled_mixed["n_eval"] == 200
    assert pooled_mixed["ci_method"] == "single_split_clopper_pearson_mean_rate"
    assert pooled_mixed["seed_sd"] > 0.0
    assert pooled_mixed["seed_min"] == pytest.approx(0.0)
    assert pooled_mixed["seed_max"] == pytest.approx(0.01)
    assert pooled_mixed["per_seed_values"] == {"s0": 0.0, "s1": 0.01}
    assert set(pooled_mixed["per_seed_ci95"].keys()) == {"s0", "s1"}

    pooled_all_vac = _pool_stage3a_controller([s0_vac, s0_vac], seeds=[0, 1])
    assert pooled_all_vac["conditional_selective_risk"] is None
    assert pooled_all_vac["conditional_selective_risk_ci95"] is None
    assert pooled_all_vac["non_vacuous_seeds"] == "0/2"

    # Multi-seed CI width must match single-split n_eval, NEVER pseudo-replicated 3 * n_eval
    hs_seeds = [
        {"n_eval": 1000, "n_answered": 600, "n_abstained": 400, "n_wrong_answered": 92, "marginal_selective_risk": 0.092, "answer_rate": 0.60, "conditional_selective_risk": 92 / 600, "vacuous": False},
        {"n_eval": 1000, "n_answered": 500, "n_abstained": 500, "n_wrong_answered": 47, "marginal_selective_risk": 0.047, "answer_rate": 0.50, "conditional_selective_risk": 47 / 500, "vacuous": False},
        {"n_eval": 1000, "n_answered": 800, "n_abstained": 200, "n_wrong_answered": 300, "marginal_selective_risk": 0.300, "answer_rate": 0.80, "conditional_selective_risk": 300 / 800, "vacuous": False},
    ]
    pooled_hs = _pool_stage3a_controller(hs_seeds, seeds=[0, 1, 2])
    pseudo_lo, pseudo_hi = clopper_pearson_ci(92 + 47 + 300, 3000)
    real_lo, real_hi = pooled_hs["marginal_selective_risk_ci95"]
    assert (real_hi - real_lo) > 1.4 * (pseudo_hi - pseudo_lo)
    assert pooled_hs["seed_sd"] > 0.12

    # 3. End-to-end tree testing:
    #    - 24/36 cells -> PARTIAL; 36/36 cells -> COMPLETE
    #    - Paired-variant confound detection on gsm8k (1200 vs 2000 & eff bs 33 vs 36)
    #    - H1 per-family closed drop (-0.025 on sst2 masked by +0.05 on arc_challenge -> KILLED!)
    #    - H2 speedup 1.7x (< 2.0x PREREGISTRATION bar -> PARTIAL, not PASS)
    #    - H3 exact McNemar (n10=3, n01=0 -> one-sided p=0.125) & >15% latency overhead -> PARTIAL
    #    - H4 5-family constant-K gain reported alongside 6-family gain + os_ltt_1d_bonf5 support
    res_dir = tmp_path / "agg_gates_audit"

    # Stage 0 closed: sst2 drops -0.025 (< -0.015 kill floor), arc rises +0.05 (mean = +0.0125 > 0)
    for fam, acc_k1, acc_fw in (("sst2", 0.925, 0.900), ("arc_challenge", 0.500, 0.550)):
        atomic_write_json(
            res_dir / "stage0" / "firewall" / f"closed_{fam}_k1_baseline_s0.json",
            {"family": fam, "variant": "k1_baseline", "seed": 0, "n_eval": 100, "accuracy": acc_k1},
        )
        atomic_write_json(
            res_dir / "stage0" / "firewall" / f"closed_{fam}_candid_firewall_s0.json",
            {"family": fam, "variant": "candid_firewall", "seed": 0, "n_eval": 100, "accuracy": acc_fw},
        )

    # Stage 1: speedup 1.70x (< 2.0x pre-registered bar -> PARTIAL) + tok64_T8 ref for H3 overhead
    atomic_write_json(
        res_dir / "stage1" / "latency_parity_pytorch.json",
        {
            "gpu_name": "Tesla T4",
            "dream_fast_dllm_d5p4": {
                "tok64_T8": {"max_new_tokens": 64, "steps_per_block": 8, "bs1_bo8_p50_ms": 13930.06},
                "tok256_T8": {"max_new_tokens": 256, "steps_per_block": 8, "bs1_bo8_p50_ms": 10000.0},
            },
            "qwen25_pytorch_sdpa_ar": {
                "tok64": {"max_new_tokens": 64, "bs1_bo8_p50_ms": 7805.01},
                "tok256": {"max_new_tokens": 256, "bs1_bo8_p50_ms": 17000.0},
            },
            "speedup_vs_pytorch_sdpa_ar": {
                "tok256_T8": {"bs1_speedup_vs_pytorch_ar": 1.70},
            },
        },
    )
    _write_jsonl(
        res_dir / "stage1" / "dream_base_gsm8k_eval_T8_d5p4_s0.jsonl",
        [{"sid": f"g{i}", "family": "gsm8k", "hit_at_8": i < 80, "hit_at_1_conf": i < 60, "hit_at_1_maj": i < 70} for i in range(100)],
    )

    # Stage 2: DQO delta +0.08 (>= +0.06), GenRM n=31 with n10=3, n01=0 (McNemar p=0.125),
    # genrm_k8_batch_p50_ms = 2164.18 -> 15.54% vs tok64_T8 (> 15% bar -> H3 PARTIAL!)
    atomic_write_json(
        res_dir / "stage2" / "stage2_dqo_reward_masked_dqo_s0_summary.json",
        {
            "variant": "reward_masked_dqo",
            "seed": 0,
            "steps_completed": 60,
            "pool_meta": {"humaneval_rl_rows": 0},
            "mean_R@8_first20": 0.15,
            "mean_R@8_last20": 0.23,
            "mean_entropy_updated_steps": 0.91,
            "entropy_collapsed": False,
        },
    )
    atomic_write_json(
        res_dir / "stage2_genrm_eval" / "stage2_oof_genrm_s0_summary.json",
        {
            "seed": 0,
            "n_oof_prompts": 129,
            "natural_oof_miss_rate": 0.5349,
            "n_balanced_genrm_pairs": 344,
            "genrm_k8_batch_p50_ms": 2164.18,
            "genrm_lora_dir": "genrm_lora_s0",
            "eval_scores": {
                "dream_humaneval.jsonl": {"n": 31, "top1_genrm": 6 / 31, "top1_maj": 3 / 31, "delta_genrm_vs_maj": 3 / 31}
            },
        },
    )
    genrm_recs = [
        {"sid": f"he_{i}", "family": "humaneval", "hit_at_1_genrm": i < 6, "hit_at_1_maj": i < 3, "hit_at_1_conf": i < 4}
        for i in range(31)
    ]
    _write_jsonl(res_dir / "stage2_genrm_eval" / "genrm_scored_humaneval.jsonl", genrm_recs)

    # Stage 3a: populate 24 cells (all 6 families x 2 variants x 2 seeds) -> still PARTIAL (< 36)
    s3a_dir = res_dir / "stage3" / "stage3a_firewall"
    for fam in ALL_FAMILIES:
        for var in ("candid_firewall", "wo_stop_grad"):
            for seed in (0, 1):
                cell = _make_stage3a_cell(
                    fam,
                    var,
                    seed,
                    n_eval=100,
                    crc10_risk=0.07,
                    crc10_ans=0.80 if fam == "sst2" else 0.50,
                    mp10_ans=0.00 if fam == "sst2" else 0.44,
                )
                # Use canonical os_ltt_1d_bonf5 key on seed 1 to test dual-key support
                if seed == 1:
                    for ak in cell["open_set"]["by_alpha"]:
                        cell["open_set"]["by_alpha"][ak]["os_ltt_1d_bonf5"] = cell["open_set"]["by_alpha"][ak].pop(
                            "os_ltt_1d_fst5"
                        )
                # Inject gsm8k s0 confound (1200 vs 2000 & 3*11=33 vs 12*3=36)
                if fam == "gsm8k" and seed == 0:
                    if var == "candid_firewall":
                        cell["effective_train_cap"] = 1200
                        cell["hyperparams"] = {"micro_bs": 3, "grad_accum": 11, "batch_size": 32}
                    else:
                        cell["effective_train_cap"] = 2000
                        cell["hyperparams"] = {"micro_bs": 12, "grad_accum": 3, "batch_size": 32}
                else:
                    cell["effective_train_cap"] = 2000
                    cell["hyperparams"] = {"micro_bs": 32, "grad_accum": 1, "batch_size": 32}
                atomic_write_json(s3a_dir / f"stage3a_{fam}_{var}_s{seed}.json", cell)

    rep24 = aggregate_phase2_results(res_dir, bootstrap_resamples=300)
    assert rep24["stage_status"]["stage3a_firewall"] == "PARTIAL"
    assert rep24["stage3a_firewall"]["n_cells"] == 24
    assert rep24["stage3a_firewall"]["complete"] is False

    # Confound detected strictly on gsm8k_s0
    confounds = rep24["stage3a_firewall"]["paired_variant_confounds"]
    assert len(confounds) == 1
    assert confounds[0]["family"] == "gsm8k" and confounds[0]["seed"] == 0
    assert confounds[0]["train_cap_match"] is False
    assert confounds[0]["effective_batch_size_match"] is False
    assert rep24["stage3a_firewall"]["paired_variant_parity_checks"]["sst2_s0"]["parity_ok"] is True

    # H1 KILLED due to per-family sst2 -0.025 drop even though mean closed delta is positive
    assert rep24["hypotheses"]["H1"]["status"] == "KILLED"
    assert any("sst2" in r for r in rep24["hypotheses"]["H1"]["kill_gate_reasons"])

    # H2 PARTIAL because 1.70x < 2.0x pre-registered threshold
    assert rep24["hypotheses"]["H2"]["status"] == "PARTIAL"

    # H3 McNemar exact one-sided p=0.125 and overhead 15.54% > 15% -> PARTIAL
    mc = rep24["stage2_dqo_and_genrm"]["mcnemar_genrm_vs_maj"]
    assert mc["n10_a_wins"] == 3 and mc["n01_b_wins"] == 0
    assert mc["p_value_one_sided"] == pytest.approx(0.125, abs=1e-9)
    assert mc["p_value_two_sided"] == pytest.approx(0.25, abs=1e-9)
    ov = rep24["stage2_dqo_and_genrm"]["genrm_latency_overhead"]
    assert ov["overhead_pct_vs_tok64_T8"] == pytest.approx(15.54, abs=0.05)
    assert ov["meets_lt_15pct_bar"] is False
    assert rep24["hypotheses"]["H3"]["status"] == "PARTIAL"

    # H4 6-family gain vs 5-family constant-K gain both explicitly reported
    assert rep24["stage3a_firewall"]["mean_answer_rate_gain_vs_maxprob"] > 0.15
    assert rep24["stage3a_firewall"]["mean_answer_rate_gain_vs_maxprob_constant_k_5fam"] == pytest.approx(0.06, abs=0.01)
    assert len(rep24["stage3a_firewall"]["constant_k_families_measured"]) == 5

    # Now add seed 2 across all 6 families x 2 variants -> 36/36 cells -> COMPLETE
    for fam in ALL_FAMILIES:
        for var in ("candid_firewall", "wo_stop_grad"):
            cell = _make_stage3a_cell(fam, var, 2, n_eval=100, crc10_risk=0.07)
            cell["effective_train_cap"] = 2000
            cell["hyperparams"] = {"micro_bs": 32, "grad_accum": 1, "batch_size": 32}
            atomic_write_json(s3a_dir / f"stage3a_{fam}_{var}_s2.json", cell)

    rep36 = aggregate_phase2_results(res_dir, bootstrap_resamples=300)
    assert rep36["stage3a_firewall"]["n_cells"] == 36
    assert rep36["stage3a_firewall"]["complete"] is True
    assert rep36["stage_status"]["stage3a_firewall"] == "COMPLETE"


def test_generate_figures_suptitles_unrounded_ece_and_fig5_clamp(tmp_path: Path):
    """Verify Fig 1/3 KILLED suptitles, Fig 4 unrounded ECE (0.021514 -> 0.022), and Fig 5 y-axis clamp."""
    res_dir = tmp_path / "figs_parity"
    fig_dir = tmp_path / "figs_out"

    # Stage 0 H1 KILLED
    atomic_write_json(
        res_dir / "stage0" / "firewall" / "stage0_firewall_summary.json",
        {
            "phrasetable_results": [
                {
                    "family": "sst2",
                    "seed": 0,
                    "variants": {
                        "phase1_control": {"K": 8, "recall": 0.50, "accuracy": 0.50},
                        "phase1_diverse": {"K": 8, "recall": 0.90, "accuracy": 0.50},
                        "candid_firewall_k1": {"K": 1, "recall": 0.80, "accuracy": 0.80},
                        "candid_firewall_k8": {"K": 8, "recall": 0.85, "accuracy": 0.72},
                        "wo_stop_grad_k8": {"K": 8, "recall": 0.85, "accuracy": 0.75},
                    },
                }
            ],
            "closed_results": [],
        },
    )

    # Stage 3a with CRUXEval unrounded ECE = 0.021514 (must render as 0.022, NOT 0.021)
    # and HellaSwag large-cal 2SE violation -> H4 Firewall KILLED on HellaSwag Shift
    s3a_dir = res_dir / "stage3" / "stage3a_firewall"
    c_cx_fw = _make_stage3a_cell("cruxeval", "candid_firewall", 0, n_eval=400, crc10_risk=0.08)
    c_cx_fw["closed_set"]["top1_ece"] = 0.021514
    c_cx_ns = _make_stage3a_cell("cruxeval", "wo_stop_grad", 0, n_eval=400, crc10_risk=0.09)
    c_cx_ns["closed_set"]["top1_ece"] = 0.045
    c_hs_fw = _make_stage3a_cell("hellaswag", "candid_firewall", 0, n_eval=1000, crc10_risk=0.146)
    c_hs_fw["n_cal"] = 500
    c_hs_fw["open_set"]["n_cal"] = 500
    c_hs_ns = _make_stage3a_cell("hellaswag", "wo_stop_grad", 0, n_eval=1000, crc10_risk=0.08)
    c_hs_ns["n_cal"] = 500
    c_hs_ns["open_set"]["n_cal"] = 500
    atomic_write_json(s3a_dir / "stage3a_cruxeval_candid_firewall_s0.json", c_cx_fw)
    atomic_write_json(s3a_dir / "stage3a_cruxeval_wo_stop_grad_s0.json", c_cx_ns)
    atomic_write_json(s3a_dir / "stage3a_hellaswag_candid_firewall_s0.json", c_hs_fw)
    atomic_write_json(s3a_dir / "stage3a_hellaswag_wo_stop_grad_s0.json", c_hs_ns)

    # Stage 1 + Stage 2a logs (GRPO step=0 hit causes 1.0 spike if min_periods=1)
    _write_jsonl(
        res_dir / "stage1" / "dream_base_humaneval_eval_T8_d5p4_s0.jsonl",
        [{"sid": f"h{i}", "family": "humaneval", "hit_at_8": i < 20, "hit_at_1_maj": i < 10} for i in range(84)],
    )
    for seed in (0, 1, 2):
        _write_jsonl(
            res_dir / "stage1_vllm" / f"qwen25_vllm_humaneval_eval_s{seed}.jsonl",
            [{"sid": f"h{i}", "family": "humaneval", "hit_at_8": i < 74, "hit_at_1_maj": i < 65} for i in range(84)],
        )
    _write_jsonl(
        res_dir / "stage2" / "train_log_reward_masked_dqo_s0.jsonl",
        [{"step": i, "R@8": 1.0 if i % 4 == 0 else 0.0, "pass@1_mean": 0.25 if i % 4 == 0 else 0.0, "entropy": 0.9 if i % 4 == 0 else 0.0} for i in range(30)],
    )
    _write_jsonl(
        res_dir / "stage2_grpo" / "train_log_unmasked_grpo_s0.jsonl",
        [{"step": i, "R@8": 1.0 if i == 0 else (1.0 if i % 7 == 0 else 0.0), "entropy": 0.8 if i == 0 else 0.0} for i in range(30)],
    )

    aggregate_phase2_results(res_dir, bootstrap_resamples=200)
    generated = generate_all_figures(res_dir, fig_dir)
    gen_names = {Path(p).name for p in generated}
    assert "fig1_h1_paradox_resolution.png" in gen_names
    assert "fig3_h4_open_set_calibration.png" in gen_names
    assert "fig4_stage3a_firewall_ablation.png" in gen_names
    assert "fig5_h2_h3_rollouts_and_dqo.png" in gen_names

    fig1_svg = (fig_dir / "fig1_h1_paradox_resolution.svg").read_text(encoding="utf-8")
    assert "H1 = KILLED" in fig1_svg

    fig3_svg = (fig_dir / "fig3_h4_open_set_calibration.svg").read_text(encoding="utf-8")
    assert "H4 Firewall = KILLED on HellaSwag Shift" in fig3_svg

    fig4_svg = (fig_dir / "fig4_stage3a_firewall_ablation.svg").read_text(encoding="utf-8")
    assert ">0.022<" in fig4_svg
    assert ">0.021<" not in fig4_svg

    fig5_svg = (fig_dir / "fig5_h2_h3_rollouts_and_dqo.svg").read_text(encoding="utf-8")
    assert "vs. 3s AR Bo8" in fig5_svg
    # Probability axis ticks must never exceed 1.0 (no 1.2 or 1.4 probability tick!)
    assert ">1.2<" not in fig5_svg
    assert ">1.4<" not in fig5_svg
