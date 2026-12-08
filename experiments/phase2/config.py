"""Pinned Phase 2 v2.1 configuration, model SHAs, splits, and v2.1 Spec specifications.

All 4 v2.1 Spec P0-1/P0-2/P1-1/P1-2 requirements are encoded here as canonical constants:
  - P0-1: Exact MAX_NEW_TOKENS per family, block size B_l = 32, and global block-level
    D5P4 pruning point prune_block = max(1, floor(0.5 * num_blocks)) for T in {4, 8}.
  - P0-2: Strictly isolated Colab environments (venv_dream with transformers==4.49.0,
    NO vllm; venv_vllm exclusively for Qwen2.5-7B-Instruct vLLM bursts).
  - P1-1: Late-2026 verified arXiv citations (2611.30406 TAP, 2610.34329 SHIFT-JEV,
    2606.02955 Fast-dLLM++, 2611.22576 ReMaRL).
  - P1-2: Holm-Bonferroni FWER (alpha_FWER=0.05), 10,000 paired bootstrap resamples
    (seed=20261204), explicit Stage 3b ablation scope (w/o DQO on sim families only),
    and openai/gsm8k config="socratic" matching experiments/p04/p04_n03_job.py:262.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple


# ------------------------------------------------------------------ Pinned Models
@dataclass(frozen=True)
class ModelSpec:
    repo_id: str
    revision: str
    params_bf16: int
    venv: str


MODELS: Dict[str, ModelSpec] = {
    "modernbert_large": ModelSpec(
        repo_id="answerdotai/ModernBERT-large",
        revision="45bb4654a4d5aaff24dd11d4781fa46d39bf8c13",
        params_bf16=394_781_696,
        venv="venv_dream",
    ),
    "dream_7b": ModelSpec(
        repo_id="Dream-org/Dream-v0-Instruct-7B",
        revision="05334cb9faaf763692dcf9d8737c642be2b2a6ae",
        params_bf16=7_615_616_512,
        venv="venv_dream",
    ),
    "qwen25_7b": ModelSpec(
        repo_id="Qwen/Qwen2.5-7B-Instruct",
        revision="a09a35458c702b33eeacc393d103063234e8bc28",
        params_bf16=7_615_616_512,
        venv="venv_vllm",  # also runs in venv_dream for PyTorch-SDPA parity
    ),
    "deberta_nli": ModelSpec(
        repo_id="MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
        revision="b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7",
        params_bf16=435_064_835,
        venv="venv_dream",
    ),
}

MBPP_SPEC = {
    "repo_id": "google-research-datasets/mbpp",
    "config": "full",
    "revision": "4bb6404fdc6c",
}

# ------------------------------------------------------------------ Families & P0-1 Schedule
EVAL_FAMILIES: Tuple[str, ...] = ("sst2", "arc_challenge", "hellaswag")
SIM_FAMILIES: Tuple[str, ...] = ("gsm8k", "cruxeval", "humaneval")
ALL_FAMILIES: Tuple[str, ...] = EVAL_FAMILIES + SIM_FAMILIES

# Exact max_new_tokens per family (multiples of block size or compact 1-block for SST-2)
BLOCK_SIZE: int = 32
MAX_NEW_TOKENS: Dict[str, int] = {
    "sst2": 32,          # 1 block (compact sentiment label; D5P4 prunes mid-block at step floor(0.5*T))
    "arc_challenge": 64, # 2 blocks (global prune at block 1 = floor(0.5*2))
    "hellaswag": 64,     # 2 blocks (global prune at block 1)
    "gsm8k": 256,        # 8 blocks (global prune at block 4 = floor(0.5*8))
    "cruxeval": 64,      # 2 blocks (global prune at block 1)
    "humaneval": 256,    # 8 blocks (global prune at block 4)
}


def d5p4_prune_schedule(max_new_tokens: int, block_size: int = BLOCK_SIZE) -> Dict[str, int]:
    """Return exact global block-level D5P4 pruning point (v2.1 Spec P0-1).

    For multi-block sequences (num_blocks >= 2), prune 2K -> K survivors ONCE globally
    right after finishing block ``prune_block = floor(0.5 * num_blocks)`` (1-indexed
    count of completed blocks, i.e., after 0-indexed block ``prune_block - 1``), and
    gather ``past_key_values`` on the K surviving rows.
    For single-block sequences (num_blocks == 1), prune mid-block at step floor(0.5 * T).
    """
    num_blocks = int(math.ceil(max_new_tokens / float(block_size)))
    if num_blocks >= 2:
        prune_after_block_idx = (num_blocks // 2) - 1  # 0-indexed block after which we prune
        return {
            "num_blocks": num_blocks,
            "prune_mode": 0,  # 0 = block_boundary
            "prune_after_block_idx": prune_after_block_idx,
        }
    return {
        "num_blocks": 1,
        "prune_mode": 1,  # 1 = mid_single_block
        "prune_after_block_idx": 0,
    }


# ------------------------------------------------------------------ Disjoint Split Matrix (P1-2)
# Exact P04 config parity: openai/gsm8k MUST use config="socratic" matching p04_n03_job.py:262!
FAMILY_DATASET_SPECS: Dict[str, dict] = {
    "sst2": {
        "hf_id": "stanfordnlp/sst2",
        "config": "default",
        "task_type": "evaluation",
        "train_fit": ("train", 0, 4000),
        "oof_ver": None,
        "dev": ("train", 4000, 4500),
        "cal": ("train", 4500, 5000),
        "eval": ("validation", 8, 872),
        "expected_eval_n": 864,
        "p04_parquet_sha256": "fb00fe008f6828f86ba2beda8415a4cf5da0c884f21c5f238c87131b5aa19529",
    },
    "arc_challenge": {
        "hf_id": "allenai/ai2_arc",
        "config": "ARC-Challenge",
        "task_type": "evaluation",
        "train_fit": ("train", 0, 919),
        "oof_ver": None,
        "dev": ("train", 919, 1119),
        "cal": ("validation", 0, 299),
        "eval": ("test", 8, 1172),
        "expected_eval_n": 1164,
        "p04_parquet_sha256": "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9",
    },
    "hellaswag": {
        "hf_id": "Rowan/hellaswag",
        "config": "default",
        "task_type": "evaluation",
        "train_fit": ("train", 0, 4000),
        "oof_ver": None,
        "dev": ("train", 4000, 4500),
        "cal": ("train", 4500, 5000),
        "eval": ("validation", 8, 10042),
        "expected_eval_n": 10034,
        "open_gen_eval_subsample": 1500,
        "p04_parquet_sha256": "899813071e1e95efafec90f856e1987d2150fa4d020fc005df6962c259f660cd",
    },
    "gsm8k": {
        "hf_id": "openai/gsm8k",
        "config": "socratic",  # P1-2: exact match to experiments/p04/p04_n03_job.py:262
        "task_type": "simulation",
        "train_fit": ("train", 0, 5973),
        "oof_ver": ("train", 5973, 6473),
        "dev": ("train", 6473, 6973),
        "cal": ("train", 6973, 7473),
        "eval": ("test", 8, 1319),
        "expected_eval_n": 1311,
        "p04_parquet_sha256": "477dba7028204b465491b8f346ec774262ccd77147d942a0881e94cc6da7c99e",
    },
    "cruxeval": {
        "hf_id": "cruxeval-org/cruxeval",
        "config": "default",
        "task_type": "simulation",
        "train_fit": ("test", 400, 660),
        "oof_ver": "5fold_train_fit",
        "dev": ("test", 660, 760),
        "cal": ("test", 760, 800),
        "eval": ("test", 0, 400),
        "expected_eval_n": 400,
        "p04_parquet_sha256": "8368b81047dc5014e4caf5a2f97604eff7644e0ecd7415e3ceeb184bbc2e0c96",
    },
    "humaneval": {
        "hf_id": "openai/openai_humaneval",
        "config": "openai_humaneval",
        "task_type": "simulation",
        "train_fit": None,  # ZERO RL rows on HumanEval! Uses MBPP-RL.
        "oof_ver": None,    # ZERO OOF-Ver rows on HumanEval! Uses MBPP-OOF-Ver.
        "dev": ("test", 84, 144),
        "cal": ("test", 144, 164),
        "eval": ("test", 0, 84),
        "expected_eval_n": 84,
        "p04_parquet_sha256": "2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6",
    },
}

# ------------------------------------------------------------------ Stage 3b Ablation Scope (P1-2)
PHASE2_SEEDS: Tuple[int, ...] = (0, 1, 2)
BOOTSTRAP_RESAMPLES: int = 10_000
BOOTSTRAP_SEED: int = 20261204
HOLM_ALPHA_FWER: float = 0.05

STAGE3B_ABLATION_SCOPE = {
    "full_candid_d5_diff": {"families": list(ALL_FAMILIES), "seeds": [0, 1, 2]},
    "wo_d5p4": {"families": list(ALL_FAMILIES), "seeds": [0, 1, 2]},
    # w/o DQO applies strictly to simulation families where DQO RL is trained
    "wo_dqo": {"families": list(SIM_FAMILIES), "seeds": [0, 1, 2]},
}

# ------------------------------------------------------------------ Semantic Judge Constants
NLI_ENTAILMENT_THRESHOLD: float = 0.65
NLI_MARGIN_THRESHOLD: float = 0.15
NLI_AUDIT_SAMPLE_PER_FAMILY: int = 100  # 100 arc_challenge + 100 hellaswag = 200 total

# ------------------------------------------------------------------ Budget Guardrails
COLAB_BURST_WALL_GUARD_SEC: int = 2400  # 40 min hard internal guard inside 2700s lease
PLANNED_CU_BUDGET: float = 270.0
HARD_CU_CAP: float = 350.0
