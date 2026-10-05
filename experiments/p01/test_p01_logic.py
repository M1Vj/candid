"""P01 pure-logic tests (local CPU, no downloads, no GPU).

Covers the new helpers in p01_job.py: dedup, ECE/Brier, temperature,
proposer ranking alignment, gold-given prefix semantics, score_at_k.
Run: PYTHONPATH=src python -m pytest experiments/p01 -q  (repo root)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from p01_job import (brier_top1, dedup_ranked, ece_top1, fit_temperature,
                     hits_at_k, normalize_answer, option_set_recall_at_k,
                     score_at_k, tempered_probs)


def test_dedup_preserves_rank_and_drops_norm_dups():
    ranked = ["Positive", "negative", "  POSITIVE ", "maybe"]
    assert dedup_ranked(ranked) == ["Positive", "negative", "maybe"]


def test_dedup_numeric_canonical():
    assert dedup_ranked(["18", "18.0", "19"]) == ["18", "19"]


def test_hits_k_semantics():
    golds = ["a", "b"]
    sets = [["a", "x"], ["y", "b"]]
    assert hits_at_k(golds, sets, 1) == [True, False]
    assert hits_at_k(golds, sets, 2) == [True, True]
    assert hits_at_k(golds, sets, 99) == [True, True]  # k > K uses whole set
    assert hits_at_k(golds, sets, 0) == [False, False]
    assert option_set_recall_at_k(golds, sets, 1) == 0.5
    with pytest.raises(ValueError):
        hits_at_k(golds, sets, -1)


def test_ece_perfect_and_worst():
    assert ece_top1([1.0, 1.0, 0.0, 0.0], [True, True, False, False]) == 0.0
    assert ece_top1([1.0, 1.0], [False, False]) == pytest.approx(1.0)
    assert ece_top1([], []) == 0.0


def test_brier_bounds():
    assert brier_top1([1.0], [True]) == 0.0
    assert brier_top1([1.0], [False]) == 1.0
    b = brier_top1([0.7, 0.2], [True, False])
    assert 0.0 <= b <= 1.0


def test_tempered_probs_rows_sum_to_one():
    logits = np.array([[2.0, 1.0, 0.5], [0.1, 0.1, 0.1]])
    p = tempered_probs(logits, 1.5)
    assert p.shape == (2, 3)
    assert np.allclose(p.sum(axis=1), 1.0)


def test_fit_temperature_in_bounds():
    rng = np.random.RandomState(0)
    logits = rng.randn(60, 4)
    labels = np.argmax(logits, axis=1)  # already sharp -> T should stay modest
    T = fit_temperature(logits, labels)
    assert 0.05 <= T <= 20.0


def test_score_at_k_recall_acc_cond():
    golds = ["a", "b", "c", "d"]
    pred = [["a", "x"], ["y", "b"], ["m", "n"], ["d", "d2"]]
    logits = [np.array([3.0, 0.0]), np.array([0.0, 2.0]),
              np.array([1.0, 1.5]), np.array([2.0, 0.5])]
    out = score_at_k(golds, pred, logits, 1.0, 0.5, 2)
    assert out["recall"] == pytest.approx(0.75)
    # prefix argmax picks: a (correct), b (correct), n (wrong), d (correct)
    assert out["accuracy"] == pytest.approx(0.75)
    assert out["cond_acc_given_recall"] == pytest.approx(1.0)
    assert out["n_hits"] == 3
    assert 0.0 <= out["ece"] <= 1.0
    assert 0.0 <= out["brier"] <= 1.0
    assert 0.0 <= out["abstention_rate"] <= 1.0


def test_score_at_k_k1_prefix_is_head():
    golds = ["b"]
    pred = [["a", "b", "c"]]
    logits = [np.array([5.0, 4.0, 0.0])]
    out = score_at_k(golds, pred, logits, 1.0, 0.9, 1)
    assert out["recall"] == 0.0  # gold not in first 1
    assert out["accuracy"] == 0.0  # head 'a' != gold
    assert out["cond_acc_given_recall"] is None


def test_gold_given_source_order_recall():
    # sst2-style: fixed inventory order, gold wherever it falls
    golds = ["negative", "positive", "positive"]
    sets = [["negative", "positive"]] * 3
    assert hits_at_k(golds, sets, 1) == [True, False, False]
    assert option_set_recall_at_k(golds, sets, 2) == 1.0


def test_normalize_matches_n01():
    assert normalize_answer(" 18 ") == normalize_answer("18.0") == "18"
    assert normalize_answer("Hello  World") == "hello world"
