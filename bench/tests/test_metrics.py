"""Unit tests for bench/metrics.py. Run: python -m pytest bench/tests -q (repo root)."""

import pytest

from bench.metrics import hits_at_k, normalize_answer, option_hit, option_set_recall_at_k


def test_normalize_case_and_whitespace():
    assert normalize_answer("  Planetary Days Will Become Shorter. ") == normalize_answer(
        "planetary days will become shorter."
    )


def test_normalize_numeric_equivalence():
    assert normalize_answer("18") == normalize_answer("18.0") == normalize_answer(" 18 ")
    assert normalize_answer("2.5") != normalize_answer("2.6")


def test_option_hit_basic():
    assert option_hit("C", ["A", "B", "C", "D"]) is True
    assert option_hit("E", ["A", "B", "C", "D"]) is False


def test_recall_closed_set_perfect():
    golds = ["positive", "negative", "positive"]
    options = [["negative", "positive"]] * 3
    assert option_set_recall_at_k(golds, options, k=2) == pytest.approx(1.0)


def test_recall_partial():
    golds = ["a", "b", "c", "d"]
    options = [["a", "x"], ["y", "b"], ["z", "w"], ["d", "v"]]
    assert option_set_recall_at_k(golds, options, k=2) == pytest.approx(0.75)


def test_k_zero_is_always_miss():
    golds = ["a", "b"]
    options = [["a"], ["b"]]
    assert hits_at_k(golds, options, k=0) == [False, False]
    assert option_set_recall_at_k(golds, options, k=0) == 0.0


def test_k_larger_than_option_set_uses_whole_set():
    # k > K edge case: gold at position 2 of a 2-option set is still found.
    golds = ["b"]
    options = [["a", "b"]]
    assert hits_at_k(golds, options, k=10) == [True]
    assert option_set_recall_at_k(golds, options, k=10) == pytest.approx(1.0)


def test_k_truncation_excludes_late_gold():
    golds = ["b"]
    options = [["a", "b"]]
    assert hits_at_k(golds, options, k=1) == [False]
    assert option_set_recall_at_k(golds, options, k=1) == 0.0


def test_negative_k_raises():
    with pytest.raises(ValueError):
        option_set_recall_at_k(["a"], [["a"]], k=-1)


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        hits_at_k(["a", "b"], [["a"]], k=1)


def test_empty_corpus_is_zero():
    assert option_set_recall_at_k([], [], k=4) == 0.0


def test_case_insensitive_hit():
    assert option_hit("Positive", ["negative", "positive"]) is True
