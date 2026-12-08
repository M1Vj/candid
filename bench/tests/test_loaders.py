"""Unit tests for bench/loaders.py. Run: python -m pytest bench/tests -q (repo root)."""

import pytest

from bench.loaders import FAMILIES, load_all, load_family


def test_six_families_three_each_type():
    assert len(FAMILIES) >= 6
    types = [info["task_type"] for info in FAMILIES.values()]
    assert sum(t == "evaluation" for t in types) >= 3
    assert sum(t == "simulation" for t in types) >= 3


def test_every_family_loads_triples():
    data = load_all()
    assert set(data) == set(FAMILIES)
    for name, rows in data.items():
        assert len(rows) >= 5, name
        for row in rows:
            assert isinstance(row["input"], str) and row["input"].strip()
            assert isinstance(row["gold_answer"], str) and str(row["gold_answer"]).strip()
            assert isinstance(row["gold_option_set"], list) and len(row["gold_option_set"]) >= 2


def test_sst2_label_inventory():
    rows = load_family("sst2")
    assert {row["gold_answer"] for row in rows} <= {"negative", "positive"}
    for row in rows:
        assert row["gold_option_set"] == ["negative", "positive"]


def test_arc_gold_is_one_of_four_choices():
    for row in load_family("arc_challenge"):
        assert len(row["gold_option_set"]) == 4
        assert row["gold_answer"] in row["gold_option_set"]


def test_hellaswag_gold_is_one_of_four_endings():
    for row in load_family("hellaswag"):
        assert len(row["gold_option_set"]) == 4
        assert row["gold_answer"] in row["gold_option_set"]


def test_gsm8k_golds_are_numeric():
    for row in load_family("gsm8k"):
        float(row["gold_answer"])  # raises if a label was invented
        assert row["gold_answer"] in row["gold_option_set"]


def test_unknown_family_raises():
    with pytest.raises(ValueError):
        load_family("no_such_family")
