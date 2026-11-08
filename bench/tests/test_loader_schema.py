"""Synthetic malformed fixtures must fail before normalization hides bad types."""

import copy
import json

import pytest

from bench.loaders import load_family


VALID = {
    "family": "sst2",
    "task_type": "evaluation",
    "input": "A synthetic review.",
    "gold_answer": "positive",
    "gold_option_set": ["negative", "positive"],
    "source_id": "synthetic-1",
    "source_split": "validation",
}


def load_row(tmp_path, row):
    path = tmp_path / "sst2.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return load_family("sst2", tmp_path)


@pytest.mark.parametrize("row", [None, True, 7, 1.5, "text", [], ["family"]])
def test_rejects_nonobject_rows(tmp_path, row):
    with pytest.raises(ValueError, match="row 0 must be an object"):
        load_row(tmp_path, row)


@pytest.mark.parametrize("key", ["input", "gold_answer"])
@pytest.mark.parametrize("value", [None, True, 7, 1.5, [], {}, "", " \t\n"])
def test_rejects_invalid_text_fields(tmp_path, key, value):
    row = copy.deepcopy(VALID)
    row[key] = value
    if key == "gold_answer":
        # Ensure legacy normalization would otherwise accept a matching value.
        row["gold_option_set"] = [value]
    with pytest.raises(ValueError, match=rf"row 0 {key} must be a nonempty string"):
        load_row(tmp_path, row)


@pytest.mark.parametrize("value", [None, True, 7, 1.5, [], {}, "", " \t\n"])
def test_rejects_invalid_option_even_when_gold_is_covered(tmp_path, value):
    row = copy.deepcopy(VALID)
    row["gold_option_set"].append(value)
    with pytest.raises(ValueError, match="row 0 gold_option_set option 2"):
        load_row(tmp_path, row)


@pytest.mark.parametrize("gold,options", [
    (" Positive ", ["negative", "positive"]),
    ("18", ["18.0"]),
    ("café", ["CAFÉ"]),
    ("line one\nline two", ["line one line two"]),
])
def test_valid_text_is_preserved_and_normalized_only_for_matching(tmp_path, gold, options):
    row = copy.deepcopy(VALID)
    row.update(input=" \n Valid input. \t", gold_answer=gold, gold_option_set=options)
    assert load_row(tmp_path, row) == [row]


def test_error_identifies_later_row(tmp_path):
    (tmp_path / "sst2.jsonl").write_text(
        json.dumps(VALID) + "\n\nnull\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="row 1 must be an object"):
        load_family("sst2", tmp_path)


def test_existing_missing_key_and_uncovered_gold_checks_remain(tmp_path):
    row = copy.deepcopy(VALID)
    del row["source_id"]
    with pytest.raises(ValueError, match="missing keys"):
        load_row(tmp_path, row)
    row = copy.deepcopy(VALID)
    row["gold_option_set"] = ["negative"]
    with pytest.raises(ValueError, match="gold not covered"):
        load_row(tmp_path, row)
