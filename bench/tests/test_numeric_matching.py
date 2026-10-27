"""Synthetic regressions for exact numeric option matching; no downloads."""
import json
from decimal import InvalidOperation, localcontext

import pytest

from bench.loaders import load_family
from bench.metrics import normalize_answer, option_hit, option_set_recall_at_k
from bench import smoke

COLLISIONS = [
    ("9007199254740992", "9007199254740993"),
    ("0.10000000000000001", "0.1"),
    ("1e400", "2e400"),
    ("1e-400", "0"),
]


@pytest.mark.parametrize("gold,option", COLLISIONS)
def test_distinct_exact_values_do_not_match(gold, option):
    assert not option_hit(gold, [option])
    assert option_set_recall_at_k([gold], [[option]], 1) == 0.0


@pytest.mark.parametrize("spellings,expected", [
    (["18", "18.0", "  +0018.000e0 ", "1_8"], "18"),
    (["2.5", "25e-1", "2.5000"], "2.5"),
    (["-0", "0.000", "-0e100000000", "+0"], "0"),
    (["1e400", "10e399", "1000e397"], "1e+400"),
    (["1e-400", "10e-401"], "1e-400"),
    (["-2.5", "-25e-1"], "-2.5"),
])
def test_equivalent_numbers(spellings, expected):
    assert {normalize_answer(text) for text in spellings} == {expected}


@pytest.mark.parametrize("text", ["1__0", "_10", "10_", "1_.0", "nan123", "sNaN", "1 e2"])
def test_float_grammar_not_widened(text):
    assert normalize_answer(text) == text.lower()


@pytest.mark.parametrize("text,expected", [
    ("+Infinity", "inf"), ("-INFINITY", "-inf"),
    ("+nan", "nan"), ("-NaN", "nan"),
    ("  Mixed   CASE ", "mixed case"),
])
def test_legacy_nonfinite_and_text(text, expected):
    assert normalize_answer(text) == expected


def test_long_coefficients_and_context_are_exact_and_isolated():
    a = "0." + "1234567890" * 20 + "1"
    b = a[:-1] + "2"
    with localcontext() as context:
        context.prec = 1
        context.Emax = 9
        context.Emin = -9
        for signal in context.traps:
            context.traps[signal] = True
        context.traps[InvalidOperation] = False
        context.clear_flags()
        before = (context.copy(), dict(context.flags), dict(context.traps))
        assert normalize_answer(a) == a
        assert normalize_answer(a) != normalize_answer(b)
        assert normalize_answer("1e400") == "1e+400"
        huge = "1e999999999999999999999999"
        assert normalize_answer(huge) == huge
        assert dict(context.flags) == before[1]
        assert dict(context.traps) == before[2]
        assert context.prec == before[0].prec


@pytest.mark.parametrize("text", ["1e100000000", "1e-100000000", "-20e99999999"])
def test_huge_exponents_have_bounded_idempotent_output(text):
    result = normalize_answer(text)
    assert len(result) < 30
    assert normalize_answer(result) == result
    assert normalize_answer("10e99999999") == normalize_answer("1e100000000")
    assert normalize_answer("1e-100000000") != "0"


@pytest.mark.parametrize("text", ["18.0", "2.500", "0.000001", "0.0000001", "1e20", "1e21", "123456789012345678901234567890", "-0", "nan"])
def test_canonical_output_is_idempotent(text):
    result = normalize_answer(text)
    assert normalize_answer(result) == result


def write_fixture(tmp_path, gold, option):
    row = dict(family="gsm8k", task_type="simulation", input="Synthetic arithmetic", gold_answer=gold,
               gold_option_set=[option], source_id="synthetic", source_split="test")
    (tmp_path / "gsm8k.jsonl").write_text(json.dumps(row) + "\n")


@pytest.mark.parametrize("gold,option", COLLISIONS)
def test_loader_rejects_false_gold_coverage(tmp_path, gold, option):
    write_fixture(tmp_path, gold, option)
    with pytest.raises(ValueError, match="gold not covered"):
        load_family("gsm8k", fixtures_dir=tmp_path)


def test_loader_accepts_exact_numeric_equivalence(tmp_path):
    write_fixture(tmp_path, "1e400", "10e399")
    assert len(load_family("gsm8k", fixtures_dir=tmp_path)) == 1


def test_smoke_holds_out_only_true_numeric_gold(monkeypatch):
    row = dict(gold_answer="9007199254740992", gold_option_set=["9007199254740992", "9007199254740993"])
    monkeypatch.setattr(smoke, "FAMILIES", {"synthetic": {"task_type": "simulation"}})
    monkeypatch.setattr(smoke, "load_all", lambda: {"synthetic": [row]})
    original = smoke.option_set_recall_at_k
    observed = []
    def record(golds, options, k):
        observed.append((options, k))
        return original(golds, options, k)
    monkeypatch.setattr(smoke, "option_set_recall_at_k", record)
    assert smoke.main() == 0
    assert observed[-1] == ([["9007199254740993"]], 99)
