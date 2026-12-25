"""Fixture loaders: each family -> list of (input, gold_answer, gold_option_set).

Every row is a dict with keys ``family``, ``task_type`` (``evaluation`` or
``simulation``), ``input``, ``gold_answer``, ``gold_option_set``,
``source_id`` and ``source_split``. Gold answers are verbatim source rows;
how each family's option set was derived is recorded in SOURCES.md and in
``build_fixtures.py``. Loaders validate that the normalised gold is present
in the normalised option set and raise ``ValueError`` on a corrupt fixture.
"""

from __future__ import annotations

import json
from pathlib import Path

from bench.metrics import normalize_answer

FIXTURE_DIR = Path(__file__).parent / "fixtures"

FAMILIES = {
    "sst2": {
        "task_type": "evaluation",
        "source": "stanfordnlp/sst2",
        "why_type": "sentiment is judged from what the review text describes",
    },
    "arc_challenge": {
        "task_type": "evaluation",
        "source": "allenai/ai2_arc (ARC-Challenge)",
        "why_type": "grade-school science MCQ answered by judging the stem",
    },
    "hellaswag": {
        "task_type": "evaluation",
        "source": "Rowan/hellaswag",
        "why_type": "commonsense ending judged from the described situation",
    },
    "gsm8k": {
        "task_type": "simulation",
        "source": "openai/gsm8k (socratic)",
        "why_type": "answer must be computed, not read off the input",
    },
    "cruxeval": {
        "task_type": "simulation",
        "source": "cruxeval-org/cruxeval",
        "why_type": "output must be predicted by simulating the interpreter",
    },
    "humaneval": {
        "task_type": "simulation",
        "source": "openai/openai_humaneval",
        "why_type": "code must satisfy hidden execution tests",
    },
}

REQUIRED_KEYS = (
    "family",
    "task_type",
    "input",
    "gold_answer",
    "gold_option_set",
    "source_id",
    "source_split",
)


def load_family(name: str, fixtures_dir: Path | str = FIXTURE_DIR) -> list:
    """Load one family's fixture rows, validating schema and gold coverage."""
    if name not in FAMILIES:
        raise ValueError(f"unknown family {name!r}; known: {sorted(FAMILIES)}")
    path = Path(fixtures_dir) / f"{name}.jsonl"
    # Text mode normalizes CRLF; only LF frames JSONL records, not Unicode
    # separators that can appear literally inside JSON strings.
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").split("\n")
        if line.strip()
    ]
    if not rows:
        raise ValueError(f"{path} contains no rows")
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{path} row {i} must be an object")
        missing = [key for key in REQUIRED_KEYS if key not in row]
        if missing:
            raise ValueError(f"{path} row {i} missing keys {missing}")
        if row["family"] != name:
            raise ValueError(f"{path} row {i} family {row['family']!r} != {name!r}")
        if row["task_type"] != FAMILIES[name]["task_type"]:
            raise ValueError(f"{path} row {i} task_type mismatch")
        for key in ("input", "gold_answer"):
            if not isinstance(row[key], str) or not row[key].strip():
                raise ValueError(f"{path} row {i} {key} must be a nonempty string")
        options = row["gold_option_set"]
        if not isinstance(options, list) or not options:
            raise ValueError(f"{path} row {i} has empty gold_option_set")
        for j, option in enumerate(options):
            if not isinstance(option, str) or not option.strip():
                raise ValueError(
                    f"{path} row {i} gold_option_set option {j} must be a nonempty string"
                )
        gold = normalize_answer(row["gold_answer"])
        if all(normalize_answer(option) != gold for option in options):
            raise ValueError(f"{path} row {i} gold not covered by option set")
    return rows


def load_all(fixtures_dir: Path | str = FIXTURE_DIR) -> dict:
    """Load every family; returns ``{family_name: rows}``."""
    return {name: load_family(name, fixtures_dir) for name in FAMILIES}
