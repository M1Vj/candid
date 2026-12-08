"""Shared deterministic prompts, answer extractors, and evaluators for all 6 families + MBPP.

Identical prompt templates are used for Dream-v0-Instruct-7B and Qwen2.5-7B-Instruct
to guarantee strict matched-parameter parity.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from bench.metrics import normalize_answer
from experiments.phase2.sandbox import evaluate_humaneval_candidate, evaluate_mbpp_candidate


def build_user_prompt(family: str, row: Dict[str, Any], *, closed_options: bool = False) -> str:
    """Build concise, unambiguous user prompt for open or closed generation."""
    if family == "sst2":
        return (
            "Classify the sentiment of the following movie review as strictly "
            "'positive' or 'negative'. Respond with one word only.\n\n"
            f"Review: {row['input']}\nSentiment:"
        )
    if family == "arc_challenge":
        if closed_options:
            opts = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(row["options"]))
            return (
                "Answer the science question by selecting the single best choice.\n\n"
                f"Question: {row['input']}\n{opts}\n\n"
                "Respond with the exact choice text:"
            )
        return (
            "Answer the following science question concisely in one short phrase or sentence.\n\n"
            f"Question: {row['input']}\nAnswer:"
        )
    if family == "hellaswag":
        if closed_options:
            opts = "\n".join(f"{chr(65 + i)}. {o}" for i, o in enumerate(row["options"]))
            return (
                "Choose the most plausible continuation for the context.\n\n"
                f"Context: {row['input']}\n{opts}\n\n"
                "Respond with the exact continuation:"
            )
        return (
            "Complete the following situation with one plausible next sentence.\n\n"
            f"Context: {row['input']}\nContinuation:"
        )
    if family == "gsm8k":
        return (
            "Solve the math problem step by step. Put the final numeric answer on the last line "
            "formatted exactly as `#### <number>`.\n\n"
            f"Question: {row['input']}\nSolution:"
        )
    if family == "cruxeval":
        return (
            "Predict the exact Python return value of the function call below. "
            "Write only the final Python literal output inside `[ANSWER]...[/ANSWER]`.\n\n"
            f"```python\n{row['code']}\n```\n"
            f"Call: `f({row['call_input']})`\nOutput:"
        )
    if family == "humaneval":
        return (
            "Complete the following Python function. Return ONLY valid Python code "
            "(either the full function or indented body, no explanation).\n\n"
            f"```python\n{row['input']}```"
        )
    if family == "mbpp":
        tests_preview = "\n".join(row.get("test_list", [])[:2])
        return (
            "Write a Python function solving the task below. Return ONLY valid Python code.\n\n"
            f"Task: {row['text']}\nExample assertions:\n```python\n{tests_preview}\n```"
        )
    raise ValueError(f"Unknown family {family!r}")


def format_chat_prompt(tokenizer: Any, user_prompt: str) -> str:
    """Format using the model's native chat template when available."""
    messages = [{"role": "user", "content": user_prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        return f"User: {user_prompt}\nAssistant:"


def extract_gsm8k_answer(text: str) -> str:
    """Extract final numeric answer from a GSM8K generation."""
    m = re.findall(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        raw = m[-1].replace("$", "").replace(",", "").strip()
        return normalize_answer(raw)
    m_box = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m_box:
        raw = m_box[-1].replace("$", "").replace(",", "").strip()
        return normalize_answer(raw)
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    if nums:
        return normalize_answer(nums[-1].replace(",", ""))
    return normalize_answer(text.strip()[:40])


def extract_sst2_answer(text: str) -> str:
    low = text.strip().lower()
    if "positive" in low and "negative" not in low:
        return "positive"
    if "negative" in low and "positive" not in low:
        return "negative"
    first = re.split(r"[\s.,!?:;]+", low)[0] if low else ""
    if first.startswith("pos"):
        return "positive"
    if first.startswith("neg"):
        return "negative"
    return normalize_answer(first)


def extract_cruxeval_answer(text: str) -> str:
    m = re.search(r"\[ANSWER\](.*?)\[/ANSWER\]", text, flags=re.S | re.I)
    if m:
        ans = m.group(1).strip()
    else:
        # Strip markdown fences and take last non-empty line
        cleaned = re.sub(r"```[a-zA-Z]*\n?", "", text).replace("```", "").strip()
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        ans = lines[-1] if lines else ""
        ans = re.sub(r"^(output|answer|result)\s*[:=]\s*", "", ans, flags=re.I).strip()
    return ans


def extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if m:
        return m.group(1)
    return text.replace("```python", "").replace("```", "")


def extract_candidate_answer(family: str, raw_text: str) -> str:
    if family == "sst2":
        return extract_sst2_answer(raw_text)
    if family == "gsm8k":
        return extract_gsm8k_answer(raw_text)
    if family == "cruxeval":
        return extract_cruxeval_answer(raw_text)
    if family in ("humaneval", "mbpp"):
        return extract_python_code(raw_text)
    # arc_challenge / hellaswag open-generated phrase
    cleaned = raw_text.strip().splitlines()[0].strip() if raw_text.strip() else ""
    return cleaned[:240]


def verify_candidate_exact(family: str, row: Dict[str, Any], raw_text: str) -> Tuple[bool, str]:
    """Return ``(is_correct, extracted_answer)`` for exact/execution verification."""
    ext = extract_candidate_answer(family, raw_text)
    if family == "humaneval":
        sbx = evaluate_humaneval_candidate(
            row["input"], ext, row["test"], row["entry_point"], timeout_sec=3.0
        )
        return sbx.passed, ext
    if family == "mbpp":
        sbx = evaluate_mbpp_candidate(
            ext, row.get("test_list", []), row.get("test_setup_code", ""), timeout_sec=3.0
        )
        return sbx.passed, ext
    if family == "cruxeval":
        gold = str(row["gold"]).strip()
        hit = (normalize_answer(ext) == normalize_answer(gold)) or (ext.strip() == gold)
        if not hit:
            # Check python literal equality safely (e.g. 'abc' vs "abc")
            try:
                import ast

                hit = ast.literal_eval(ext) == ast.literal_eval(gold)
            except Exception:
                hit = False
        return bool(hit), ext
    # sst2 / gsm8k / exact string check for arc & hellaswag (R@K_sem adds NLI separately)
    hit = normalize_answer(ext) == normalize_answer(row["gold"])
    return bool(hit), ext


def majority_vote_index(extracted_answers: Sequence[str]) -> int:
    """Return index of the most frequent normalized answer (ties broken by first occurrence)."""
    counts: Dict[str, int] = {}
    first_idx: Dict[str, int] = {}
    for i, ans in enumerate(extracted_answers):
        key = normalize_answer(ans) if ans.strip() else f"__empty_{i}"
        counts[key] = counts.get(key, 0) + 1
        if key not in first_idx:
            first_idx[key] = i
    best_key = max(counts.keys(), key=lambda k: (counts[k], -first_idx[k]))
    return first_idx[best_key]
