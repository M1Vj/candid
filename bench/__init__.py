"""CANDID benchmark suite: paired evaluation/simulation tasks + option-set recall.

Layout (everything lives under ``bench/`` so the suite is self-contained)::

    bench/
      metrics.py        pure option-set-recall metric (imports nothing local)
      loaders.py        fixture loaders -> (input, gold_answer, gold_option_set)
      fixtures/*.jsonl  dev-sized fixtures: 8 real rows per family, CPU-runnable
      build_fixtures.py one-off provenance script that built fixtures/ from
                        live Hugging Face rows (kept for audit, not needed to run)
      tests/            pytest unit tests (metrics + loaders)
      smoke.py          end-to-end smoke: per-family counts + R@K sanity
      SOURCES.md        per-dataset revision, licence, schema, endpoint

Task-type tags follow the CANDID design of record: ``evaluation`` tasks are
judgable from the input (the System One regime that scores 95-99%);
``simulation`` tasks require computing or predicting something not stated in
the input (the regime that collapses, e.g. PlanBench ~12%). The family ->
type assignments cite the evidence lane's reasoning; see SOURCES.md.
"""

from bench.metrics import hits_at_k, normalize_answer, option_hit, option_set_recall_at_k

__all__ = [
    "hits_at_k",
    "normalize_answer",
    "option_hit",
    "option_set_recall_at_k",
]
