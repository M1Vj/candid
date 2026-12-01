# CANDID: Option-Generating Decision Models

Status: research artifact, 2026-10-05. Code + frozen result files. No Hugging Face upload has been performed; no production model is claimed.

For the latest verified code state, open review branches and handoff limits, start with the [project journal](journal.md). The research results below retain their original provenance.

## The question (30 seconds)

System One decision models return a calibrated distribution over options, but the caller must supply the option set in advance. CANDID asks: **is the published evaluation/simulation boundary (high scores on judgement tasks, collapse on tasks whose answer must be computed) an option-construction deficit, measurable as option-set recall `R@K` before the model runs?**

`R@K` = fraction of items whose gold answer is present in the K candidate options considered. Matching is whitespace-collapsed, lowercased, numerically canonicalized (`bench/metrics.py:20-35`).

## What was measured (60 seconds)

Six families, 3 evaluation-type / 3 simulation-type, with gold option sets recorded so `R@K` is computable (provenance `bench/SOURCES.md`):

| family | type | source split | fixture K | full-split n |
|---|---|---|---|---|
| sst2 | evaluation | `stanfordnlp/sst2` validation | 2 | 872 |
| arc_challenge | evaluation | `allenai/ai2_arc` ARC-Challenge test | 4 | 1172 |
| hellaswag | evaluation | `Rowan/hellaswag` validation | 4 | 10042 |
| gsm8k | simulation | `openai/gsm8k` socratic test | 5 | 1319 |
| cruxeval | simulation | `cruxeval-org/cruxeval` test | 4 | 800 |
| humaneval | simulation | `openai/openai_humaneval` test | 4 | 164 |

Headline table — kill experiment (same scorer, matched K, 5 seeds; sources: `results/n02/table.md`, `results/n02/metrics.json`):

| family | realistic acc (R@K=1) | random acc (R@K=0) | gap |
|---|---|---|---|
| sst2 | 0.575±0.112 | 0.000±0.000 | +0.575 |
| arc_challenge | 0.275±0.163 | 0.000±0.000 | +0.275 |
| hellaswag | 0.200±0.068 | 0.000±0.000 | +0.200 |
| gsm8k | 0.150±0.105 | 0.000±0.000 | +0.150 |
| cruxeval | 0.325±0.068 | 0.000±0.000 | +0.325 |
| humaneval | 0.375±0.125 | 0.000±0.000 | +0.375 |

6/6 gaps positive, one-sided sign test p = 0.015625 (`results/n02/metrics.json:sign_test_gaps`). The pooled recall–accuracy association is descriptive: φ = 0.434 across 480 decisions in the realistic-vs-random contrast (`results/n02/metrics.json:phi_realistic_vs_random`). A closed-set scorer cannot select a gold answer that is absent. Oracle arm (K=1, R@K=1) scores 1.000 on 6/6 families — a harness-integrity ceiling, not a result.

At full size the same pattern holds (14,369 rows, 215,535 decisions, rerun bit-identical except wall seconds; sources: `results/p04/SUMMARY.md`, `results/p04/n02_full/table.md`): gaps +0.488 / +0.244 / +0.260 / +0.201 / +0.358 / +0.324, 6/6 positive, one-sided sign test p = 0.0156. The descriptive φ = 0.398 is for the 143,690 decisions in the two-arm contrast, not all 215,535 decisions (see the [full-split metrics](results/p04/n02_full/metrics.json)).

The trained-model story is the honest negative (sources: `results/n03/summary.md`, `results/p04/trained_full_table.md`): a diversity penalty fixed slot collapse (mean unique options 1.2–2.7 → 16.0) and lifted sst2 recall (fixture 0.665 → 1.000; full 0.480 → 0.704), yet accuracy did not follow (fixture 0.59 → 0.57; full 0.444 → 0.374). On the other five families recall stays ≈ 0. **Recall is necessary and not sufficient.** Open-vocabulary input→prototype→phrase retrieval is diverse (≈16.0 unique) but recall ≈ 0 everywhere (cruxeval R@16 = 0.035, conditional accuracy 0.0).

The bottleneck localizes to generation, not scoring (source: `results/p01/summary.md`): a decoupled two-pass baseline (nearest-neighbour shortlist + the same scorer) scores 0 recall / 0 accuracy on all six families at every K, while gold-given scoring reaches 0.095–0.495 accuracy with ECE ≤ 0.11 — the scorer works when the gold is present.

## What this does and does not show

Does show: at matched K, supplying options that included the gold answer raised accuracy in all six families on both fixture and full splits. Gold-present accuracy exceeded gold-absent accuracy in all 18 confidence terciles across six families and all 50 confidence deciles across five eligible families (143,690 trials; [per-bin aggregates](results/p03/within_metrics.json) and [paper §5.3](docs/paper.md#53-answering-the-tautology-objection-p03)). The gold-absent floor is zero by construction. In the separate gsm8k distractor comparison, changing the distractors moved accuracy by at most 0.007 at fixed R@K=1 ([distractor aggregates](results/p03/distractor_metrics.json)). Assignment is load-bearing: fixed-diagonal matching scores 0.278 alignment vs 0.85–0.93 for real assignment; idf-weighted overlap (0.929) beats embedding cosine (0.849) — source `results/p02/table.md`.

Does NOT show: a trained model that generates high-recall option sets (unproven — the one-pass head fails on 5/6 families); above-chance per-family performance as a finding (per-family realistic-vs-chance tests are individually non-significant on fixtures; at full size the scorer sits at/below chance on sst2, arc, gsm8k — the surviving inference is the within-task R@K contrast, not beating chance); calibration over self-generated sets at scale (unmeasured); latency/training-cost claims (unmeasured — see `docs/paper.md` §8/§12 `[PENDING]` list).

## Reproduce in one command

```bash
PYTHONPATH=src python3 -m experiments.n02.run
```

Run from the repo root of a separate, disposable checkout so the frozen results in your working copy stay unchanged. This CPU-only command needs no GPU or downloads and regenerates `results/n02/{metrics.json,table.csv,table.md,figure.svg,falsification.md}` (about 0.6 s in the original run). Full command list, environment pins, proxy-bypass and Colab flags: `REPRODUCE.md`. Run the current suite with `python3 -m pytest tests bench/tests -q`. The original research release recorded 46 passes (October 5, 2026; [reproduction notes](REPRODUCE.md)); that is not a count for the current tree.

## Repository map

- `src/candid/` — one-pass model: learned option queries (`queries.py`), bipartite set loss (`losses.py`), calibrated readout + abstain (`distribution.py`, `model.py:91-99`), phrase-table decoding (`decoding.py`), temperature + split-conformal on a held-out split only (`backbone.py`, `conformal.py`).
- `bench/` — loaders (`loaders.py`), `R@K` definition (`metrics.py`), provenance (`SOURCES.md`), 8-row dev fixtures (`fixtures/`, 48 rows total).
- `experiments/` — `n02/` kill experiment, `n01`/`n03` trained pilots, `p01` two-pass baseline, `p02` solver check, `p03` tautology/distractor controls, `p04` full-split scale-up.
- `results/` — frozen result files. Do not edit; every number in this README names its file.
- `docs/` — `paper.md` (draft v0.1, every unmeasured claim tagged `[PENDING]`), `prior-art.md` (41-entry register), `novelty-claim.md` (narrow claim + two FALSE framings), `cards/` (model/dataset cards), `talkscript.md` (3- and 10-minute tracks).

## Data provenance and licences

Pinned revisions and licences per `bench/SOURCES.md` (content sha256 pins re-verified in `results/p04/fetch_manifest.json`; the SOURCES.md sha values are not git-resolvable — continuity is proved by verbatim first-8-row fixture match on 6/6 families plus matching row counts):

- sst2 `8d51e7e4…` — licence unknown (recorded as unknown, not assumed).
- arc_challenge `210d026f…` — `cc-by-sa-4.0`. Full-split live SHA differs by one hex char (`…5653af…` vs `…5652af…`); row count 1172/1172, drift unassessed (`results/p03/summary.md` §4).
- hellaswag `218ec52e…` (`Rowan/hellaswag` mirror) — mirror licence null, recorded unknown; upstream HellaSwag is MIT (not re-verified this run).
- gsm8k `740312ad…` — `mit`. Distractors synthetic by documented rule `[n, n+1, n−1, 2n, n+10]`.
- cruxeval `b96af045…` — `mit`. Distractors are cyclic retrieved negatives (real labels only).
- humaneval `7dce6050…` — `mit`. Same cyclic-negative construction.

Backbone for trained runs: `answerdotai/ModernBERT-base`, frozen (`results/n01/metrics_eval.json:backbone`). Unit tests use a tiny embedding-bag encoder (`src/candid/backbone.py:TinyBackbone`), not the HF weights.

## Unmeasured (explicitly)

Trained-model accuracy/R@K/ECE/Brier/selective-risk/abstention/latency at scale beyond the reported recall/accuracy tables; trained-model ECE/Brier/calibration curves on self-generated sets; per-seed trained repeats at full size (seed 0 only); N03 openbank variant at full size (not run); non-English / non-arXiv / industry-internal literature. Nothing here is a model release: the repo ships code, dev fixtures, and pilot checkpoints (`results/n01/head_*.pt`); no weights have been uploaded anywhere.
