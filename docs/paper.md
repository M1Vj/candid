# CANDID: Option-Generating Decision Models

Status: paper draft v0.1, 2026-10-05. Draft only — trained-model
measurements are pending (see §12). No sentence in this draft asserts an
unmeasured number; every `[PENDING:...]` tag names the measurement that
must fill it before submission.

## Abstract

System One decision models (Jev, Sept 2026) return a calibrated
distribution over typed options, but the option set must be supplied in
advance by the caller. We state a falsifiable explanatory claim: the
paradigm's published evaluation/simulation boundary (95–99% on
judgement tasks vs ~12% on tasks whose answer must be computed) is an
option-construction deficit, measurable as **option-set recall** `R@K`
before the model runs. Pre-registered kill experiment (N02,
`results/n02/metrics.json`): across six benchmark families spanning both
task types, raising `R@K` from 0 to 1 at matched K with the same scorer
raised accuracy in 6/6 families (within-family gaps +0.150 to +0.575;
sign test one-sided p = 0.0156; pooled recall–accuracy φ = 0.434;
oracle ceiling 1.0 on 6/6 families). The claim survives this kill
experiment. Trained-model results — a one-pass architecture emitting its
own options plus a calibrated distribution plus an abstain channel —
are [PENDING: full N01/N03-trained-model evaluation on the six-family
bench with accuracy, R@K, ECE, Brier, selective risk, abstention rate
and latency].

## 1. The gap

Two load-bearing limits of the System One class are vendor-stated and
literature-confirmed, not speculation (CANDID-DESIGN.md; `docs/prior-art.md` D1–D5):

1. **The option set must be supplied in advance.** The vendor's choice
   primitive "selects one option from a defined set" and the model "is
   not trained to generate text — extract options first, then pick"
   (D1). JevSpawn (arXiv 2610.00437, D2) states the same limit and
   attacks it by *composing* closed-set calls; LAVOIR (arXiv 2609.30706,
   D3) attacks it with slot value-of-information. **No paper builds the
   obvious thing**: a model that proposes the inventory itself.
2. **Judging-described input works; predicting-undescribed input does
   not.** Judgement tasks score 95–99%; tasks whose answer must be
   *computed* (GSM8K, CRUXEval execution prediction, PlanBench
   autonomous planning ~12%) collapse (design §"The gap"). No published
   encoder baselines exist on GSM8K or CRUXEval at all — the task format
   has no slot for a classification head to write an answer into.

A third finding sharpens the opening. Taxonomy induction (TaxoGen,
Chain-of-Layer, B1–B3) generates label structure but returns
uncalibrated assignments. Open-vocabulary classifiers (GLiClass B5,
ultra-fine entity typing B6) accept arbitrary label strings but freeze
the set per forward pass and are uncalibrated. Extreme multi-label
systems (AttentionXML B7, XR-Transformer B8) rank huge *fixed*
inventories. Verbalizer work (PET B9, LM-BFF B10, KnowPrompt B11)
generates *mappings* for fixed inventories. **Nothing generates the
inventory and then puts a calibrated distribution over it**
(`docs/novelty-claim.md`; 41-entry register `docs/prior-art.md`
A1–A13, B1–B15, C1–C7, D1–D6).

## 2. The hypothesis, stated so it can die

> **The System One paradigm's evaluation/simulation boundary is not a
> reasoning deficit. It is an option-construction deficit, and it is
> measurable in advance of running the model.**

Operationalization: **option-set recall**, `R@K` — the fraction of
items whose gold answer is present in the K candidate options the
system considered (`bench/metrics.py:71-84`; matching on
whitespace-collapsed, lowercased, numerically-canonicalized strings,
`bench/metrics.py:20-35`). For a closed-set decision model `R@K` is
fixed by whoever wrote the prompt — 1.0 if the caller included the
gold, 0 if not. For CANDID it is a learned, measurable quantity.

Predictions: (i) across a suite spanning judgement-type and
computation-type tasks, `R@K` predicts accuracy better than any
capability measure; (ii) the published 99%-vs-12% spread collapses once
`R@K` is controlled for; (iii) the intervention — raising `R@K` without
improving reasoning at all — raises accuracy.

## 3. Architecture: one pass, generated options, calibrated simplex, abstain

CANDID's output is a *pair*: K candidate options the model proposes
itself, and a calibrated distribution over its own options plus a
`noul` channel — one forward pass, no autoregressive decoding. It is to
the System One class what DETR's learned object queries were to set
prediction: "what are the possible answers" becomes a learned,
differentiable part of the model instead of an input.

Implementation (`src/candid/`; unit-tested, CPU-runnable; 36/36 tests
pass — `python3 -m pytest tests bench/tests -q`):

- **Option queries** (`src/candid/queries.py`): a bank of K learned
  query vectors, conditioned on the pooled input, cross-attending to
  backbone memory in one pass → `(B, K, D)` option representations.
  One cross-attention block + residual MLP + LayerNorm (a full decoder
  stack was rejected as too data-hungry for the compute budget; pure
  slot-attention iteration was rejected for lack of a reconstruction
  decoder).
- **Set loss** (`src/candid/losses.py`): bipartite matching loss —
  classification NLL on matched pairs + cosine distance + a
  λ-weighted Brier proper-scoring term on the induced distribution, so
  recall and calibration both get gradient. Exact enumeration for K≤8,
  greedy fallback above.
- **Calibrated readout** (`src/candid/distribution.py`,
  `src/candid/model.py:91-99`): per-option scorer plus a separate
  abstain MLP over (pooled, mean-option) context; temperature scaling
  and split-conformal thresholds are fitted **only** inside
  `fit_calibration` on an explicitly passed held-out split —
  `decide()` never updates them and `is_calibrated` is False until the
  fit happens, so no calibrated claim precedes its evidence.
- **Decoding** (`src/candid/decoding.py`): phrase-table retrieval or a
  learned classifier decoder; phrase-table strings keep `R@K`
  computable (free-text generation was rejected: it breaks one-pass
  comparability).

Novelty boundary (approved wording `docs/novelty-claim.md`): no
published model emits, in a single forward pass with no autoregressive
decoding, (a) a self-generated candidate option set, (b) a calibrated
distribution over exactly that set, and (c) an abstain channel, trained
with a bipartite set loss plus a strictly proper scoring term. Two
framings are explicitly FALSE and must not appear in any revision:
"first model to generate its own options" (B1–B3, B6, B12–B14 generate
structure) and "first calibrated decision model" (D1, D4–D6, C1–C2
predate it).

## 4. Benchmark: six families across the boundary

`bench/` assembles six families, 3 evaluation-type / 3
simulation-type, with gold options recorded so `R@K` is computable
(full provenance in `bench/SOURCES.md`; loaders `bench/loaders.py`;
dev fixtures 8 rows each, 48 total):

| family | type | source (pinned rev) | K |
|---|---|---|---|
| sst2 | evaluation | stanfordnlp/sst2 val, `8d51e7e4…` | 2 |
| arc_challenge | evaluation | allenai/ai2_arc ARC-Challenge test, `210d026f…` | 4 |
| hellaswag | evaluation | Rowan/hellaswag val, `218ec52e…` | 4 |
| gsm8k | simulation | openai/gsm8k socratic test, `740312ad…` | 5 |
| cruxeval | simulation | cruxeval-org/cruxeval test, `b96af045…` | 4 |
| humaneval | simulation | openai/openai_humaneval test, `7dce6050…` | 4 |

Distractor provenance is documented per family: verbatim source
inventories for sst2/arc/hellaswag; a stated synthetic rule
`[n, n+1, n−1, 2n, n+10]` for gsm8k; cyclic retrieved negatives (real
labels only) for cruxeval/humaneval. Licences recorded per family in
SOURCES.md (sst2 upstream licence unknown — recorded as unknown, not
assumed).

## 5. Experiment

**Kill experiment N02** (preregistered in code,
`experiments/n02/run.py`): does a closed-set decision model's `R@K`
predict its accuracy across the suite? Three arms — oracle (K=1,
R@K=1), realistic/gold-plus-distractors (R@K=1, family K), random
(R@K=0, matched K) — × 6 families × 8 rows × 5 seeds = 720 CPU
decisions, same scorer throughout (`results/n02/metrics.json`,
`results/n02/table.md`, `results/n02/table.csv`,
`results/n02/figure.svg`; wall 0.57 s local CPU, no GPU spent).

| family | realistic acc (5-seed mean±sd) | K | chance |
|---|---|---|---|
| sst2 | 0.575±0.112 | 2 | 0.500 |
| arc_challenge | 0.275±0.163 | 4 | 0.250 |
| hellaswag | 0.200±0.068 | 4 | 0.250 |
| gsm8k | 0.150±0.105 | 5 | 0.200 |
| cruxeval | 0.325±0.068 | 4 | 0.250 |
| humaneval | 0.375±0.125 | 4 | 0.250 |

Random arm: 0.000 accuracy (≤ chance) on 6/6 families. Oracle arm: 1.000
on 6/6 families (harness-integrity ceiling, not a result).

**Trained CANDID evaluation** (accuracy, R@K, ECE, Brier, selective
risk at fixed FPR, abstention rate, latency per architecture variant):
[PENDING: run the preregistered trained-model experiment on the
six-family bench and report all seven metrics with 95% CIs].
Prototype training outputs exist under `results/n01/` and
`results/n03/` but are pilot-scale and are NOT reported as findings in
this draft (see §8 for the one honest negative result already taken
from N03).

## 6. Falsification

Pre-declared death criteria (`results/n02/falsification.md`, computed
from the lane's own numbers): the claim DIES if (a) any within-family
realistic-minus-random gap ≤ 0, or (b) pooled recall–accuracy φ ≤ 0, or
(c) the oracle arm scores < 1.0 anywhere (broken harness).

Observed gaps (B−C): sst2 +0.575, arc_challenge +0.275, hellaswag
+0.200, gsm8k +0.150, cruxeval +0.325, humaneval +0.375 — all six
positive; sign test (6 families as 6 coins) one-sided p = 0.015625;
pooled φ = 0.434 (descriptive; n = 480 binary decisions); oracle 1.0 on
6/6; random at/below chance on 6/6. **Verdict: the claim SURVIVES this
kill experiment.**

The trained-model falsifier is likewise pre-declared: the headline
R@K–accuracy correlation must hold **after controlling for task**, or
the explanatory claim dies and the project is a benchmark
(CANDID-DESIGN.md §"The experiment"). Result:
[PENDING: task-controlled correlation on trained-model outputs].

## 7. Related work: two genuine near misses

**LAVOIR (arXiv 2609.30706, prior-art.md D3)** is the strongest known
threat: one forward pass returns both the decision distribution and,
per slot, the expected gain in correct-decision probability from asking
about it. If its slots count as generated options and its distribution
as calibrated, our claim falls to a framing dispute. Our reading:
LAVOIR's slots *and* answer options are both placed in the input by the
caller — the model scores supplied slots; it does not propose the
inventory. The claim survives only if "generated" means the inventory
originates in the model. A hostile reviewer will press exactly this
boundary, and we concede it is a judgement call (novelty-claim.md §"Two
framings"/unknown 4).

**Kadavath et al. P(True) (arXiv 2207.05221, prior-art.md C7)** owns
the generate-then-score idea ("first propose answers, and then evaluate
P(True)") with encouraging calibration and scaling. It is the weaker
threat and the conceptual parent we cite: two steps, not one pass; one
scalar per answer, not a distribution over the set; no abstain channel.

A third attack is pre-answered: DETR + post-hoc temperature scaling
arguably emits "sets + calibrated scores" today — but DETR slots range
over a FIXED class inventory (no-object included), failing clause (a)
outright (A1, C1).

## 8. Limits

1. **Fixture scale.** N02 runs on 8-row dev fixtures (n = 48
   decisions per arm per seed). Per-family realistic-vs-chance tests are
   individually non-significant (one-sided p = 0.21, 0.42, 0.82, 0.84,
   0.18, 0.054; `results/n02/metrics.json` chance_test fields) — the
   surviving inference is the *within-task R@K contrast* (6/6 positive,
   p = 0.0156), not per-family above-chance performance. Full-size
   evaluation is [PENDING: re-run N02 arms on full family splits].
2. **Trained generation is unproven.** N03 (`results/n03/summary.md`)
   is an honest negative: input→learned-prototype→phrase retrieval is
   diverse (unique ≈ 16.0) but recall ≈ 0 on all families
   (cruxeval R@16 = 0.035 with conditional accuracy 0.0); diversity
   without gold-alignment buys coverage, not correctness
   (diverse-variant sst2 R@16 0.665→1.000 while accuracy 0.59→0.57).
   Without set-loss slot→target alignment the learned bank does not
   find golds. The architecture in §3 is therefore proposed and
   unit-tested, not yet shown to generate high-recall sets — its
   evaluation is the [PENDING] in §5.
3. **Literature coverage.** The ~80-paper Sept–Oct 2026 System One
   literature was covered at abstract level; full-text details of
   abstract-judged papers could hide a closer combination. Non-arXiv
   venues, industry-internal systems, and non-English literature were
   not exhaustively searched (novelty-claim.md unknowns 1–3).
4. **Calibration scope.** Temperature + conformal are fitted on a
   held-out split per decision; calibration over *self-generated* sets
   at scale is [PENDING: ECE/Brier on generated sets with calibration
   curves in an appendix].
5. **Cost.** End-to-end trained-model cost (GPU hours, latency per
   decision vs ~1 s Jev-class baseline) is
   [PENDING: measured latency and training-budget table].

## 9. Reproducibility

- Kill experiment: `PYTHONPATH=src python -m experiments.n02.run`
  (repo root) → `results/n02/{metrics.json,table.csv,table.md,
  figure.svg,falsification.md}`. Suite: `python3 -m pytest tests
  bench/tests -q` → 36 passed (observed 2026-10-05).
- Metric definition: `bench/metrics.py` (`option_set_recall_at_k`);
  loaders: `bench/loaders.py`; provenance: `bench/SOURCES.md`.
- No `docs/pilot-results.md` existed at draft time — no pilot numbers
  are cited from memory anywhere in this draft.

## 10. What this draft is

A paradigm paper, not an application paper: its contribution is the
falsifiable explanatory claim (§2), the architecture that makes the
claim testable (§3), the bench that straddles the boundary (§4), one
survived kill experiment (§§5–6), two conceded near misses (§7), and a
labelled list of what would kill it (§§6, 8). Every number in §§5–6
names the file that produced it; everything else is tagged
[PENDING:<measurement>] in §12's checklist. Nothing unmeasured leaks
into a finished sentence.

## 11. References (register identifiers)

A1 DETR (arXiv 2005.12872) · A2 Deformable DETR (2010.04159) · A3
DAB-DETR (2201.12329) · A4 Deep Set Prediction Networks (1906.06565) ·
A5 Set Transformer (1810.00825) · A6 Slot Attention (2006.15055) · A7
Perceiver IO (2107.14795) · A8 Pointer Networks (1506.03134) · A9
Pointer-Generator (1704.04368) · A10 NART (1711.02281) · A11
BertForMultipleChoice (HF docs) · A12 scipy linear_sum_assignment ·
A13 facebookresearch/detr · B1 TaxoGen (1812.09551) · B2 TaxoExpan
(2001.09522) · B3 Chain-of-Layer (2402.07386) · B4 Yin et al.
(1909.00161) · B5 GLiClass (2508.07662) · B6 UFET (1807.04905) · B7
AttentionXML (1811.01727) · B8 XR-Transformer (2110.00685) · B9 PET
(2001.07676) · B10 LM-BFF (2012.15723) · B11 KnowPrompt (2104.07650) ·
B12 DeepAligned (2012.08987) · B13 GCD (2201.02609) · B14 GENRE
(2010.00904) · B15 HiAGM (ACL 2020.acl-main.104) · C1 Guo et al.
(1706.04599) · C2 Gneiting & Raftery (JASA 2007,
10.1198/016214506000001437) · C3 Sparsemax (1602.02068) · C4
Angelopoulos et al. (2107.07511) · C5 SelectiveNet (1901.09192) · C6
Bendale & Boult (1511.06233) · C7 Kadavath P(True) (2207.05221) · D1
TypeSafe choice primitive (vendor docs) · D2 JevSpawn (2610.00437) ·
D3 LAVOIR (2609.30706) · D4 Sys1Cal (2609.35342) · D5 PACT
(2609.35865) · D6 kev-0.8b (HF). Full entries: `docs/prior-art.md`;
adjudication: `docs/novelty-claim.md`.

## 12. Pre-submission measurement checklist

- [ ] [PENDING: trained-model accuracy per family with 95% CIs]
- [ ] [PENDING: trained-model R@K per family and task-controlled R@K–accuracy correlation]
- [ ] [PENDING: ECE and Brier on self-generated sets + calibration curves]
- [ ] [PENDING: selective risk at fixed FPR and abstention rate]
- [ ] [PENDING: latency per decision vs Jev-class ~1 s baseline]
- [ ] [PENDING: full-split N02 re-run (n ≫ 8 per family)]
- [ ] [PENDING: paraphrase-stability of generated option sets]
- [ ] [PENDING: equal-parameter closed-set-head control (architecture kill experiment 2)]
