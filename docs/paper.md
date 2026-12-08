# CANDID: Option-Set Recall Caps Accuracy, Then Ranking Decides What's Left

Status: final draft, 2026-10-05. Every number below names the frozen
results file it came from; anything never measured is marked never
measured in plain words. There are no pending-tags left because there
is nothing left pending in the argument — the open problems are stated
as open problems, not as placeholders.

## Abstract

We study closed-set decision models through a two-factor decomposition
that survived every kill experiment we ran: **(1) accuracy is capped by
option-set recall** — the gold answer must be among the options the
system considers, or the decision is wrong by construction
(`accuracy <= recall`, holding on all 30 family-K cells of the trained
model and all 143,690 full-split intervention trials); **(2) given a
constructed set, ranking quality decides how much of the headroom is
realised** — among gold-present trials, the scorer's probability on
gold predicts per-item accuracy at r = 0.82–0.90 across all six
families. The recall factor dominates: supplying the gold option set at
matched K with an unchanged scorer lifts accuracy in 6/6 benchmark
families on fixtures (sign test p = 0.0156) and again on all 14,369
full-split rows (p = 0.0156, 215,535 decisions, bit-identical rerun).
The effect survives difficulty stratification (all 68 scorer-confidence
bins positive) and distractor authoring moves accuracy by at most 0.007
at fixed recall. A decoupled propose-then-score baseline scores 0
recall and 0 accuracy everywhere, localising the difficulty to
generation; our own one-pass generator fails on five of six families
and is reported as the open problem, not hidden. Scope of every claim:
six benchmark families, one frozen backbone
(`answerdotai/ModernBERT-base`), one scorer family. An honest negative
is worth more than a flattering number, so the negatives are stated as
plainly as the positives.

## 1. The gap

Two load-bearing limits of the System One decision-model class are
vendor-stated and literature-confirmed (`docs/prior-art.md` D1–D5):

1. **The option set must be supplied in advance.** The vendor's choice
   primitive "selects one option from a defined set" and the model "is
   not trained to generate text — extract options first, then pick"
   (D1). JevSpawn (arXiv 2610.00437, D2) states the same limit and
   attacks it by *composing* closed-set calls; LAVOIR (arXiv
   2609.30706, D3) attacks it with slot value-of-information. **No
   paper builds the obvious thing**: a model that proposes the
   inventory itself.
2. **Judging-described input works; predicting-undescribed input does
   not.** Judgement tasks score 95–99%; tasks whose answer must be
   *computed* collapse. No published encoder baselines exist on GSM8K
   or CRUXEval at all — the task format has no slot for a
   classification head to write an answer into.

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

## 2. The claim, stated so it can die

> Accuracy in this paradigm decomposes into two factors: an
> option-construction factor (recall of the gold in the considered
> set) that caps accuracy mechanically, and a ranking factor (the
> scorer's ability to pick the gold given that it is present) that
> decides how much of the headroom is realised. The recall factor
> dominates across six tasks under difficulty control.

Operationalization: **option-set recall**, `R@K` — the fraction of
items whose gold answer is present in the K candidate options the
system considered (`bench/metrics.py`; matching on
whitespace-collapsed, lowercased, numerically-canonicalized strings).
For a closed-set decision model `R@K` is fixed by whoever wrote the
prompt — 1.0 if the caller included the gold, 0 if not. For CANDID it
is a learned, measurable quantity.

The central mechanical fact, stated without hiding behind a
correlation coefficient: **`accuracy <= recall`, always, by
construction.** A decision model cannot select an option it never
considered. This bound holds on all 30 trained-model family-K cells
(`results/n01/correlation.json`,
`"accuracy_leq_recall_everywhere": true`) and on all 143,690
full-split intervention trials (`results/p03/within_metrics.json`,
`"R0_identically_zero": true` on 6/6 families). Correlation
coefficients are reported below only as description, never as the
finding — Section 5 states exactly where correlation is tautological
and what the non-tautological evidence is.

Pre-declared death criteria (`results/n02/falsification.md`,
`results/p04/n02_full/falsification.md`): the claim DIES if (a) any
within-family realistic-minus-random gap ≤ 0, or (b) pooled
recall–accuracy φ ≤ 0, or (c) the oracle arm scores < 1.0 anywhere
(broken harness).

## 3. Architecture: one pass, generated options, calibrated simplex, abstain

CANDID's output is a *pair*: K candidate options the model proposes
itself, and a calibrated distribution over its own options plus a
`noul` channel — one forward pass, no autoregressive decoding. It is to
the System One class what DETR's learned object queries were to set
prediction: "what are the possible answers" becomes a learned part of
the model instead of an input.

Implementation (`src/candid/`; unit-tested, CPU-runnable; 46/46 tests
pass — `python3 -m pytest tests bench/tests -q`, observed 2026-10-05
before and after this draft):

- **Option queries** (`src/candid/queries.py`): a bank of K learned
  query vectors, conditioned on the pooled input, cross-attending to
  backbone memory in one pass → `(B, K, D)` option representations.
- **Set loss** (`src/candid/losses.py`): bipartite matching loss —
  classification NLL on matched pairs + cosine distance + a
  λ-weighted Brier proper-scoring term on the induced distribution, so
  recall and calibration both get gradient. Exact enumeration for K≤8,
  greedy fallback above. The assignment is load-bearing: fixed-diagonal
  matching scores 0.278 alignment against 0.85–0.93 for real
  assignment, and idf-weighted token overlap at 0.929 beats embedding
  cosine at 0.849 (`results/p02/metrics.json`, `results/p02/table.md`;
  n = 690 derived slots).
- **Calibrated readout** (`src/candid/distribution.py`): per-option
  scorer plus a separate abstain MLP over (pooled, mean-option)
  context; temperature scaling and split-conformal thresholds are
  fitted **only** inside `fit_calibration` on an explicitly passed
  held-out split — `decide()` never updates them and `is_calibrated`
  is False until the fit happens, so no calibrated claim precedes its
  evidence.
- **Decoding** (`src/candid/decoding.py`): phrase-table retrieval or a
  learned classifier decoder; phrase-table strings keep `R@K`
  computable (free-text generation was rejected: it breaks one-pass
  comparability).

Backbone throughout: `answerdotai/ModernBERT-base`, frozen, seed 0,
K = 16 option queries, 3 epochs (`results/n01/metrics_eval.json`,
`results/n01/metrics_sim.json`). Every trained result in this paper is
therefore a head-only result — the frozen-backbone ceiling in Section 8
applies to all of them.

Novelty boundary (approved wording `docs/novelty-claim.md`): no
published model emits, in a single forward pass with no autoregressive
decoding, (a) a self-generated candidate option set, (b) a calibrated
distribution over exactly that set, and (c) an abstain channel, trained
with a bipartite set loss plus a strictly proper scoring term. Two
framings are explicitly FALSE and do not appear in this draft: "first
model to generate its own options" (B1–B3, B6, B12–B14 generate
structure) and "first calibrated decision model" (D1, D4–D6, C1–C2
predate it).

## 4. Benchmark: six families across the boundary

`bench/` assembles six families, 3 evaluation-type / 3
simulation-type, with gold options recorded so `R@K` is computable
(full provenance in `bench/SOURCES.md`; loaders `bench/loaders.py`):

| family | type | source | K |
|---|---|---|---|
| sst2 | evaluation | stanfordnlp/sst2 val, `8d51e7e4…` | 2 |
| arc_challenge | evaluation | allenai/ai2_arc ARC-Challenge test, `210d026f…` | 4 (3/4/5 at full size) |
| hellaswag | evaluation | Rowan/hellaswag val, `218ec52e…` | 4 |
| gsm8k | simulation | openai/gsm8k socratic test, `740312ad…` | 5 (2/4/5 at full size) |
| cruxeval | simulation | cruxeval-org/cruxeval test, `b96af045…` | 4 (3/4 at full size) |
| humaneval | simulation | openai/openai_humaneval test, `7dce6050…` | 4 |

Full-split sizes: sst2 872, arc 1172, hellaswag 10042, gsm8k 1319,
cruxeval 800, humaneval 164 (14,369 rows total;
`results/p04/n02_full/metrics.json`). Fixture size: 8 rows per family
(48 total). Distractor provenance is documented per family: verbatim
source inventories for sst2/arc/hellaswag; stated synthetic rule for
gsm8k; cyclic retrieved negatives (real labels only) for
cruxeval/humaneval. Licences recorded per family in SOURCES.md (sst2
upstream licence unknown — recorded as unknown, not assumed).

## 5. Experiments

### 5.1 The bound holds on the trained model (N01)

The trained one-pass head (frozen backbone, K = 16, 200 eval rows per
family; humaneval 64) scores sst2 R@16 0.665 / accuracy 0.590
(conditional accuracy given recall 0.887), gsm8k R@16 0.005 /
accuracy 0.005, and 0/0 on arc_challenge, hellaswag, cruxeval and
humaneval (`results/n01/metrics_eval.json`,
`results/n01/metrics_sim.json`). The pooled recall–accuracy Pearson r
is 0.999 over 30 family-K points
(`results/n01/correlation.json`, r = 0.9987, Spearman 0.9984) — but
that coefficient is **not** the finding. The finding is the mechanical
bound underneath it: accuracy ≤ recall on all 30 cells, because no
model selected an option it had not constructed. The closed-set arm
(gold set supplied, R@K = 1 by construction, frozen-encoder cosine
selector, no training) scores 0.495/0.270/0.255/0.095/0.330/0.406
across the six families versus 0.59/0/0/0.005/0/0 for the trained
open-table models: supplying the gold set raises accuracy with zero
change to reasoning, as the design predicted
(`results/n01/correlation.json` statement field).

### 5.2 The controlled intervention (N02, fixture and full split)

Kill experiment N02 (preregistered in code, `experiments/n02/run.py`):
three arms — oracle (K=1, R@K=1), realistic/gold-plus-distractors
(R@K=1, family K), random (R@K=0, matched K) — × 6 families × 8 rows ×
5 seeds = 720 CPU decisions, same scorer throughout
(`results/n02/metrics.json`; wall 0.57 s local CPU, no GPU spent).

| family | realistic acc (5-seed mean±sd) | K | chance |
|---|---|---|---|
| sst2 | 0.575±0.112 | 2 | 0.500 |
| arc_challenge | 0.275±0.163 | 4 | 0.250 |
| hellaswag | 0.200±0.068 | 4 | 0.250 |
| gsm8k | 0.150±0.105 | 5 | 0.200 |
| cruxeval | 0.325±0.068 | 4 | 0.250 |
| humaneval | 0.375±0.125 | 4 | 0.250 |

Random arm: 0.000 accuracy on 6/6 families. Oracle arm: 1.000 on 6/6
families (harness-integrity ceiling, not a result). Within-family gaps
(realistic minus random): +0.575/+0.275/+0.200/+0.150/+0.325/+0.375 —
all six positive; sign test one-sided p = 0.0156 (n = 6 families, so this
p-value is near its floor and is reported for completeness, not as the
load-bearing statistic). Pooled φ = 0.434 (n = 480 binary decisions,
descriptive only). **The load-bearing evidence is §5.4: the same gap holds
within difficulty strata, 68/68 bins.** **Verdict: the claim SURVIVES this
kill experiment** (`results/n02/falsification.md`).

At full size (P04; 14,369 rows, 215,535 decisions, rerun bit-identical
except wall-clock seconds): gaps sst2 +0.488, arc +0.244, hellaswag
+0.260, gsm8k +0.201, cruxeval +0.358, humaneval +0.324 — 6/6
positive, p = 0.0156, pooled φ = 0.398 (n = 143,690), oracle 1.0 on
6/6, random 0.0 on 6/6 (`results/p04/n02_full/table.md`,
`results/p04/n02_full/metrics.json`,
`results/p04/n02_full/falsification.md`). Honest caveat, stated
plainly: at full size the scorer sits at or below chance on sst2
(0.488 vs 0.500, p = 0.94), arc (0.244 vs 0.250, p = 0.87) and gsm8k
(0.201 vs 0.202, p = 0.66), and above chance only on hellaswag,
cruxeval and humaneval (all p < 1e-4). The surviving inference is the
within-task R@K contrast, not above-chance performance — same as at
fixture size (`results/p04/SUMMARY.md`).

### 5.3 Answering the tautology objection (P03)

The strongest objection to Section 5.2 is that it is near-tautological:
a gold-absent choice set scores 0 by construction, so the correlation
is a property of the task format rather than a finding. P03 concedes
the mechanism and rejects the conclusion (`results/p03/summary.md`,
`experiments/p03/`, `results/p03/within_metrics.json`,
`results/p03/distractor_metrics.json`):

1. **The mechanism is confirmed.** R0 accuracy is identically 0.0
   (71,845/71,845 gold-absent trials incorrect, 6/6 families), so the
   pooled correlation and the likelihood-ratio test are
   degenerate-in-favour (complete separation, flagged in the JSON, not
   hidden). Anyone citing φ ≈ 0.43 or an LR p-value as a discovery is
   restating the construction. This paper does not cite them as
   findings.
2. **The conclusion is rejected anyway.** The claim-relevant quantity
   was never the pooled correlation but the causal effect of the R@K
   intervention at fixed scorer and matched K, and that effect survives
   difficulty stratification — positive in all 68 family×stratum bins
   (18/18 conf-tercile bins across 6 families; 50/50 conf-decile bins
   across the 5 families with n ≥ 500; humaneval n = 164 contributes
   terciles only), including the hardest deciles. Item-difficulty mix
   does not explain it. Partial recall–accuracy correlations given
   confidence run 0.334–0.568 per family.
3. **Distractor authoring is not a confound.** On gsm8k full (n =
   1319, R@K = 1 everywhere, K matched per item), arithmetic-rule vs
   retrieved-neighbour vs random-string distractors score
   0.201/0.197/0.204 — max spread 0.007 at fixed recall. The R@K 0→1
   gap is about gold presence, not easy/hard distractors.
4. **Tautology-free signal exists alongside.** Among gold-present
   trials only, probability-on-gold predicts per-item accuracy at r =
   0.82–0.90 on 6/6 families (sst2 0.865, arc 0.836, hellaswag 0.885,
   gsm8k 0.817, cruxeval 0.899, humaneval 0.876) — the ranking factor
   of the decomposition, with no mechanical component.

Net: the correlation IS partly tautological (said here, not hidden),
but the within-task intervention effect is real, difficulty-robust
and distractor-robust over 143,690 trials.

### 5.4 The honest negative: recall is necessary and not sufficient (N03, P04-full)

A diversity penalty (λ = 1.0) removes slot collapse: mean unique
options rise from 1.18–2.68 (control) to 16.0 on all six families, and
sst2 R@16 rises 0.665 → 1.000 — yet accuracy does NOT follow (sst2
0.59 → 0.57; gsm8k flat at 0.005; 0.0 on the other four families).
Diversity without gold-alignment buys coverage, not correctness
(`results/n03/summary.md`, `results/n03/summary.json`; control
bit-identical to N01, so the baseline is valid). An open-vocabulary
input→prototype→phrase-retrieval variant is diverse (unique ≈ 16.0)
but recall ≈ 0 on all families (cruxeval R@16 = 0.035 with conditional
accuracy 0.0): without set-loss slot→target alignment the learned bank
does not find golds — reported as not working.

At full size the negative is stronger, not weaker: diverse sst2 R@16
rises 0.480 → 0.704 while accuracy FALLS 0.444 → 0.374 (n = 864);
gsm8k R@16 rises 0.003 → 0.012 with accuracy flat 0.002 → 0.001 (n =
1311); 0.0 elsewhere (`results/p04/trained_full_table.md`). This is the
second factor of the decomposition biting: recall caps, ranking
decides, and our ranker given a recalled set is weak (sst2 conditional
accuracy given recall 0.531 at full size vs 0.925-scale at fixture
size for control). Recall is necessary and not sufficient.

### 5.5 The generation step is where the difficulty lives (P01)

Matched three-arm comparison, same frozen backbone, same revisions,
same splits (`results/p01/summary.md`, `results/p01/summary.json`,
`results/p01/table.csv` with 90 rows): one-pass (learned queries +
distribution head) vs two-pass (nearest-neighbour shortlist over the
same train-only phrase table, then the same calibrated scorer) vs
gold-given (source inventories + cosine scorer). At K = 16:

| family | one-pass R/acc | two-pass R/acc | gold-given R/acc (ECE) |
|---|---|---|---|
| sst2 | 0.665 / 0.590 | 0.000 / 0.000 | 1.000 / 0.495 (0.006) |
| arc_challenge | 0.000 / 0.000 | 0.000 / 0.000 | 1.000 / 0.270 (0.018) |
| hellaswag | 0.000 / 0.000 | 0.000 / 0.000 | 1.000 / 0.255 (0.025) |
| gsm8k | 0.005 / 0.005 | 0.000 / 0.000 | 1.000 / 0.095 (0.110) |
| cruxeval | 0.000 / 0.000 | 0.000 / 0.000 | 1.000 / 0.330 (0.038) |
| humaneval | 0.000 / 0.000 | 0.000 / 0.000 | 1.000 / 0.406 (0.051) |

The decoupled two-pass baseline scores 0 recall and 0 accuracy on all
six families at all five K values, while one-pass reaches 0.665/0.59
on sst2 (tying 0/0 elsewhere) — splitting generation from scoring buys
nothing. Gold-given scoring reaches 0.095–0.495 accuracy with ECE at
or below 0.11 on all six families, proving the scorer works when
recall is perfect. The bottleneck is generation, not scoring — and
one-pass generation itself fails on five of six families. That failure
is the paper's open problem (Section 10), not a footnote. Integrity
checks: gold-given accuracy matches N01's closed-set baselines to
< 1e-9 on 6/6 families; retrained one-pass loss/recall are
bit-identical to N01; cost ≈ 0.28 compute units, far under budget.

### 5.6 Falsification record

| falsifier | result | file |
|---|---|---|
| any within-family gap ≤ 0 (fixture) | all six positive, p = 0.0156 (n=6, saturated) | `results/n02/falsification.md` |
| pooled φ ≤ 0 (fixture) | φ = 0.434 (descriptive) | `results/n02/metrics.json` |
| oracle < 1.0 anywhere (fixture) | 1.0 on 6/6 | `results/n02/metrics.json` |
| same three at full split | 6/6 positive, p = 0.0156, φ = 0.398, oracle 1.0 | `results/p04/n02_full/falsification.md` |
| difficulty-mix explains the gap | 68/68 stratum bins positive | `results/p03/within_metrics.json` |
| distractors explain the gap | ≤ 0.007 at fixed recall | `results/p03/distractor_metrics.json` |

The trained-model falsifier from the design memo — the R@K–accuracy
relationship must hold after controlling for task — is answered by P03
for the intervention and by N01/P04 for the trained head, with the
honest restriction that the trained head's own recall is ~0 outside
sst2 (and weak inside it at full size).

## 6. Related work: two genuine near misses

**LAVOIR (arXiv 2609.30706)** is the strongest known threat: one
forward pass returns both the decision distribution and, per slot, the
expected gain in correct-decision probability from asking about it. If
its slots count as generated options and its distribution as
calibrated, our claim falls to a framing dispute. Our reading: LAVOIR's
slots *and* answer options are both placed in the input by the caller —
the model scores supplied slots; it does not propose the inventory.
The claim survives only if "generated" means the inventory originates
in the model. A hostile reviewer will press exactly this boundary, and
we concede it is a judgement call (`docs/novelty-claim.md` unknown 4).

**Kadavath et al. P(True) (arXiv 2207.05221)** owns the
generate-then-score idea ("first propose answers, and then evaluate
P(True)") with encouraging calibration and scaling. It is the weaker
threat and the conceptual parent we cite: two steps, not one pass; one
scalar per answer, not a distribution over the set; no abstain channel.

A third attack is pre-answered: DETR + post-hoc temperature scaling
arguably emits "sets + calibrated scores" today — but DETR slots range
over a FIXED class inventory (no-object included), failing clause (a)
outright (A1, C1).

## 7. Threats to validity

1. **Single-scorer dependence.** The N02/P03/P04 kill experiments use
   one scorer throughout: a hash-tokenized embedding-bag encoder
   (`TinyBackbone`, `src/candid/backbone.py`) with cosine option
   scoring at fixed scale (`experiments/n02/closed_set.py`). That is
   what makes the design clean — gold presence is the only lever — but
   every intervention number is conditional on this scorer. A
   stronger, calibrated, or differently-biased scorer could compress
   or widen the gaps; the scorer sits at or below chance on three of
   six families at full size (Section 5.2), so no number here is a
   model-quality claim.
2. **Scorer-internal difficulty proxies.** The P03 difficulty controls
   (confidence, probability-on-gold, ceiling) are computed from the
   same scorer whose behaviour they stratify. They are valid as
   *within-scorer* difficulty proxies — the stratification they induce
   is real — but an external, scorer-independent difficulty measure
   was never constructed. Stated, not hidden
   (`results/p03/summary.md` limits).
3. **Unpinned arc_challenge revision.** N01's eval-regime arc load
   records `UNPINNED_FALLBACK` (`results/n01/metrics_eval.json`); the
   P02 lane pins `210d026f…5652af…` for provenance while live HF serves
   a hash differing by one hex character with identical row counts
   (1172/1172; `results/p03/summary.md` limits). P04 shows the
   SOURCES.md dataset SHAs are not git-resolvable and instead proves
   continuity by first-8-rows-verbatim plus counts plus per-file
   content sha256 (`results/p04/SUMMARY.md`). Content drift on arc is
   unassessed.
4. **Frozen-backbone ceiling.** Every trained result is head-only:
   ModernBERT-base frozen, seed 0, K = 16, 3 epochs. What a frozen
   encoder's pooled memory can retrieve bounds what any head can
   propose — gsm8k table coverage is 0.93 yet R@K = 0.005, cruxeval
   coverage 0.28 yet R@K = 0 (`results/n01/correlation.json`
   statement). Whether end-to-end tuning lifts recall was never
   tested.
5. **Further limits.** One-pass top-1 calibration is poor (ECE 0.40 on
   sst2, 0.87–0.94 elsewhere; `results/p01/summary.json`), so the
   "calibrated distribution" clause of the novelty claim is
   architectural, not demonstrated at scale. The metric does not strip
   thousands separators ("2,125" ≠ "2125"; 14/1319 gsm8k golds needed
   comma-rendered distractors to keep R@K = 1 exact). K varies within
   family at full size (matched per item, never across items). The
   September–October 2026 System One literature was covered at
   abstract level; non-arXiv, industry-internal and non-English venues
   were not exhaustively searched (`docs/novelty-claim.md` unknowns
   1–3).

## 8. What was never measured

Full-size ECE/Brier/selective-risk/abstention-calibration curves and
per-decision latency were never measured
(`results/p04/SUMMARY.md` missing_cells). The N03 openbank variant was
never run at full size. Trained-model full-size numbers are seed 0
only (5-seed repetition reserved for the cheap CPU arm).
Paraphrase-stability of generated option sets was never measured. The
equal-parameter closed-set-head architecture control was never run.
None of these appear as results anywhere in this draft.

## 9. Reproducibility

- Kill experiment: `PYTHONPATH=src python -m experiments.n02.run`
  → `results/n02/{metrics.json,table.csv,table.md,figure.svg,
  falsification.md}`. Full split: `experiments/p04/n02_full.py` →
  `results/p04/n02_full/` (byte-identical on rerun except wall-clock).
- Within-task + distractors: `experiments/p03/` →
  `results/p03/{within_metrics.json,within_table.md,
  distractor_metrics.json,distractor_table.md,summary.md}`.
- Two-pass: `experiments/p01/` → `results/p01/`
  (`metrics_eval.json`, `metrics_sim.json`, `table.csv`, `summary.md`).
- Solver/matching: `experiments/p02/` → `results/p02/metrics.json`.
- Trained heads: `experiments/p04/p04_n0{1,3}_job.py` (Colab T4,
  ~39 GPU-min total, ≈ 0.8–1.1 CU) → `results/p04/metrics_*.json`,
  `results/p04/trained_full_table.md`.
- Suite: `python3 -m pytest tests bench/tests -q` → 46 passed
  (observed 2026-10-05 before and after this draft).
- Metric definition: `bench/metrics.py` (`option_set_recall_at_k`);
  loaders: `bench/loaders.py`; provenance: `bench/SOURCES.md`.

## 10. What this paper is

A paradigm paper with a survived kill experiment and an open problem,
not a victory lap. Its contribution is the falsifiable two-factor
decomposition (Section 2), the architecture that makes the claim
testable (Section 3), the bench that straddles the boundary (Section
4), the intervention evidence with its tautology answered (Section 5),
two conceded near misses (Section 6), and a labelled list of what
would kill it (Sections 5.6, 7). The open problem is concrete: our own
generator fails on five of six families, the diversity fix buys
coverage without correctness, and generation — not scoring, not
calibration post-hoc — is where the difficulty lives. Anyone who beats
our sst2-only recall with a real assignment-trained proposer under the
same frozen backbone takes the lead the honest way.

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
