# PORTFOLIO.md — Vj Mabansag, AI/ML research artifacts

Two independent projects. Both are measured, pre-registered or critically reviewed, reproducible from a clean clone, and honest about what they do not show.


## 1. CANDID — option-generating decision models

`github.com/M1Vj/candid` · Apache-2.0 · 46 tests · paper in `docs/paper.md`

**The problem.** Closed-set decision models (TypeSafe's Jev, and the open Apache-2.0 JEV/KEV family that followed) must be handed the answer options. The vendor documents this; the independent literature attacks it by *composing* closed-set calls rather than removing it.

**What I built.** A model whose output is a pair — a set of K candidate options it proposes itself, plus a calibrated distribution over its own options and an abstain channel — in one forward pass. DETR-style learned queries, an exact bipartite assignment solved with scipy, a strictly proper scoring term, and temperature plus conformal fitting confined to a held-out split.


### Measured results

| Quantity | Value | Source |
|---|---|---|
| Accuracy ≤ option-set recall, trained cells | 30 of 30 | `results/n01/correlation.json` |
| Pooled recall–accuracy correlation | r = 0.999 (descriptive; gold-absent options cannot yield a correct choice) | `results/n01/correlation.json` |
| Within-family R@K 0→1 gap, 6 families | all positive, sign p = 0.015625 | `results/n02/falsification.md` |
| Same at full split | 14,369 rows, 215,535 decisions across three arms; 6/6 family gaps positive (one-sided sign test p = 0.015625). Descriptive φ = 0.398 for the two-arm contrast (143,690 decisions) | [Full-split metrics](https://github.com/M1Vj/candid/blob/ba6879c6cbe0b3950ecbbfd47f1a06e0663cc3c4/results/p04/n02_full/metrics.json) |
| Stratified by scorer confidence | Gold-present accuracy exceeded gold-absent accuracy in 18/18 confidence terciles across six families and 50/50 confidence deciles across five eligible families (143,690 trials total) | [Per-bin aggregates](https://github.com/M1Vj/candid/blob/ba6879c6cbe0b3950ecbbfd47f1a06e0663cc3c4/results/p03/within_metrics.json) |
| Ranking quality given gold present | r = 0.82–0.90 between each item's mean probability assigned to the correct option and its mean accuracy across five seeds in the gold-present arm | [Within-task summary](https://github.com/M1Vj/candid/blob/ba6879c6cbe0b3950ecbbfd47f1a06e0663cc3c4/results/p03/summary.md#1-within-task-item-level-prediction-full-splits-per-family) |
| Distractor authoring effect at fixed recall | ≤ 0.007 accuracy | `results/p03/distractor_metrics.json` |
| Two-pass propose-then-score baseline | 0 recall / 0 accuracy, 6/6 families | `results/p01/summary.md` |
| Gold-given scorer (perfect construction) | 0.095–0.495 acc, ECE ≤ 0.11 | `results/p01/summary.md` |
| Bipartite assignment vs fixed diagonal | 0.848 vs 0.278 exact target recovery with the same exact-cost objective | [P02 alignment table](https://github.com/M1Vj/candid/blob/ba6879c6cbe0b3950ecbbfd47f1a06e0663cc3c4/results/p02/table.md) |

### What I found that I did not expect

1. **Recall is necessary but not sufficient.** A diversity penalty fixed slot collapse completely (1.2→16.0 unique options, sst2 recall to 1.0) and accuracy *did not move*. At full split it made things worse: recall 0.480→0.704 while accuracy 0.444→0.374. Construction alone is not the win; construction plus alignment is.

2. **Splitting generation from scoring buys nothing.** A decoupled proposer plus scorer scores zero everywhere, including the family with 100% option-table coverage. The one-pass claim is about capability, not compression.

3. **A solver bug was hiding in my own code.** The bipartite assignment asserted `n <= m` and crashed whenever slots outnumbered targets, so only the K=T=2 case had ever been exercised — every K=16 number up to that point used a greedy approximation. Fixed, with a test proving exact and brute-force agreement over 200 random matrices.

4. **My own generator fails on five of six families, and that is the paper's open problem.** Diagnosing why is the contribution I am handing on.


## 2. PARSEC — calibrated abstention under paraphrase attack

`github.com/M1Vj/parsec` · Apache-2.0 · paper draft in `docs/paper/`

**The problem.** The AI-text-detection literature reports accuracy and AUROC, which hides the two properties that decide whether a detector is safe to deploy: whether its probabilities mean anything, and whether it knows when to shut up. Data attribution research had already shown detectors are biased against non-native English writers and that two universities disabled theirs.

**What I built.** A [pre-registered measurement study](https://github.com/M1Vj/parsec/blob/8c8929a62a798471a3c02739edf272eb8a9fc11f/docs/RESULTS.md) on a slice of the RAID training split. It reports debiased expected calibration error (ECE), Brier score and its decomposition, and selective risk at matched false-positive rates alongside AUROC.


### Measured results

- Across three temperature-scaled ModernBERT seeds, AUROC was 1.000 on clean text and 0.998–1.000 under paraphrase, while debiased ECE rose in all three matched comparisons. The study report says the intervals for selective-risk and true-positive-rate differences included zero, but [how those intervals were computed remains unverified](https://github.com/M1Vj/parsec/issues/28). These intervals do not establish whether selective risk or true-positive rate changed. See the [historical aggregate results](https://github.com/M1Vj/parsec/blob/8c8929a62a798471a3c02739edf272eb8a9fc11f/results/by_cell.json).
- Across three prompt wordings on the pooled evaluation slice, zero-shot KEV (`jaredpalmer/kev-0.8b`) had AUROC 0.397–0.485 and a true-positive rate of zero at the target 1% false-positive rate.
- The [study report](https://github.com/M1Vj/parsec/blob/8c8929a62a798471a3c02739edf272eb8a9fc11f/docs/RESULTS.md) documents the bootstrap intervals, small-sample limits, and deviations from preregistration.


### What I found that I did not expect

**Calibration can worsen while ranking holds.** Under paraphrase, ModernBERT still ranked examples well, but its probability estimates were less well calibrated. AUROC alone would have missed that degradation. This is why the study reports calibration and selective risk alongside discrimination.


## Engineering and rigor, beyond the two papers

- **Pre-registration before results.** The study plan specified estimators, bin counts, seeds, thresholds and operating points before evaluation; the PARSEC report records deviations from that plan.
- **Deterministic reporting.** Tables, figures and JSON summaries are pure functions of prediction files; a re-render is byte-identical, verified on both projects.
- **Real solver, real bug.** scipy's exact assignment with a tested greedy fallback, and a test proving the two agree on small cases.
- **Verified provenance.** Every dataset revision, licence and observed schema recorded with the endpoint that confirmed it; three wrong arXiv identifiers I had memorised were caught and corrected before citation.
- **Adversarial process.** An independent critic tried to kill each design and a red-team lane attacked the finished package; two objections were adopted into the framing rather than argued away.


## Resume bullets

Short form, three lines:

- **Built CANDID**, an open-source (Apache-2.0) decision model that generates its own answer options and returns a calibrated distribution over them in one forward pass; showed across 6 task families and 143,690 trials that accuracy is capped by option-set recall, that the effect survives difficulty stratification, and that recall without slot alignment actively hurts.
- **Ran PARSEC**, a pre-registered study of AI-text detectors under paraphrase attack, finding that a ModernBERT detector kept high AUROC while its calibration worsened across three seeds on the evaluated slice.
- **Research engineering:** exact bipartite assignment, conformal abstention, proper scoring rules, deterministic byte-identical reporting, and reproducible artifacts on GPU and Apple Silicon.


One-line versions for a tight résumé:

- Designed and open-sourced an option-generating calibrated decision model; proved its accuracy ceiling is set by option construction, quantified across 6 benchmark families.
- Pre-registered and ran a study in which paraphrase worsened ModernBERT’s calibration while AUROC stayed high on the evaluated slice.


## Honest limitations, stated up front

- CANDID's generator does not yet beat a phrase table on five of six families. The diagnosis is published; the fix is not.
- One frozen backbone (ModernBERT-base), one scorer family, six task families. The decomposition is claimed only inside that scope.
- The `arc_challenge` revision could not be pinned; its content is SHA-256 recorded per file instead, and that is disclosed in the paper's threats section.
- PARSEC’s small evaluation slice covers abstracts from human writers and one generator family. The [planned non-native-English control was not collected](https://github.com/M1Vj/parsec/blob/8c8929a62a798471a3c02739edf272eb8a9fc11f/docs/cards/dataset-card.md#L58-L70); this study does not establish detector fairness for non-native English writers.
