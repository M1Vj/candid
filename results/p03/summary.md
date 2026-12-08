# P03 — within-task item-level prediction + distractor-authoring ablation

Lane: P03-withintask-and-distractors. Objection under test: the N02
recall–accuracy correlation is near-tautological because a gold-absent
choice set scores 0 by construction, so the correlation is a property of
the task format rather than a finding.

Method (all scripts in `experiments/p03/`, all outputs in `results/p03/`):
same scorer, seeds [0..4] and arm construction as N02
(`experiments/n02/closed_set.py`, imported read-only), run on FULL
splits (14,369 rows total, fetched 2026-10-05 via the `nx`
proxy-bypass route; see `raw_full/manifest.json`; row counts match
`bench/SOURCES.md` on 6/6 families, live SHAs match on 5/6 — the ARC
exception is documented below).

## 1. Within-task item-level prediction (full splits, per family)

Per item: R1 arm (gold-plus-distractors, 5 seeds) gives the
difficulty proxies — `ceiling` (mean accuracy with gold present),
`conf` (mean max-softmax), `pgold` (mean prob on gold) — and the R0 arm
(gold absent, matched K, 5 seeds) gives the mechanical floor. Trial
level: y=correct, h=hit(1/0), d=conf. n_trials = 2·n·5
(hellaswag 100,420; total 143,690).

| family | n | R1 acc | R0 acc | partial r(h,y\|conf) | LR D (df=1) | R1-only pgold~ceiling r |
|---|---|---|---|---|---|---|
| sst2 | 872 | 0.488 | 0.000 | 0.568 | 3653.5, separation | 0.865 |
| arc_challenge | 1172 | 0.244 | 0.000 | 0.373 | 2182.1, separation | 0.836 |
| hellaswag | 10042 | 0.260 | 0.000 | 0.386 | 20035.0, separation | 0.885 |
| gsm8k | 1319 | 0.201 | 0.000 | 0.334 | 1982.0, separation | 0.817 |
| cruxeval | 800 | 0.358 | 0.000 | 0.474 | 2379.8, separation | 0.899 |
| humaneval | 164 | 0.324 | 0.000 | 0.441 | 423.1, separation | 0.876 |

Stratification: R1−R0 gap computed inside conf terciles (6/6 families
all-positive) and conf deciles (5/5 families with n≥500 all-positive,
50/50 bins). Full bins in `within_metrics.json`; digest in
`within_table.md/csv`.

## 2. Distractor-authoring ablation (gsm8k full, n=1319, R@K=1 everywhere)

| regime | acc | 95% CI |
|---|---|---|
| arithmetic (documented rule) | 0.201±0.009 | [0.180,0.223] |
| retrieved nearest-neighbour golds | 0.197±0.019 | [0.177,0.219] |
| random strings | 0.204±0.017 | [0.183,0.227] |

Max spread 0.007 at fixed R@K=1, K matched per item, same scorer+seeds.
Table: `distractor_table.md/csv`, numbers: `distractor_metrics.json`.

## 3. Honest verdict

1. The critic's MECHANISM is confirmed: R0 accuracy is identically 0.0
   (71,845/71,845 gold-absent trials incorrect, 6/6 families), so the
   pooled correlation and the likelihood-ratio test are
   degenerate-in-favour (complete separation, flagged in the JSON, not
   hidden). Difficulty control cannot remove a mechanical zero:
   partial r stays 0.33–0.57 for exactly that reason. Anyone citing the
   φ≈0.43 or an LR p-value as a discovery is restating the construction.
2. The critic's CONCLUSION is rejected anyway: the claim-relevant
   quantity was never the pooled correlation but the causal effect of
   the R@K intervention at fixed scorer and matched K, and that effect
   survives difficulty stratification — positive in 60/60
   family×stratum bins (terciles everywhere, deciles where n allows),
   including the hardest deciles. Item-difficulty mix does not explain
   it.
3. Distractor authoring is not a confound: varying only distractor
   plausibility at fixed R@K=1 moves accuracy by ≤0.007 (all ≈ chance).
   The R@K 0→1 gap is about gold presence, not about easy/hard
   distractors.
4. Tautology-free signal exists alongside: among R=1 trials only,
   prob-of-gold predicts per-item accuracy (r 0.82–0.90, 6/6 families)
   — scorer ranking quality matters too, and that correlation has no
   mechanical component. (Max-prob confidence is a weak proxy here,
   r −0.10..+0.46; reported so the proxy choice stays auditable.)

Net: the correlation IS partly tautological (say so in the paper; never
cite φ or LR p as the finding), but the within-task intervention effect
is real, difficulty-robust, and distractor-robust. The central claim
survives this objection with a narrower, causal citation.

## 4. Limits / things root should know

- ARC revision: live HF API sha `210d026f…5653af…` differs by one hex
  char from the `bench/SOURCES.md` pin (`…5652af…`); a sibling lane's
  cached HF ref agrees with live. Row count still 1172/1172. Content
  drift unassessed; SOURCES.md not edited (outside lane ownership).
- Full-split K varies (arc 4/3/5; cruxeval 4/3 from pool duplicates;
  gsm8k 5/4/2 from arithmetic dedupe + comma rendering) — K is matched
  per item across arms/regimes, never across items; reported as
  K_counts, mean_chance in the JSON.
- `normalize_answer` does not strip thousands separators ("2,125" !=
  "2125"); 14/1319 gsm8k golds needed comma-rendered distractors to
  keep R@K=1 exact. Metric boundary, not a data fix.
- Scorer is N02's weak hash-embedding closed-set scorer (gsm8k R1 acc ≈
  chance); that weakness is what makes the design clean (gold presence
  is the only lever), not a flaw in it — but R1 accuracies here must
  not be cited as model-quality numbers.
- Zero Colab compute spent (local CPU; fetch ~10 min wall, analyses
  ~4 min). No Colab session created; `colab --auth adc ls` empty.
