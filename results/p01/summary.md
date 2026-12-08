# P01 summary: two-pass baseline vs one-pass head (matched comparison)

Verdict: **One-pass is competitive — the decoupled two-pass baseline scores 0
recall and 0 accuracy on all six families at all five K values, while one-pass
reaches 0.665 recall / 0.59 accuracy on sst2 (and ties 0/0 elsewhere), so
splitting option generation from scoring buys nothing; but one-pass generation
itself fails on 5/6 families, and gold-given scoring (accuracy 0.095–0.495,
ECE <= 0.11) proves the scorer works when recall is perfect — the bottleneck
remains generation, not scoring.**

## What was built

Three arms, same frozen `answerdotai/ModernBERT-base` backbone, same dataset
revisions, same train/cal/eval split seeds and ranges as `experiments/n01`
(split logic copied verbatim, including cruxeval/humaneval same-subset cyclic
negatives and gsm8k comma-strip/comma rules):

- **one_pass**: N01 replication — learned option queries + distribution head
  (3 epochs, batch 32, lr 1e-4, K=16, seed 0), phrase-table decode, prob-ranked
  deduped sets, temperature + split-conformal fitted on the disjoint cal split.
- **two_pass**: pass one = nearest-neighbour shortlist over the input embedding
  against the SAME train-only phrase table (top-16, no training); pass two =
  the existing calibrated scorer (frozen-encoder cosine + temperature +
  split-conformal, same fitting code) over whatever set pass one produced.
  Scorer choice rationale: N01 itself uses frozen-encoder cosine as its
  closed-set scorer; the learned head MLP scores slot vectors only and cannot
  score foreign phrase sets without retraining (stated limitation, not a strawman).
- **gold_given**: source verbatim option inventories in source order +
  per-family cosine scorer (temperature + conformal fitted per family since
  native K differs: 2/4/4/5/4/4).

Per (family, arm, K in {1,2,4,8,16}): recall, accuracy (argmax within the
k-prefix), conditional accuracy given recall, top-1 ECE (10 equal-width bins),
top-1 Brier (mean (conf − correct)^2), abstention rate (singleton conformal
rule), n_hits, n. Full table: `table.csv` (90 rows) / `table.md`.

## Headline numbers (K=16; full per-K table in `table.csv`)

| family   | one-pass R/acc | two-pass R/acc | gold-given R/acc (ECE) |
|----------|----------------|----------------|------------------------|
| sst2     | 0.665 / 0.590  | 0.000 / 0.000  | 1.000 / 0.495 (0.006)  |
| arc      | 0.000 / 0.000  | 0.000 / 0.000  | 1.000 / 0.270 (0.018)  |
| hellaswag| 0.000 / 0.000  | 0.000 / 0.000  | 1.000 / 0.255 (0.025)  |
| gsm8k    | 0.005 / 0.005  | 0.000 / 0.000  | 1.000 / 0.095 (0.110)  |
| cruxeval | 0.000 / 0.000  | 0.000 / 0.000  | 1.000 / 0.330 (0.038)  |
| humaneval| 0.000 / 0.000  | 0.000 / 0.000  | 1.000 / 0.406 (0.051)  |

- Two-pass temperature fit hit the upper bound T=20.0 on both regimes
  (proposer candidates carry no signal about gold position); conformal qhat
  0.9375 → abstention rate 1.0 everywhere; its low ECE (~0.063) is trivial
  (uniform ~6% confidence, 0% correct), not useful uncertainty.
- One-pass ECE is poor (0.40 sst2, 0.87–0.94 elsewhere): temperature fitted on
  slot-index labels does not calibrate top-1 correctness confidence.
- humaneval arm-C temperature hit the lower bound T=0.05 (cal n=20) — small-cal
  caveat, accuracy unaffected (temperature is monotonic for argmax).

## Verification (all from this lane's own artifacts)

- **V1 (scorer integrity)**: gold-given accuracy at covering K equals N01's
  committed `closed_set_baseline_acc` to <1e-9 on 6/6 families
  (0.495/0.270/0.255/0.095/0.330/0.40625). Asserted in-job; harness is sound.
- **V2 (one-pass replication)**: retrained one-pass loss curves and recall@16
  are bit-identical to committed `results/n01` (eval loss
  6.7893/6.2570/6.1950, T=2.434/qhat=0.8575; sim loss 9.7216/8.7924/8.7367,
  T=1.660/qhat=0.8617); recall@16 matches 0.665/0/0/0.005/0/0 exactly.
- Revisions used: eval regime sst2 `8d51e7e4…`, arc `UNPINNED_FALLBACK` (same
  fallback N01 hit), hellaswag `218ec52e…`; sim regime gsm8k `740312ad…`,
  cruxeval `b96af045…`, humaneval `7dce6050…` — all pinned as N01.
- Convergent evidence: N03-openbank (input→prototype→phrase retrieval) also got
  ~0 recall on all families; pure input-similarity proposal is dead twice over.

## Cost and provenance

- Colab jobs (T4, `--auth adc`, proxy bypassed): `p01eval` wall 490.3 s,
  `p01sim` wall 369.0 s → ~859 s ≈ 0.24 h × 1.19 CU/h ≈ **0.28 CU (estimate)**,
  far under the 30 CU cap. Both sessions stopped; no p01 session remains.
- Reproduce: `python3 experiments/p01/analyze.py results/p01/metrics_eval.json
  results/p01/metrics_sim.json results/p01` (local CPU) after re-running
  `p01_job.py --regime eval|sim` on a T4 VM.
- Negative result reported in the same voice as a positive one: two-pass fails
  everywhere, including sst2 where table coverage is 100%.
