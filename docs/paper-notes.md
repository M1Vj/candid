# Paper notes — number traceability for docs/paper.md (final draft, 2026-10-05)

Every number in the final draft traces to one of these frozen files.
No number was invented; unmeasured quantities are listed at the end.

## N01 — trained one-pass head (frozen ModernBERT-base, K=16, seed 0, 3 epochs)
- sst2 R@16 0.665 / acc 0.59 / cond 0.8872 → `results/n01/metrics_eval.json` (per_family.sst2.at_k.16)
- arc 0/0, hellaswag 0/0 → `results/n01/metrics_eval.json`
- gsm8k R@16 0.005 / acc 0.005 / cond 1.0; cruxeval 0/0; humaneval (n=64) 0/0 → `results/n01/metrics_sim.json`
- pooled Pearson 0.9987 (r=0.9987201895188733), Spearman 0.9984, n=30, bound 30/30 → `results/n01/correlation.json` (draft rounds to 0.999)
- closed-set baselines 0.495/0.27/0.255/0.095/0.33/0.40625 → `results/n01/metrics_eval.json` + `results/n01/metrics_sim.json` (closed_set_baseline_acc)
- table coverage gsm8k 0.925 / cruxeval 0.28 with R@K 0.005/0 → `results/n01/metrics_sim.json` (leak_audit) + `results/n01/correlation.json` statement

## N02 — kill experiment, fixture (8 rows/family, 5 seeds, 720 decisions)
- realistic acc 0.575/0.275/0.200/0.150/0.325/0.375; gaps +0.575/+0.275/+0.200/+0.150/+0.325/+0.375; p=0.015625; φ=0.434 (n=480); oracle 1.0; random 0.0 → `results/n02/metrics.json`, `results/n02/falsification.md`

## P04 — full split (14,369 rows; 215,535 decisions; rerun bit-identical)
- sizes 872/1172/10042/1319/800/164; gaps 0.4883/0.2439/0.2597/0.2005/0.3583/0.3244; p=0.0156; φ=0.398 (n=143690); oracle 1.0; random 0.0 → `results/p04/n02_full/metrics.json`, `results/p04/n02_full/table.md`, `results/p04/n02_full/falsification.md`
- scorer at/below chance sst2/arc/gsm8k (p 0.94/0.87/0.66), above on hellaswag/cruxeval/humaneval (p<1e-4) → `results/p04/SUMMARY.md`
- trained control full: sst2 R@16 0.480/acc 0.444 (n=864); gsm8k R@16 0.003/acc 0.002 (n=1311); 0 elsewhere → `results/p04/trained_full_table.md`
- trained diverse full: sst2 R@16 0.704/acc 0.374; gsm8k R@16 0.012/acc 0.001; unique 16.0 everywhere; sst2 cond-acc 0.531 → `results/p04/trained_full_table.md`, `results/p04/metrics_eval_diverse.json`
- eval ranges offset-8 (864/1164/10034/1311); cruxeval 400/360/40; humaneval 84/60/20; ~39 GPU-min ≈0.8–1.1 CU → `results/p04/SUMMARY.md`

## P03 — tautology answer (143,690 trials = 2·n·5)
- R0 identically 0 (71,845/71,845; 6/6 families); LR complete separation (do not cite p); partial r 0.334–0.568 → `results/p03/within_metrics.json`, `results/p03/summary.md`
- terciles 18/18 positive; deciles 50/50 positive (humaneval n=164 terciles only) = 68/68 bins → `results/p03/within_metrics.json` (packet said 60/60; file count 68/68 governs)
- pgold~ceiling r: sst2 0.865, arc 0.836, hellaswag 0.885, gsm8k 0.817, cruxeval 0.899, humaneval 0.876 → `results/p03/within_metrics.json`
- distractors arithmetic 0.201 / retrieved 0.197 / randomstr 0.204; max spread 0.0068→0.007 at fixed R@K=1 → `results/p03/distractor_metrics.json`

## N03 — diversity negative, fixture
- control unique 1.18/2.20/2.675/1.48/1.53/1.89; diverse 16.0 all six; sst2 R@16 0.665→1.0 acc 0.59→0.57; gsm8k R@16 0.005→0.01 acc flat 0.005; openbank R≈0 (cruxeval R@16 0.035, cond 0.0); control bit-identical to N01 → `results/n03/summary.md`, `results/n03/summary.json`

## P01 — two-pass baseline (90-row table; ~0.28 CU)
- two-pass 0/0 all six families all five K; one-pass sst2 0.665/0.59, 0/0 elsewhere → `results/p01/summary.json`, `results/p01/summary.md`
- gold-given acc 0.495/0.270/0.255/0.095/0.330/0.406 (range 0.095–0.495); ECE 0.006/0.018/0.025/0.110/0.038/0.051 (≤0.11) → `results/p01/summary.md` table, `results/p01/summary.json`
- two-pass T=20.0 bound, abstention 1.0, trivial ECE ~0.063; one-pass ECE 0.404 sst2 / 0.87–0.94 elsewhere; humaneval gold T=0.05 lower bound (cal n=20); V1 <1e-9, V2 bit-identical → `results/p01/summary.md`, `results/p01/metrics_eval.json`

## P02 — solver is load-bearing (n=690 derived slots)
- exact-solver alignment: exact-cost 0.848, cosine 0.849, idf 0.929; greedy 0.623/0.748/0.668; fixed-diagonal 0.278 all three → `results/p02/metrics.json`, `results/p02/table.md`

## Suite
- 46 passed before and after this draft → `python3 -m pytest tests bench/tests -q` (observed 2026-10-05)

## Never measured (stated as such in draft §8)
- full-size ECE/Brier/selective-risk/abstention curves/latency; N03-openbank at full size; per-seed trained repeats at full size (seed 0 only); paraphrase stability; equal-parameter closed-set-head control → `results/p04/SUMMARY.md` missing_cells + design memo checklist
