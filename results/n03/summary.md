# N03 summary: open-vocabulary option retrieval

| family | variant | unique | R@1 | R@2 | R@4 | R@8 | R@16 | acc | cond-acc | ceiling |
|---|---|---|---|---|---|---|---|---|---|---|
| sst2 | control | 1.18 | 0.590 | 0.665 | 0.665 | 0.665 | 0.665 | 0.590 | 0.887 | 0.495 |
| sst2 | diverse | 16.00 | 0.570 | 1.000 | 1.000 | 1.000 | 1.000 | 0.570 | 0.570 | 0.495 |
| sst2 | openbank | 16.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | null | 0.495 |
| arc_challenge | control | 2.20 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | null | 0.270 |
| arc_challenge | diverse | 16.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | null | 0.270 |
| arc_challenge | openbank | 16.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | null | 0.270 |
| hellaswag | control | 2.67 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | null | 0.255 |
| hellaswag | diverse | 16.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | null | 0.255 |
| hellaswag | openbank | 15.99 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | null | 0.255 |
| gsm8k | control | 1.48 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 0.005 | 1.000 | 0.095 |
| gsm8k | diverse | 16.00 | 0.005 | 0.005 | 0.010 | 0.010 | 0.010 | 0.005 | 0.500 | 0.095 |
| gsm8k | openbank | 15.99 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | null | 0.095 |
| cruxeval | control | 1.53 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | null | 0.330 |
| cruxeval | diverse | 16.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | null | 0.330 |
| cruxeval | openbank | 16.00 | 0.000 | 0.020 | 0.030 | 0.035 | 0.035 | 0.000 | 0.000 | 0.330 |
| humaneval | control | 1.89 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | null | 0.406 |
| humaneval | diverse | 16.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | null | 0.406 |
| humaneval | openbank | 16.00 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | null | 0.406 |

## control: Bit-identical replication of n01 (loss, recall, accuracy, unique all match): the comparison baseline is valid.

## diverse: Slot collapse is removed (mean unique 16.0 on all six families vs 1.18-2.68 for control) and sst2 recall@16 rises 0.665->1.0, but accuracy does NOT follow (sst2 0.59->0.57; gsm8k flat at 0.005; 0.0 on arc/hellaswag/cruxeval/humaneval). Diversity without gold-alignment buys coverage, not correctness.

## openbank: Honest failure: input->learned-prototype->phrase retrieval is diverse (unique ~16.0) but recall is ~0 on all families (cruxeval R@16=0.035 with conditional accuracy 0.0). Without the set-loss slot->target alignment, the learned bank does not find golds. Reported plainly as not working.

