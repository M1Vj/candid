# Stage 3 / H4: Dual-Certified Open-Set Calibration Across All 6 Families (alpha=0.10)

| family | status | source | proposal_recall | top1_accuracy | miss_auroc | os_crc_marg_risk_0.10 | os_crc_cond_risk_0.10 | os_crc_ans_rate_0.10 | maxprob_ans_rate_0.10 | closed_cp_marg_risk_0.10 | os_ltt1d_cond_risk_0.10 | os_ltt1d_vacuous | os_ltt2d_cond_risk_0.10 | os_ltt2d_vacuous | ans_gain_delta | ans_gain_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sst2 | MEASURED | stage3b_generative | 0.9398 | 0.9352 | 0.6115 | 0.0648 | 0.0648 | 1.0000 | 1.0000 | 0.0567 | 0.0470 | false | null | true | 0.0000 | 1.0000 |
| arc_challenge | MEASURED | stage3b_generative | 0.2732 | 0.2062 | 0.5711 | 0.0808 | 0.6104 | 0.1323 | 0.1314 | 0.4622 | null | true | null | true | 0.0009 | 0.2638 |
| hellaswag | MEASURED | stage3b_generative | 0.0413 | 0.0140 | 0.4129 | 0.0447 | 0.9853 | 0.0453 | 0.1067 | 0.4447 | null | true | null | true | -0.0613 | 1.0000 |
| gsm8k | MEASURED | stage3b_generative | 0.9001 | 0.7994 | 0.8665 | 0.1281 | 0.1393 | 0.9199 | 0.8909 | 0.1213 | 0.0154 | false | 0.0129 | false | 0.0290 | 0.0002 |
| cruxeval | MEASURED | stage3b_generative | 0.2850 | 0.2325 | 0.7372 | 0.1700 | 0.4964 | 0.3425 | 0.3425 | 0.6550 | null | true | null | true | 0.0000 | 1.0000 |
| humaneval | MEASURED | stage3b_generative | 0.8810 | 0.7976 | 0.5899 | 0.0476 | 0.1250 | 0.3810 | 0.4286 | 0.0476 | null | true | null | true | -0.0476 | 0.9801 |
