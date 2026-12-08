# Stage 0 / H1: CANDID-Firewall Paradox Resolution & Closed-Set Results

| regime | family | variant | seed | n_eval | recall | accuracy | acc_ci95_low | acc_ci95_high | ece | brier | os_crc_marg_risk_0.10 | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0-Closed | arc_challenge | candid_firewall | 0 | 1164 | null | 0.4888 | 0.4597 | 0.5180 | 0.0598 | 0.6349 | 0.1332 | MEASURED |
| 0-Closed | arc_challenge | k1_baseline | 0 | 1164 | null | 0.4373 | 0.4085 | 0.4663 | 0.0377 | 0.6724 | 0.1263 | MEASURED |
| 0-Closed | sst2 | candid_firewall | 0 | 864 | null | 0.9213 | 0.9013 | 0.9384 | 0.0307 | 0.1191 | 0.0729 | MEASURED |
| 0-Closed | sst2 | k1_baseline | 0 | 864 | null | 0.9456 | 0.9283 | 0.9598 | 0.0177 | 0.0938 | 0.0509 | MEASURED |
| 0-Closed | sst2 | wo_amcl | 0 | 864 | null | 0.9444 | 0.9270 | 0.9588 | 0.0311 | 0.0929 | 0.0556 | MEASURED |
| 0-Closed | sst2 | wo_stop_grad | 0 | 864 | null | 0.9213 | 0.9013 | 0.9384 | 0.0299 | 0.1260 | 0.0729 | MEASURED |
| 0-PhraseTable | sst2 | candid_firewall_k1 | 0 | 864 | 0.8090 | 0.8090 | 0.7812 | 0.8347 | null | null | 0.1296 | MEASURED |
| 0-PhraseTable | sst2 | candid_firewall_k8 | 0 | 864 | 1.0000 | 0.7419 | 0.7113 | 0.7708 | null | null | 0.1308 | MEASURED |
| 0-PhraseTable | sst2 | phase1_control | 0 | 864 | 0.4907 | 0.4907 | 0.4569 | 0.5246 | null | null | 0.2257 | MEASURED |
| 0-PhraseTable | sst2 | phase1_diverse | 0 | 864 | 1.0000 | 0.5093 | 0.4754 | 0.5431 | null | null | 0.0660 | MEASURED |
| 0-PhraseTable | sst2 | wo_stop_grad_k8 | 0 | 864 | 1.0000 | 0.7998 | 0.7715 | 0.8260 | null | null | 0.1019 | MEASURED |
