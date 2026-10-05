| cost | solver | align acc (exact target recovery) | n | excess cost vs opt |
|---|---|---|---|---|
| exact | exact | 0.848 | 690 | 0.000 |
| exact | greedy | 0.623 | 690 | 0.183 |
| exact | fixed | 0.278 | 690 | 0.625 |
| cosine | exact | 0.849 | 690 | 0.000 |
| cosine | greedy | 0.748 | 690 | 0.024 |
| cosine | fixed | 0.278 | 690 | 0.437 |
| idf | exact | 0.929 | 690 | 0.000 |
| idf | greedy | 0.668 | 690 | 0.234 |
| idf | fixed | 0.278 | 690 | 0.587 |

| family | fixed ECE/Brier (C=inv) | selfgen ECE/Brier (K) | selfgen recall |
|---|---|---|---|
| sst2 | 0.332/0.369 (multi 0.332/0.738) | 0.332/0.369 | 1.000 |
| arc_challenge | 0.117/0.103 (multi 0.117/0.971) | 0.232/0.164 | 0.200 |
| hellaswag | 0.102/0.106 (multi 0.273/1.115) | 0.315/0.248 | 0.050 |
| gsm8k | 0.044/0.002 (multi 0.044/0.977) | 0.233/0.057 | 0.050 |
| cruxeval | 0.167/0.236 (multi 0.200/0.826) | 0.054/0.211 | 0.750 |
| humaneval | 0.055/0.184 (multi 0.136/0.981) | 0.091/0.207 | 0.500 |
