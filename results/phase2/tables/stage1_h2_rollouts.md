# Stage 1 / H2: Matched 7.62B Step-Count & AR Best-of-8 Rollouts

| family | system | steps_per_block | d5p4 | seed | n | r_at_8 | r_at_8_ci95_low | r_at_8_ci95_high | top1_conf | top1_maj | mean_unique | status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cruxeval | dream_base_d5p4 | 8 | true | 0 | 114 | 0.0965 | 0.0492 | 0.1661 | 0.0351 | 0.0263 | 7.5700 | MEASURED |
| humaneval | dream_base_d5p4 | 4 | true | 0 | 84 | 0.2738 | 0.1821 | 0.3820 | 0.1905 | 0.1071 | 7.8210 | MEASURED |
| humaneval | dream_base_d5p4 | 8 | true | 0 | 84 | 0.3690 | 0.2663 | 0.4813 | 0.2024 | 0.1548 | 7.7380 | MEASURED |
| arc_challenge | qwen25_vllm_ar_bo8 | null | false | 0 | 1164 | 0.0421 | 0.0313 | 0.0553 | 0.0301 | 0.0292 | 3.7370 | MEASURED |
| arc_challenge | qwen25_vllm_ar_bo8 | null | false | 1 | 1164 | 0.0421 | 0.0313 | 0.0553 | 0.0292 | 0.0309 | 3.7150 | MEASURED |
| arc_challenge | qwen25_vllm_ar_bo8 | null | false | 2 | 1164 | 0.0395 | 0.0291 | 0.0524 | 0.0292 | 0.0318 | 3.7230 | MEASURED |
| cruxeval | qwen25_vllm_ar_bo8 | null | false | 0 | 400 | 0.2850 | 0.2412 | 0.3320 | 0.2375 | 0.2375 | 2.3350 | MEASURED |
| cruxeval | qwen25_vllm_ar_bo8 | null | false | 1 | 400 | 0.2750 | 0.2318 | 0.3216 | 0.2375 | 0.2375 | 2.4250 | MEASURED |
| cruxeval | qwen25_vllm_ar_bo8 | null | false | 2 | 400 | 0.2825 | 0.2389 | 0.3294 | 0.2400 | 0.2450 | 2.3930 | MEASURED |
| gsm8k | qwen25_vllm_ar_bo8 | null | false | 0 | 1311 | 0.9001 | 0.8826 | 0.9158 | 0.7590 | 0.8047 | 2.2070 | MEASURED |
| gsm8k | qwen25_vllm_ar_bo8 | null | false | 1 | 1311 | 0.8924 | 0.8744 | 0.9087 | 0.7582 | 0.8055 | 2.1880 | MEASURED |
| gsm8k | qwen25_vllm_ar_bo8 | null | false | 2 | 1311 | 0.8917 | 0.8736 | 0.9080 | 0.7597 | 0.8002 | 2.2430 | MEASURED |
| hellaswag | qwen25_vllm_ar_bo8 | null | false | 0 | 1500 | 0.0000 | 0.0000 | 0.0025 | 0.0000 | 0.0000 | 7.7430 | MEASURED |
| hellaswag | qwen25_vllm_ar_bo8 | null | false | 1 | 1500 | 0.0000 | 0.0000 | 0.0025 | 0.0000 | 0.0000 | 7.7220 | MEASURED |
| hellaswag | qwen25_vllm_ar_bo8 | null | false | 2 | 1500 | 0.0000 | 0.0000 | 0.0025 | 0.0000 | 0.0000 | 7.7340 | MEASURED |
| humaneval | qwen25_vllm_ar_bo8 | null | false | 0 | 84 | 0.8810 | 0.7919 | 0.9414 | 0.7857 | 0.8095 | 3.0600 | MEASURED |
| humaneval | qwen25_vllm_ar_bo8 | null | false | 1 | 84 | 0.8690 | 0.7778 | 0.9328 | 0.7857 | 0.7857 | 3.0240 | MEASURED |
| humaneval | qwen25_vllm_ar_bo8 | null | false | 2 | 84 | 0.8810 | 0.7919 | 0.9414 | 0.8095 | 0.7857 | 3.1670 | MEASURED |
| sst2 | qwen25_vllm_ar_bo8 | null | false | 0 | 864 | 0.9398 | 0.9218 | 0.9547 | 0.9352 | 0.9340 | 1.0170 | MEASURED |
| sst2 | qwen25_vllm_ar_bo8 | null | false | 1 | 864 | 0.9387 | 0.9205 | 0.9537 | 0.9352 | 0.9340 | 1.0190 | MEASURED |
| sst2 | qwen25_vllm_ar_bo8 | null | false | 2 | 864 | 0.9410 | 0.9231 | 0.9557 | 0.9340 | 0.9329 | 1.0210 | MEASURED |
