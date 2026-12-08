# Stage 1 / H2: Matched 7.62B Latency Parity (PyTorch-SDPA & vLLM Ceiling)

| max_new_tokens | system | steps_per_block | bs1_bo8_p50_ms | bs1_bo8_p95_ms | bs32_per_query_bo8_ms | bs1_speedup_vs_pytorch_ar | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | dream_7b_fast_dllm_d5p4 | 4 | 8357.4900 | 8616.2200 | 4516.7200 | 0.9340 | MEASURED |
| 64 | dream_7b_fast_dllm_d5p4 | 8 | 13930.0600 | 14107.1000 | 7819.7300 | 0.5600 | MEASURED |
| 64 | dream_7b_fast_dllm_d5p4 | 16 | 17373.4900 | 18021.8800 | 10485.0500 | 0.4490 | MEASURED |
| 64 | qwen25_7b_pytorch_sdpa_ar | null | 7805.0100 | 7840.0300 | 2710.0300 | 1.0000 | MEASURED |
| 256 | dream_7b_fast_dllm_d5p4 | 4 | 26062.2800 | 26203.4600 | 14619.9800 | 1.1230 | MEASURED |
| 256 | dream_7b_fast_dllm_d5p4 | 8 | 32966.7600 | 34006.9500 | 19056.4500 | 0.8880 | MEASURED |
| 256 | dream_7b_fast_dllm_d5p4 | 16 | 44200.7000 | 45529.6700 | 23818.1800 | 0.6620 | MEASURED |
| 256 | qwen25_7b_pytorch_sdpa_ar | null | 29259.1300 | 29453.2200 | 10757.8600 | 1.0000 | MEASURED |
| 64 | qwen25_7b_vllm_ceiling | null | 3778.0800 | 5611.1700 | 1051.7500 | null | MEASURED |
| 256 | qwen25_7b_vllm_ceiling | null | 14905.9700 | 14911.9700 | 4127.3700 | null | MEASURED |
