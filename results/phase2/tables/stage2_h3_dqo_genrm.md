# Stage 2 / H3: Reward-Masked DQO RL & Shared-Backbone 1-Token OOF GenRM

| component | variant_or_eval | seed | n_or_steps | primary_metric | secondary_metric | delta_or_collapse | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| dqo_rl | reward_masked_dqo | 0 | 60 | 0.2000 | 0.9108 | delta_R8=+0.0500;collapsed=False | MEASURED |
| dqo_rl | unmasked_grpo | 0 | 60 | 0.2000 | 0.7979 | delta_R8=+0.0500;collapsed=False | MEASURED |
| dqo_heldout_eval | reward_masked_dqo | 0 | 168 | 0.1964 | 0.1131 | cruxeval_R8=0.1429(n=84);humaneval_R8=0.2500(n=84) | MEASURED |
| dqo_heldout_eval | unmasked_grpo | 0 | 168 | 0.2024 | 0.1071 | cruxeval_R8=0.1071(n=84);humaneval_R8=0.2976(n=84) | MEASURED |
| oof_genrm_train | genrm_lora_s0 | 0 | 129 | 0.5349 | 2164.1800 | pairs=344 | MEASURED |
| oof_genrm_eval | dream_base_cruxeval_eval_T8_d5p4_s0.jsonl | 0 | 114 | 0.0439 | 0.0263 | delta_vs_maj=+0.0175 | MEASURED |
| oof_genrm_eval | dream_base_humaneval_eval_T8_d5p4_s0.jsonl | 0 | 84 | 0.2619 | 0.1548 | delta_vs_maj=+0.1071 | MEASURED |
| oof_genrm_eval | qwen25_vllm_gsm8k_eval_s0.jsonl | 0 | 200 | 0.8200 | 0.8150 | delta_vs_maj=+0.0050 | MEASURED |
