| name | method | lora_r | target_modules | trainable_params | trainable_pct | train_time_s | time_per_step_s | train_tokens_per_s | peak_train_mem_mb | best_eval_loss | accuracy | macro_f1 | exact_match | rouge_l | eval_loss | latency_mean_ms | latency_p95_ms | peak_infer_mem_mb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | base (no fine-tuning) | – | – | 0 | 0 | – | – | – | – | – | 0.13 | 0.0682 | 0 | 0.06069 | 8.293 | 13.97 | 18.17 | 897.1 |
| lora_r2_attn | lora-peft | 2 | q_proj+v_proj | 3,584 | 0.3535 | 16.92 | 0.0895 | 1.759e+04 | 924.3 | 1.211 | 0.005 | 0.009639 | 0 | 0.002917 | 1.307 | 17.05 | 22.51 | 902 |
| lora_r8_all | lora-peft | 8 | q_proj+k_proj+v_proj+o_proj+gate_proj+up_proj+down_proj | 73,696 | 6.798 | 25.81 | 0.1366 | 1.153e+04 | 962.6 | 0.743 | 0.3025 | 0.2663 | 0.3025 | 0.3025 | 0.7596 | 16.77 | 23.19 | 912.7 |
| lora_r32_all | lora-peft | 32 | q_proj+k_proj+v_proj+o_proj+gate_proj+up_proj+down_proj | 294,784 | 22.59 | 24.73 | 0.1309 | 1.203e+04 | 966.7 | 0.6617 | 0.43 | 0.4028 | 0.43 | 0.43 | 0.6573 | 20.19 | 22.41 | 913.8 |
| lora_r8_all_scratch | lora-scratch | 8 | q_proj+k_proj+v_proj+o_proj+gate_proj+up_proj+down_proj | 73,696 | 6.798 | 20.48 | 0.1084 | 1.453e+04 | 968.9 | 0.6152 | 0.4425 | 0.4339 | 0.4425 | 0.4425 | 0.6876 | 14.96 | 17.26 | 907.5 |
| full_finetune | full | – | – | 1,010,304 | 100 | 23.01 | 0.1217 | 1.293e+04 | 956.2 | 0.005392 | 0.7025 | 0.6991 | 0.7025 | 0.7025 | 0.452 | 11.2 | 13.37 | 897 |
