# Base vs fine-tuned: smoke_test

Model: `models/tiny-llama` | method: lora-peft | split: test

| Metric | base | fine-tuned | fine-tuned (merged) |
|---|---|---|---|
| Accuracy | 13.00% | 43.00% | 43.00% |
| Macro-F1 | 0.068 | 0.403 | 0.403 |
| Invalid label rate | 43.75% | 0.00% | 0.00% |
| Exact match | 0.00% | 43.00% | 43.00% |
| Token F1 | 0.061 | 0.430 | 0.430 |
| ROUGE-L | 0.061 | 0.430 | 0.430 |
| Eval loss (reference answers) | 8.2926 | 0.6573 | 0.6573 |
| Perplexity | 3994.27 | 1.93 | 1.93 |
| Latency mean, batch 1 (ms) | 14.8 | 14.2 | 11.5 |
| Latency p95 (ms) | 20.7 | 15.7 | 12.5 |
| ms per generated token | 3.07 | 3.73 | 3.02 |
| Batched throughput (samples/s) | 318.0 | 269.9 | 384.9 |
| Peak inference memory (MB) | 897 | 900 | 901 |
| Model weights in memory (MB) | 3.9 | 5.0 | 3.9 |
