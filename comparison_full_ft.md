# Base vs fine-tuned: smoke_test

Model: `models/tiny-llama` | method: full | split: test

| Metric | base | fine-tuned |
|---|---|---|
| Accuracy | 13.00% | 70.25% |
| Macro-F1 | 0.068 | 0.699 |
| Invalid label rate | 43.75% | 0.00% |
| Exact match | 0.00% | 70.25% |
| Token F1 | 0.061 | 0.703 |
| ROUGE-L | 0.061 | 0.703 |
| Eval loss (reference answers) | 8.2926 | 0.4520 |
| Perplexity | 3994.27 | 1.57 |
| Latency mean, batch 1 (ms) | 13.2 | 9.2 |
| Latency p95 (ms) | 19.5 | 11.8 |
| ms per generated token | 2.75 | 2.70 |
| Batched throughput (samples/s) | 304.2 | 390.1 |
| Peak inference memory (MB) | 894 | 895 |
| Model weights in memory (MB) | 3.9 | 3.9 |
