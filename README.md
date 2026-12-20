# Fine-Tuning and Optimizing LLMs with PyTorch and LoRA

An end-to-end, reproducible pipeline for adapting open-source causal language models to
domain-specific instruction-following tasks with **parameter-efficient fine-tuning**, and for
measuring what that efficiency costs and buys.

It supports four adaptation methods behind one config switch:

| Method | Trainable weights | Base weights stored as |
|---|---|---|
| **LoRA (PEFT)** | low-rank adapters via Hugging Face PEFT | fp16 / bf16 |
| **LoRA (from scratch)** | the same adapters, implemented in plain PyTorch (`src/lora_ft/lora.py`) | fp16 / bf16 |
| **QLoRA** | adapters on a 4-bit NF4 quantised base (bitsandbytes) | 4-bit |
| **Full fine-tuning** | every weight (the baseline) | fp32 master weights + autocast |

Every run records **quality** (accuracy, macro-F1, exact match, token F1, ROUGE-L, loss/perplexity),
**training efficiency** (time, tokens/s, trainable parameters), **memory** (peak GPU memory) and
**inference efficiency** (batch-1 latency mean/p50/p95, ms per token, batched throughput), and
writes base-vs-fine-tuned comparisons with side-by-side sample outputs.

---

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

### 1. CPU smoke test: no GPU, no downloads, about 4 minutes

```bash
make test          # 27 unit + end-to-end tests
make sweep-smoke   # builds data + a tiny local Llama model, runs base + 5 variants, writes plots
```

This uses a 1M-parameter Llama-architecture model that `scripts/make_tiny_model.py` builds and
briefly pre-trains locally. It has the same module names as real checkpoints (`q_proj` …
`down_proj`), so every code path is exercised exactly as with a real model.

### 2. Real experiment on a GPU (Qwen2.5-0.5B-Instruct, about 8 GB VRAM)

```bash
python scripts/prepare_data.py --dataset support_tickets
python scripts/train.py   --config configs/lora_qwen0.5b.yaml
python scripts/compare.py --config configs/lora_qwen0.5b.yaml \
                          --adapter outputs/lora_qwen0.5b/adapter --merged
```

The full efficiency study (LoRA ranks 2 to 64, attention-only vs all-linear targets, from-scratch vs PEFT,
QLoRA, gradient checkpointing, full fine-tuning):

```bash
python scripts/run_experiments.py --sweep configs/sweep_qwen0.5b.yaml
# -> outputs/sweep_qwen0.5b/summary.{md,csv}, tradeoffs.png, pareto.json
```

Any config value can be overridden from the command line:

```bash
python scripts/train.py --config configs/lora_qwen0.5b.yaml --set lora.r=8 --set train.lr=1e-4
```

Other datasets (downloaded from the Hugging Face Hub):

```bash
python scripts/prepare_data.py --dataset ag_news   # 4-class news topics, accuracy
python scripts/prepare_data.py --dataset dolly     # open-ended instructions, ROUGE-L / token F1
python scripts/train.py --config configs/lora_qwen1.5b_dolly.yaml
```

---

## Project layout

```
configs/                    YAML experiments (inherit with `base:`), sweep definitions
src/lora_ft/
  config.py                 typed dataclass config, inheritance, --set overrides
  data.py                   prompt templates, tokenisation with prompt masking, collator
  datasets.py               dataset builders -> unified {instruction, input, output} JSONL
  lora.py                   LoRA from scratch: LoRALinear, injection, merge/unmerge
  model.py                  precision policy, model loading, LoRA/QLoRA/full setup, save/load
  train.py                  custom PyTorch training loop (AMP, grad accumulation, profiling)
  evaluate.py               generation metrics, teacher-forced loss, latency, memory
  metrics.py                accuracy, macro-F1, exact match, token F1, ROUGE-L
  profiling.py              CUDA-synchronised timing, GPU / RSS peak memory
  report.py                 comparison tables, sweep summaries, Pareto fronts
  tiny_model.py             offline tiny Llama + BPE tokenizer for tests
scripts/                    prepare_data, make_tiny_model, train, evaluate, compare,
                            run_experiments, plot_results
tests/                      LoRA maths, data masking, metrics, configs, end-to-end pipeline
docs/smoke_results/         reference outputs from the CPU smoke sweep
```

---

## How it works

### LoRA

For a frozen linear layer $W_0 \in \mathbb{R}^{d_{out}\times d_{in}}$, LoRA learns

$$h = W_0 x + \frac{\alpha}{r} B A x,\qquad A\in\mathbb{R}^{r\times d_{in}},\; B\in\mathbb{R}^{d_{out}\times r}$$

with $A$ Kaiming-initialised and $B=0$, so training starts from exactly the base model. Each adapted
layer trains $r(d_{in}+d_{out})$ parameters instead of $d_{in}d_{out}$. For a 4096×4096 projection at
$r=16$ that is 131k instead of 16.8M, or 0.8%. After training, $\frac{\alpha}{r}BA$ is folded into $W_0$
(`--merged`), so inference costs the same as the base model.

`src/lora_ft/lora.py` implements this directly, and the tests check it against PEFT:

- zero-initialised adapters reproduce the base model's outputs exactly;
- the update has rank ≤ r and is scaled by α/r;
- merge then unmerge restores the original weights, and merged outputs equal unmerged outputs;
- for identical targets it has exactly as many trainable parameters as PEFT, with identical logits at initialisation.

### Data and loss

Examples use one schema, `{instruction, input, output}`, rendered with an Alpaca-style template.
The prompt and the response are tokenised **separately** and concatenated, so the boundary is exact. Prompt
positions get label `-100`, so the loss trains only the response and its EOS token. When a pair is
too long, the response keeps at least half the budget and the prompt is cut from the left, which
keeps the `### Response:` header next to the answer.

The default dataset, `support_tickets`, is synthetic and builds offline. It classifies
customer-support tickets into five categories. **Half the test set uses phrasing templates that
never appear in training**, so test accuracy measures generalisation to new wording, not
memorisation. Validation is in-distribution and is used for checkpoint selection.

### Precision policy (`model.resolve_precision`)

| Setting | Base weights | Compute | Loss scaling |
|---|---|---|---|
| CPU / MPS | fp32 | fp32 | – |
| CUDA + LoRA | bf16 (fp16 on pre-Ampere) | autocast | GradScaler if fp16 |
| CUDA + QLoRA | NF4 4-bit, double-quantised | bf16 | – |
| CUDA + full fine-tuning | **fp32** master weights | autocast | GradScaler if fp16 |

LoRA adapters are always kept in fp32. Full fine-tuning keeps fp32 master weights because AdamW
updates applied directly to half-precision weights are unstable, and GradScaler cannot unscale fp16 gradients.

### Training loop (`train.py`)

The training loop is written directly in PyTorch rather than with `Trainer`, so every measurement is explicit:
AdamW (no weight decay on biases or norms), linear warm-up then cosine decay, gradient accumulation,
gradient clipping, optional gradient checkpointing, periodic validation, and best-checkpoint saving by
validation loss. Timing is CUDA-synchronised and excludes evaluation time. Peak memory comes from
`torch.cuda.max_memory_allocated` (or process peak RSS on CPU).

### Evaluation (`evaluate.py`)

| Metric | How it is measured |
|---|---|
| Accuracy, macro-F1 | greedy generation; the output is mapped to a label (exact, else the earliest label mentioned) |
| Invalid label rate | share of outputs that name no valid label (format-following) |
| Exact match, token F1, ROUGE-L | normalised text comparison with the reference |
| Eval loss, perplexity | teacher-forced cross-entropy over the reference response tokens |
| Latency mean / p50 / p95 | batch size 1, after warm-up, CUDA-synchronised, end-to-end `generate` |
| ms per generated token | total latency divided by generated tokens (fair across models that stop at different lengths) |
| Batched throughput | samples/s and tokens/s when generating in batches |
| Peak inference memory, weight memory | allocator peak; `get_memory_footprint()` |

### Reproducibility

Every run writes its fully resolved `config.yaml`, `environment.json` (library versions, GPU, CUDA,
git commit), `train_log.jsonl` (loss, learning rate, gradient norm, tokens/s per logging step),
`train_metrics.json`, and per-example predictions. Seeds cover Python, NumPy, PyTorch and the data
order, and `train.deterministic: true` enables deterministic kernels. Re-running the smoke sweep
reproduces identical numbers.

---

## Results

### Reference: CPU smoke sweep (tiny 1M-parameter model)

These numbers **validate the pipeline, not LoRA on a real LLM**. The base model is a 128-wide,
4-layer toy, so absolute accuracies are low and the ranking between close variants is noisy.
Full outputs are in [`docs/smoke_results/`](docs/smoke_results/).

| Variant | Trainable params | % of model | Test accuracy | Eval loss |
|---|---:|---:|---:|---:|
| Base (no fine-tuning) | 0 | 0 | 13.0% | 8.29 |
| LoRA r=2, q/v only | 3,584 | 0.35% | 0.5% | 1.31 |
| LoRA r=8, all linear (PEFT) | 73,696 | 6.8% | 30.3% | 0.76 |
| LoRA r=8, all linear (scratch) | 73,696 | 6.8% | 44.3% | 0.69 |
| LoRA r=32, all linear | 294,784 | 22.6% | 43.0% | 0.66 |
| Full fine-tuning | 1,010,304 | 100% | 70.3% | 0.45 |

What the smoke run already shows:

- **The pipeline works end to end.** Fine-tuning takes the base model from 44% invalid outputs to
  0% (the output format is learned), and validation loss falls from 8.3 to under 1.
- **Merging removes adapter overhead.** With the r=32 adapter, unmerged LoRA ran at 3.73 ms per
  generated token and merged LoRA at 3.02 ms, the same as the base model (3.07 ms). Quality was identical.
- **LoRA cannot teach a model tokens it doesn't know.** An early version of the tiny base had never
  seen the label strings as standalone tokens. LoRA plateaued at loss ≈ 3.0 while full fine-tuning
  reached 0.01. The embedding and output layers are frozen under LoRA, so it cannot create useful
  logits for tokens the base never learned. Real LLMs already know these tokens; when they don't (for
  example, new special tokens), the fix is to also train `embed_tokens` / `lm_head` (PEFT `modules_to_save`).
- **On a model this small, capacity limits LoRA.** At d=128, rank-2 attention-only adapters collapse to
  a few outputs. Expect the gap between LoRA and full fine-tuning to shrink sharply on real models.
- PEFT and the scratch implementation have identical parameter counts and identical outputs at
  initialisation; their final accuracies differ only through random initialisation of A, which is a
  large effect on a toy model.
- On CPU, the memory column is the process's peak RSS (about 900 MB of Python and PyTorch overhead), so it
  doesn't separate the variants. On CUDA the same column is the allocator peak, which does.

### Running the real study

`configs/sweep_qwen0.5b.yaml` reruns the same study on Qwen2.5-0.5B-Instruct and fills in
`outputs/sweep_qwen0.5b/summary.md`. On a real model, look for these trade-offs:

- trainable parameters vs accuracy, and where returns from rank diminish;
- attention-only vs all-linear targets at equal parameter budget;
- peak training memory: full fine-tuning vs LoRA vs QLoRA (and the cost of gradient checkpointing in step time);
- inference latency: base vs unmerged adapter vs merged adapter vs 4-bit base;
- the Pareto front of (memory, time, parameters) against accuracy, in `pareto.json`.

---

## Extending

- **New dataset:** write `train/validation/test.jsonl` with `instruction`, `input` and `output` fields
  plus a `meta.json` (`task_type`, `labels`), then point `data.dataset_dir` at it.
- **New model:** set `model.name_or_path`. Check `lora.target_modules` against the model's module
  names (`all-linear` works for any architecture with PEFT).
- **Chat models:** the Alpaca template is used for every model so that base and fine-tuned runs are
  compared on identical prompts. Add a template to `data.TEMPLATES` to use a chat format.
