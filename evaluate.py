"""Evaluation: quality metrics from greedy generation, teacher-forced loss, latency and memory."""
from __future__ import annotations

import logging
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import GenerationConfig

from .config import ExperimentConfig
from .data import CausalLMCollator, InstructionDataset, build_prompt, load_meta, load_split
from .metrics import compute_metrics
from .model import resolve_precision
from .profiling import MemoryTracker, synchronize
from .train import autocast_ctx, evaluate_loss

log = logging.getLogger(__name__)


def postprocess(text: str) -> str:
    """Keep the answer only: cut at a new template section the model may start hallucinating."""
    for stop in ("\n### ", "### ", "\n\n\n"):
        text = text.split(stop)[0]
    return text.strip()


def _gen_config(tokenizer, max_new_tokens: int) -> GenerationConfig:
    return GenerationConfig(max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)


def _count_new_tokens(new_ids: torch.Tensor, eos_id: Optional[int]) -> List[int]:
    counts = []
    for row in new_ids.tolist():
        n = len(row)
        if eos_id is not None and eos_id in row:
            n = row.index(eos_id) + 1
        counts.append(n)
    return counts


@torch.no_grad()
def generate(model, tokenizer, prompts: List[str], max_new_tokens: int, device: torch.device,
             amp_dtype=None) -> Tuple[List[str], List[int]]:
    tokenizer.padding_side = "left"
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=True).to(device)
    with autocast_ctx(device, amp_dtype):
        out = model.generate(**enc, generation_config=_gen_config(tokenizer, max_new_tokens))
    new = out[:, enc["input_ids"].shape[1]:]
    texts = tokenizer.batch_decode(new, skip_special_tokens=True)
    tokenizer.padding_side = "right"
    return [postprocess(t) for t in texts], _count_new_tokens(new, tokenizer.eos_token_id)


@torch.no_grad()
def measure_latency(model, tokenizer, prompts: List[str], max_new_tokens: int, device: torch.device,
                    amp_dtype=None, warmup: int = 3) -> dict:
    """Single-request (batch size 1) end-to-end generation latency."""
    for p in prompts[:warmup]:
        generate(model, tokenizer, [p], max_new_tokens, device, amp_dtype)
    times, tokens = [], []
    for p in prompts:
        synchronize(device)
        t0 = time.perf_counter()
        _, n = generate(model, tokenizer, [p], max_new_tokens, device, amp_dtype)
        synchronize(device)
        times.append(time.perf_counter() - t0)
        tokens.append(n[0])
    t = np.array(times) * 1000
    return {
        "latency_requests": len(times),
        "latency_mean_ms": round(float(t.mean()), 2),
        "latency_std_ms": round(float(t.std()), 2),
        "latency_p50_ms": round(float(np.percentile(t, 50)), 2),
        "latency_p95_ms": round(float(np.percentile(t, 95)), 2),
        "mean_generated_tokens": round(float(np.mean(tokens)), 2),
        "ms_per_generated_token": round(float(t.sum() / max(sum(tokens), 1)), 3),
        "generated_tokens_per_s": round(float(sum(tokens) / (t.sum() / 1000)), 1),
    }


def evaluate_model(model, tokenizer, cfg: ExperimentConfig, device: torch.device,
                   split: Optional[str] = None) -> Tuple[dict, List[dict]]:
    ec, dc = cfg.eval, cfg.data
    split = split or ec.split
    precision = resolve_precision(cfg, device, training=False)
    amp = precision.amp_dtype
    meta = load_meta(dc.dataset_dir)
    examples = load_split(dc.dataset_dir, split, ec.max_samples)
    prompts = [build_prompt(e, dc.template) for e in examples]
    refs = [e["output"] for e in examples]
    mem = MemoryTracker(device)

    # 1) teacher-forced loss / perplexity on the reference answers
    ds = InstructionDataset(examples, tokenizer, dc.max_seq_len, dc.template, mask_prompt=True)
    loader = DataLoader(ds, batch_size=ec.batch_size, collate_fn=CausalLMCollator(tokenizer.pad_token_id))
    loss_metrics = evaluate_loss(model, loader, device, amp)

    # 2) batched greedy generation for quality metrics (+ throughput)
    mem.reset()
    preds: List[str] = []
    gen_tokens = 0
    synchronize(device)
    t0 = time.perf_counter()
    for i in range(0, len(prompts), ec.batch_size):
        texts, counts = generate(model, tokenizer, prompts[i:i + ec.batch_size], ec.max_new_tokens, device, amp)
        preds.extend(texts)
        gen_tokens += sum(counts)
    synchronize(device)
    gen_time = time.perf_counter() - t0
    gen_mem = mem.snapshot()

    quality = compute_metrics(preds, refs, meta.get("task_type", "generation"), meta.get("labels"))

    # 3) single-request latency
    lat_prompts = prompts[: ec.latency_samples]
    latency = measure_latency(model, tokenizer, lat_prompts, ec.max_new_tokens, device, amp, ec.latency_warmup) \
        if ec.latency_samples > 0 else {}

    metrics = {
        "split": split,
        "num_examples": len(examples),
        "task_type": meta.get("task_type"),
        **quality,
        **loss_metrics,
        "batched_generation_time_s": round(gen_time, 3),
        "batched_throughput_samples_per_s": round(len(prompts) / gen_time, 2),
        "batched_generated_tokens_per_s": round(gen_tokens / gen_time, 1),
        **latency,
        "memory_inference_peak": gen_mem,
    }
    records = [{"instruction": e["instruction"], "input": e.get("input", ""), "reference": r, "prediction": p}
               for e, r, p in zip(examples, refs, preds)]
    return metrics, records
