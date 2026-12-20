"""Custom PyTorch training loop with mixed precision, gradient accumulation, and profiling."""
from __future__ import annotations

import logging
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import (
    get_constant_schedule_with_warmup,
    get_cosine_schedule_with_warmup,
    get_linear_schedule_with_warmup,
)

from .config import ExperimentConfig, save_config
from .data import CausalLMCollator, IGNORE_INDEX, InstructionDataset, load_meta, load_split
from .model import apply_adaptation, load_base_model, load_tokenizer, resolve_precision, save_trained
from .profiling import MemoryTracker, synchronize
from .utils import environment_info, get_device, save_json, set_seed, write_jsonl

log = logging.getLogger(__name__)


def autocast_ctx(device: torch.device, amp_dtype):
    if amp_dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=amp_dtype)


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def evaluate_loss(model, loader, device, amp_dtype) -> dict:
    """Token-weighted mean cross-entropy over response tokens, and perplexity."""
    was_training = model.training
    model.eval()
    total, n_tokens = 0.0, 0
    for batch in loader:
        batch = to_device(batch, device)
        with autocast_ctx(device, amp_dtype):
            loss = model(**batch).loss
        n = int((batch["labels"][:, 1:] != IGNORE_INDEX).sum())
        total += float(loss) * n
        n_tokens += n
    if was_training:
        model.train()
    mean = total / max(n_tokens, 1)
    return {"eval_loss": mean, "eval_perplexity": math.exp(min(mean, 50))}


def _scheduler(name, optimizer, warmup, total):
    if name == "cosine":
        return get_cosine_schedule_with_warmup(optimizer, warmup, total)
    if name == "linear":
        return get_linear_schedule_with_warmup(optimizer, warmup, total)
    if name == "constant":
        return get_constant_schedule_with_warmup(optimizer, warmup)
    raise ValueError(f"Unknown scheduler {name!r}")


def train(cfg: ExperimentConfig) -> dict:
    tc, dc = cfg.train, cfg.data
    out_dir = Path(tc.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(tc.seed, tc.deterministic)
    device = get_device()
    save_config(cfg, out_dir / "config.yaml")
    save_json(environment_info(), out_dir / "environment.json")

    precision = resolve_precision(cfg, device, training=True)
    log.info("device=%s precision=%s method=%s", device, precision.describe(), cfg.method)

    tokenizer = load_tokenizer(cfg.model.name_or_path, cfg.model.trust_remote_code)
    mem = MemoryTracker(device)
    mem.reset()
    model = load_base_model(cfg.model, precision, device)
    model, model_info = apply_adaptation(model, cfg)
    model_load_mem = mem.snapshot()
    log.info("trainable params: %s / %s (%.4f%%)", f"{model_info['trainable_params']:,}",
             f"{model_info['total_params']:,}", model_info["trainable_pct"])

    meta = load_meta(dc.dataset_dir)
    train_ds = InstructionDataset(load_split(dc.dataset_dir, "train", dc.max_train_samples),
                                  tokenizer, dc.max_seq_len, dc.template, dc.mask_prompt)
    val_ds = InstructionDataset(load_split(dc.dataset_dir, "validation", dc.max_eval_samples),
                                tokenizer, dc.max_seq_len, dc.template, dc.mask_prompt)
    collator = CausalLMCollator(tokenizer.pad_token_id)
    g = torch.Generator().manual_seed(tc.seed)
    train_loader = DataLoader(train_ds, batch_size=tc.batch_size, shuffle=True, collate_fn=collator,
                              generator=g, num_workers=tc.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=tc.batch_size, shuffle=False, collate_fn=collator)

    steps_per_epoch = math.ceil(len(train_loader) / tc.grad_accum)
    total_steps = tc.max_steps if tc.max_steps > 0 else math.ceil(steps_per_epoch * tc.epochs)
    warmup = int(tc.warmup_ratio * total_steps)

    params = [p for p in model.parameters() if p.requires_grad]
    decay = [p for p in params if p.ndim >= 2]
    no_decay = [p for p in params if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": tc.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=tc.lr, betas=(0.9, 0.999), eps=1e-8,
    )
    scheduler = _scheduler(tc.scheduler, optimizer, warmup, total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=precision.use_grad_scaler)

    log_rows, best_eval, best_step = [], float("inf"), None
    global_step, micro_step, tokens_seen, samples_seen = 0, 0, 0, 0
    running_loss, running_n = 0.0, 0
    model.train()
    mem.reset()
    synchronize(device)
    t_start = time.perf_counter()
    eval_time = 0.0
    done = False

    while not done:
        for batch in train_loader:
            batch = to_device(batch, device)
            with autocast_ctx(device, precision.amp_dtype):
                loss = model(**batch).loss
            scaler.scale(loss / tc.grad_accum).backward()
            running_loss += float(loss.detach())
            running_n += 1
            tokens_seen += int(batch["attention_mask"].sum())
            samples_seen += batch["input_ids"].shape[0]
            micro_step += 1
            if micro_step % tc.grad_accum != 0:
                continue

            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(params, tc.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

            if global_step % tc.log_every == 0 or global_step == total_steps:
                synchronize(device)
                elapsed = time.perf_counter() - t_start - eval_time
                row = {"step": global_step, "train_loss": running_loss / running_n,
                       "lr": scheduler.get_last_lr()[0], "grad_norm": float(grad_norm),
                       "tokens_per_s": tokens_seen / max(elapsed, 1e-9), "elapsed_s": elapsed}
                log_rows.append(row)
                log.info("step %d/%d loss %.4f lr %.2e grad_norm %.2f tok/s %.0f", global_step,
                         total_steps, row["train_loss"], row["lr"], row["grad_norm"], row["tokens_per_s"])
                running_loss, running_n = 0.0, 0

            if tc.eval_every and (global_step % tc.eval_every == 0 or global_step == total_steps):
                t_eval = time.perf_counter()
                ev = evaluate_loss(model, val_loader, device, precision.amp_dtype)
                eval_time += time.perf_counter() - t_eval
                log_rows.append({"step": global_step, **ev})
                log.info("step %d eval_loss %.4f ppl %.2f", global_step, ev["eval_loss"], ev["eval_perplexity"])
                if tc.save_best and ev["eval_loss"] < best_eval:
                    best_eval, best_step = ev["eval_loss"], global_step
                    save_trained(model, tokenizer, str(out_dir / "adapter"), cfg)

            if global_step >= total_steps:
                done = True
                break

    synchronize(device)
    train_time = time.perf_counter() - t_start - eval_time
    train_mem = mem.snapshot()

    final_eval = evaluate_loss(model, val_loader, device, precision.amp_dtype)
    if not tc.save_best or best_step is None or final_eval["eval_loss"] <= best_eval:
        best_eval, best_step = final_eval["eval_loss"], global_step
        save_trained(model, tokenizer, str(out_dir / "adapter"), cfg)

    train_losses = [r["train_loss"] for r in log_rows if "train_loss" in r]
    metrics = {
        "name": cfg.name,
        "method": cfg.method,
        "base_model": cfg.model.name_or_path,
        "device": str(device),
        "precision": precision.describe(),
        **{k: v for k, v in model_info.items() if k != "method"},
        "lora_r": cfg.lora.r if cfg.lora.enabled else None,
        "lora_alpha": cfg.lora.alpha if cfg.lora.enabled else None,
        "target_modules": cfg.lora.target_modules if cfg.lora.enabled else None,
        "optimizer_steps": global_step,
        "train_samples_seen": samples_seen,
        "train_tokens_seen": tokens_seen,
        "train_time_s": round(train_time, 3),
        "time_per_step_s": round(train_time / max(global_step, 1), 4),
        "train_tokens_per_s": round(tokens_seen / max(train_time, 1e-9), 1),
        "train_samples_per_s": round(samples_seen / max(train_time, 1e-9), 2),
        "first_train_loss": train_losses[0] if train_losses else None,
        "final_train_loss": train_losses[-1] if train_losses else None,
        "final_eval_loss": final_eval["eval_loss"],
        "best_eval_loss": best_eval,
        "best_step": best_step,
        "memory_after_model_load": model_load_mem,
        "memory_training_peak": train_mem,
        "train_dataset": train_ds.stats(),
        "task_type": meta.get("task_type"),
    }
    save_json(metrics, out_dir / "train_metrics.json")
    write_jsonl(log_rows, out_dir / "train_log.jsonl")
    log.info("done: %d steps in %.1fs, best eval loss %.4f (step %s)", global_step, train_time, best_eval, best_step)
    return metrics
