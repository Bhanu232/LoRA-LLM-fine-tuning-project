"""Markdown / CSV reporting for comparisons and experiment sweeps."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Sequence

# (label, key, format) for the base-vs-fine-tuned comparison table
COMPARISON_ROWS = [
    ("Accuracy", "accuracy", "{:.2%}"),
    ("Macro-F1", "macro_f1", "{:.3f}"),
    ("Invalid label rate", "invalid_label_rate", "{:.2%}"),
    ("Exact match", "exact_match", "{:.2%}"),
    ("Token F1", "token_f1", "{:.3f}"),
    ("ROUGE-L", "rouge_l", "{:.3f}"),
    ("Eval loss (reference answers)", "eval_loss", "{:.4f}"),
    ("Perplexity", "eval_perplexity", "{:.2f}"),
    ("Latency mean, batch 1 (ms)", "latency_mean_ms", "{:.1f}"),
    ("Latency p95 (ms)", "latency_p95_ms", "{:.1f}"),
    ("ms per generated token", "ms_per_generated_token", "{:.2f}"),
    ("Batched throughput (samples/s)", "batched_throughput_samples_per_s", "{:.1f}"),
]


def _fmt(fmt: str, v) -> str:
    if v is None:
        return "–"
    try:
        return fmt.format(v)
    except (ValueError, TypeError):
        return str(v)


def _peak_mem(m: dict):
    mem = m.get("memory_inference_peak") or {}
    return mem.get("gpu_peak_allocated_mb", mem.get("process_peak_rss_mb"))


def comparison_markdown(results: Dict[str, dict]) -> str:
    names = list(results)
    lines = ["| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for label, key, fmt in COMPARISON_ROWS:
        if any(key in r["metrics"] for r in results.values()):
            lines.append(f"| {label} | " + " | ".join(_fmt(fmt, results[n]["metrics"].get(key)) for n in names) + " |")
    lines.append("| Peak inference memory (MB) | " + " | ".join(
        _fmt("{:.0f}", _peak_mem(results[n]["metrics"])) for n in names) + " |")
    lines.append("| Model weights in memory (MB) | " + " | ".join(
        _fmt("{:.1f}", results[n]["model_info"].get("model_memory_mb")) for n in names) + " |")
    return "\n".join(lines)


def samples_markdown(records_by_variant: Dict[str, List[dict]], n: int = 10) -> str:
    names = list(records_by_variant)
    first = records_by_variant[names[0]]
    out = []
    for i, rec in enumerate(first[:n]):
        out.append(f"### Example {i + 1}\n")
        if rec.get("input"):
            out.append(f"**Input:** {rec['input']}\n")
        out.append(f"**Reference:** `{rec['reference']}`\n")
        for name in names:
            pred = records_by_variant[name][i]["prediction"].replace("\n", " ")
            out.append(f"- **{name}:** `{pred[:300]}`")
        out.append("")
    return "\n".join(out)


SWEEP_COLUMNS = [
    "name", "method", "lora_r", "target_modules", "trainable_params", "trainable_pct",
    "train_time_s", "time_per_step_s", "train_tokens_per_s", "peak_train_mem_mb",
    "best_eval_loss", "accuracy", "macro_f1", "exact_match", "rouge_l", "eval_loss",
    "latency_mean_ms", "latency_p95_ms", "peak_infer_mem_mb",
]


def flatten_run(name: str, train_m: dict | None, eval_m: dict) -> dict:
    m = eval_m["metrics"]
    row = {"name": name, **{k: m.get(k) for k in SWEEP_COLUMNS if k in m}}
    row["peak_infer_mem_mb"] = _peak_mem(m)
    if train_m:
        for k in ("method", "lora_r", "trainable_params", "trainable_pct", "train_time_s",
                  "time_per_step_s", "train_tokens_per_s", "best_eval_loss"):
            row[k] = train_m.get(k)
        tm = train_m.get("target_modules")
        row["target_modules"] = tm if isinstance(tm, str) or tm is None else "+".join(tm)
        mem = train_m.get("memory_training_peak") or {}
        row["peak_train_mem_mb"] = mem.get("gpu_peak_allocated_mb", mem.get("process_peak_rss_mb"))
    else:
        row.update(method="base (no fine-tuning)", trainable_params=0, trainable_pct=0.0)
    return row


def write_sweep(rows: List[dict], out_dir: str | Path) -> None:
    out = Path(out_dir)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SWEEP_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    cols = [c for c in SWEEP_COLUMNS if any(r.get(c) is not None for r in rows)]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(_cell(r.get(c)) for c in cols) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")


def _cell(v) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.4g}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def pareto_front(rows: Sequence[dict], cost: str, quality: str) -> List[str]:
    """Names of runs not dominated on (lower cost, higher quality)."""
    pts = [(r["name"], r.get(cost), r.get(quality)) for r in rows if r.get(cost) is not None and r.get(quality) is not None]
    front = []
    for n, c, q in pts:
        if not any((c2 <= c and q2 >= q) and (c2 < c or q2 > q) for _, c2, q2 in pts):
            front.append(n)
    return front
