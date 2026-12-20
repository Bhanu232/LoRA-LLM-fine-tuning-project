#!/usr/bin/env python
"""Plot efficiency-vs-quality trade-offs from a sweep's summary.csv."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--summary", required=True)
    a = p.parse_args()
    path = Path(a.summary)
    rows = list(csv.DictReader(open(path)))
    quality = "accuracy" if any(num(r.get("accuracy")) is not None for r in rows) else "rouge_l"
    trained = [r for r in rows if r["name"] != "base"]
    base_q = next((num(r.get(quality)) for r in rows if r["name"] == "base"), None)

    panels = [("trainable_params", "Trainable parameters (log)", True),
              ("peak_train_mem_mb", "Peak training memory (MB)", False),
              ("train_time_s", "Training time (s)", False)]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.2))
    for ax, (key, label, log) in zip(axes, panels):
        pts = [(num(r[key]), num(r[quality]), r["name"]) for r in trained if num(r[key]) and num(r[quality]) is not None]
        ax.scatter([x for x, _, _ in pts], [y for _, y, _ in pts], color="#2a6fdb", zorder=3)
        for x, y, n in pts:
            ax.annotate(n, (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
        if base_q is not None:
            ax.axhline(base_q, color="#999", ls="--", lw=1, label="base model")
            ax.legend(fontsize=8, frameon=False)
        if log:
            ax.set_xscale("log")
        ax.set_xlabel(label)
        ax.set_ylabel(quality)
        ax.grid(alpha=0.3)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    ax = axes[3]
    names = [r["name"] for r in rows if num(r.get("latency_mean_ms"))]
    lats = [num(r["latency_mean_ms"]) for r in rows if num(r.get("latency_mean_ms"))]
    ax.barh(names, lats, color="#2a6fdb")
    ax.set_xlabel("Mean latency, batch 1 (ms)")
    ax.invert_yaxis()
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.tight_layout()
    out = path.with_name("tradeoffs.png")
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
