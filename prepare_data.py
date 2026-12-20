#!/usr/bin/env python
"""Write a dataset in the unified JSONL format: data/<name>/{train,validation,test}.jsonl + meta.json."""
import argparse

import _common  # noqa: F401
from lora_ft.datasets import build_dataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="support_tickets", choices=["support_tickets", "ag_news", "dolly"])
    p.add_argument("--out", default=None, help="output dir (default data/<dataset>)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-train", type=int, default=2000)
    p.add_argument("--n-val", type=int, default=200)
    p.add_argument("--n-test", type=int, default=400)
    a = p.parse_args()
    out = build_dataset(a.dataset, a.out or f"data/{a.dataset}", a.seed, a.n_train, a.n_val, a.n_test)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
