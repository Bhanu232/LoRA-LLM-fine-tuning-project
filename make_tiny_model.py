#!/usr/bin/env python
"""Create a tiny Llama-style model + tokenizer locally (no downloads) for CPU smoke tests."""
import argparse

import _common  # noqa: F401
from lora_ft.data import load_meta, load_split
from lora_ft.tiny_model import make_tiny_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset-dir", default="data/support_tickets", help="text used for tokenizer + LM pre-training")
    p.add_argument("--out", default="models/tiny-llama")
    p.add_argument("--pretrain-steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    a = p.parse_args()
    rows = load_split(a.dataset_dir, "train")
    corpus = [r["input"] or r["instruction"] for r in rows] + [r["instruction"] for r in rows[:50]]
    # A real LLM already knows every word of the label set as a standalone token sequence. Give the
    # tiny model the same footing (it never sees the ticket -> label mapping): LoRA freezes the
    # embedding and output layers, so it cannot create logits for tokens the base never learned.
    labels = load_meta(a.dataset_dir).get("labels") or []
    corpus += [lab for lab in labels for _ in range(len(rows) // 20)]
    print(f"wrote {make_tiny_model(a.out, corpus, a.pretrain_steps, a.seed, a.hidden, a.layers)}")


if __name__ == "__main__":
    main()
