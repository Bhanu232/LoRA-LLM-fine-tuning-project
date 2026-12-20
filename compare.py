#!/usr/bin/env python
"""Compare the base model with the fine-tuned model (and optionally the merged adapter)
on the same test split, writing comparison.json, comparison.md and side-by-side samples.md."""
import argparse
import gc
from pathlib import Path

import torch

from _common import add_config_args, setup_logging
from lora_ft.config import load_config
from lora_ft.evaluate import evaluate_model
from lora_ft.model import load_for_inference
from lora_ft.report import comparison_markdown, samples_markdown
from lora_ft.utils import get_device, save_json, set_seed, write_jsonl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    add_config_args(p)
    p.add_argument("--adapter", required=True)
    p.add_argument("--merged", action="store_true", help="also evaluate the adapter merged into the base")
    p.add_argument("--out-dir", default=None, help="default: <adapter>/../comparison")
    a = p.parse_args()
    setup_logging()
    cfg = load_config(a.config, a.overrides)
    device = get_device()
    out = Path(a.out_dir or Path(a.adapter).parent / "comparison")
    out.mkdir(parents=True, exist_ok=True)

    variants = [("base", None, False), ("fine-tuned", a.adapter, False)]
    if a.merged:
        variants.append(("fine-tuned (merged)", a.adapter, True))

    results, records = {}, {}
    for name, adapter, merge in variants:
        set_seed(cfg.train.seed)
        model, tok, info = load_for_inference(cfg, device, adapter, merge)
        metrics, recs = evaluate_model(model, tok, cfg, device)
        results[name] = {"model_info": info, "metrics": metrics}
        records[name] = recs
        write_jsonl(recs, out / f"predictions_{name.split()[0]}{'_merged' if merge else ''}.jsonl")
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    save_json(results, out / "comparison.json")
    table = comparison_markdown(results)
    (out / "comparison.md").write_text(f"# Base vs fine-tuned: {cfg.name}\n\n"
                                       f"Model: `{cfg.model.name_or_path}` | method: {cfg.method} | "
                                       f"split: {cfg.eval.split}\n\n{table}\n")
    (out / "samples.md").write_text("# Sample outputs\n\n" + samples_markdown(records, cfg.eval.num_examples_to_show))
    print(table)
    print(f"\nwrote {out}/comparison.md and samples.md")


if __name__ == "__main__":
    main()
