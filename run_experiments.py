#!/usr/bin/env python
"""Run a reproducible sweep (e.g. LoRA rank, target modules, QLoRA, full fine-tuning).

Each variant trains and is evaluated in its own subprocess, so GPU memory peaks are measured
in isolation. Results are aggregated into <output_root>/summary.{csv,md} and plots.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import yaml

from _common import ROOT, setup_logging
from lora_ft.report import flatten_run, pareto_front, write_sweep
from lora_ft.utils import load_json, save_json

PY = sys.executable
SCRIPTS = Path(__file__).resolve().parent


def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT)


def as_sets(overrides: dict):
    out = []
    for k, v in (overrides or {}).items():
        out += ["--set", f"{k}={yaml.safe_dump(v, default_flow_style=True).strip().removesuffix('...').strip()}"]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sweep", required=True, help="sweep YAML")
    p.add_argument("--only", nargs="*", help="run only these variant names")
    p.add_argument("--skip-existing", action="store_true", help="reuse finished runs")
    a = p.parse_args()
    setup_logging()
    sweep = yaml.safe_load(Path(a.sweep).read_text())
    base_cfg = str((ROOT / sweep["base_config"]).resolve())
    root = ROOT / sweep["output_root"]
    root.mkdir(parents=True, exist_ok=True)
    common = as_sets(sweep.get("common_overrides"))
    rows = []

    if sweep.get("evaluate_base", True):
        base_eval = root / "base" / "eval.json"
        if not (a.skip_existing and base_eval.exists()):
            run([PY, str(SCRIPTS / "evaluate.py"), "--config", base_cfg, *common, "--out", str(base_eval)])
        rows.append(flatten_run("base", None, load_json(base_eval)))

    for v in sweep["variants"]:
        name = v["name"]
        if a.only and name not in a.only:
            continue
        run_dir = root / name
        sets = common + as_sets(v.get("overrides")) + ["--set", f"train.output_dir={run_dir}", "--set", f"name={name}"]
        if not (a.skip_existing and (run_dir / "train_metrics.json").exists()):
            run([PY, str(SCRIPTS / "train.py"), "--config", base_cfg, *sets])
        eval_path = run_dir / "eval.json"
        if not (a.skip_existing and eval_path.exists()):
            run([PY, str(SCRIPTS / "evaluate.py"), "--config", base_cfg, *sets,
                 "--adapter", str(run_dir / "adapter"), "--out", str(eval_path)])
        rows.append(flatten_run(name, load_json(run_dir / "train_metrics.json"), load_json(eval_path)))

    write_sweep(rows, root)
    quality = "accuracy" if any(r.get("accuracy") is not None for r in rows) else "rouge_l"
    trained = [r for r in rows if r["name"] != "base"]
    save_json({"quality_metric": quality,
               "pareto_trainable_params_vs_quality": pareto_front(trained, "trainable_params", quality),
               "pareto_train_memory_vs_quality": pareto_front(trained, "peak_train_mem_mb", quality),
               "pareto_train_time_vs_quality": pareto_front(trained, "train_time_s", quality)},
              root / "pareto.json")
    try:
        run([PY, str(SCRIPTS / "plot_results.py"), "--summary", str(root / "summary.csv")])
    except subprocess.CalledProcessError:
        print("plotting failed (is matplotlib installed?)")
    print((root / "summary.md").read_text())


if __name__ == "__main__":
    main()
