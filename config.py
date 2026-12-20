"""Experiment configuration: typed dataclasses loaded from YAML.

YAML files may inherit from another file with a top-level ``base:`` key
(path relative to the file), and any value can be overridden from the
command line with ``--set section.key=value``.
"""
from __future__ import annotations

import copy
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, List, Optional, Union

import yaml


@dataclass
class ModelConfig:
    name_or_path: str = "Qwen/Qwen2.5-0.5B-Instruct"
    # "auto" picks bf16/fp16 on CUDA and fp32 elsewhere (see model.resolve_precision).
    dtype: str = "auto"
    load_in_4bit: bool = False  # QLoRA: frozen base in NF4 (requires CUDA + bitsandbytes)
    gradient_checkpointing: bool = False
    trust_remote_code: bool = False
    attn_implementation: Optional[str] = None  # e.g. "sdpa", "flash_attention_2"


@dataclass
class LoraSpec:
    # enabled=False means full fine-tuning (every weight trainable): the baseline.
    enabled: bool = True
    impl: str = "peft"  # "peft" (Hugging Face PEFT) or "scratch" (lora_ft.lora)
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    # A list of module names, or the string "all-linear".
    target_modules: Union[List[str], str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )


@dataclass
class DataConfig:
    dataset_dir: str = "data/support_tickets"  # holds train/validation/test.jsonl + meta.json
    max_seq_len: int = 512
    template: str = "alpaca"
    mask_prompt: bool = True  # loss on response tokens only
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None


@dataclass
class TrainConfig:
    output_dir: str = "outputs/run"
    epochs: float = 1.0
    max_steps: int = -1  # >0 overrides epochs
    batch_size: int = 8
    grad_accum: int = 2
    lr: float = 2e-4
    weight_decay: float = 0.0
    warmup_ratio: float = 0.05
    scheduler: str = "cosine"  # "cosine" | "linear" | "constant"
    max_grad_norm: float = 1.0
    mixed_precision: str = "auto"  # "auto" | "no" | "fp16" | "bf16"
    eval_every: int = 50  # optimizer steps; 0 disables mid-training eval
    log_every: int = 10
    save_best: bool = True
    seed: int = 42
    deterministic: bool = False
    num_workers: int = 0


@dataclass
class EvalConfig:
    split: str = "test"
    max_new_tokens: int = 16
    batch_size: int = 16  # batched generation for quality metrics
    max_samples: Optional[int] = None
    latency_samples: int = 30  # batch-size-1 requests timed for latency
    latency_warmup: int = 3
    num_examples_to_show: int = 10


@dataclass
class ExperimentConfig:
    name: str = "experiment"
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoraSpec = field(default_factory=LoraSpec)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)

    @property
    def method(self) -> str:
        if not self.lora.enabled:
            return "full"
        if self.model.load_in_4bit:
            return f"qlora-{self.lora.impl}"
        return f"lora-{self.lora.impl}"


_SECTIONS = {
    "model": ModelConfig,
    "lora": LoraSpec,
    "data": DataConfig,
    "train": TrainConfig,
    "eval": EvalConfig,
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml_with_base(path: Path) -> dict:
    data = yaml.safe_load(path.read_text()) or {}
    base = data.pop("base", None)
    if base:
        data = _deep_merge(_load_yaml_with_base((path.parent / base).resolve()), data)
    return data


def apply_overrides(d: dict, overrides: Optional[List[str]]) -> dict:
    """Apply ``a.b=value`` strings; values are parsed as YAML (so 1e-4, true, [a,b] work)."""
    d = copy.deepcopy(d)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got {item!r}")
        key, raw = item.split("=", 1)
        node = d
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = _parse_value(raw)
    return d


_NUMBER = re.compile(r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$")


def _parse_value(raw: str):
    """YAML-parse a CLI value; YAML 1.1 reads '1e-4' as a string, so coerce numbers too."""
    val = yaml.safe_load(raw)
    if isinstance(val, str) and _NUMBER.match(val.strip()):
        return float(val)
    return val


def _build(cls, sub: dict):
    known = {f.name for f in fields(cls)}
    unknown = set(sub) - known
    if unknown:
        raise ValueError(f"Unknown keys for {cls.__name__}: {sorted(unknown)}")
    return cls(**sub)


def config_from_dict(d: dict) -> ExperimentConfig:
    d = dict(d)
    kwargs: dict[str, Any] = {}
    if "name" in d:
        kwargs["name"] = d.pop("name")
    for section, cls in _SECTIONS.items():
        kwargs[section] = _build(cls, d.pop(section, None) or {})
    if d:
        raise ValueError(f"Unknown top-level config keys: {sorted(d)}")
    return ExperimentConfig(**kwargs)


def load_config(path: Optional[str], overrides: Optional[List[str]] = None) -> ExperimentConfig:
    d = _load_yaml_with_base(Path(path).resolve()) if path else {}
    return config_from_dict(apply_overrides(d, overrides))


def config_to_dict(cfg: ExperimentConfig) -> dict:
    return asdict(cfg)


def save_config(cfg: ExperimentConfig, path: Union[str, Path]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(yaml.safe_dump(config_to_dict(cfg), sort_keys=False))
