"""Instruction data: prompt templates, tokenisation with prompt masking, and padding collator.

Every split is a JSONL file of ``{"instruction", "input", "output"}`` records.
``meta.json`` next to the splits records the task type (``classification`` or
``generation``) and, for classification, the label set.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import Dataset

from .utils import load_json, load_jsonl

IGNORE_INDEX = -100

TEMPLATES: Dict[str, Dict[str, str]] = {
    "alpaca": {
        "with_input": (
            "Below is an instruction that describes a task, paired with an input that provides "
            "further context. Write a response that appropriately completes the request.\n\n"
            "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
        ),
        "no_input": (
            "Below is an instruction that describes a task. Write a response that appropriately "
            "completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:\n"
        ),
    },
    "plain": {
        "with_input": "{instruction}\n\n{input}\n\nAnswer: ",
        "no_input": "{instruction}\n\nAnswer: ",
    },
}

REQUIRED_FIELDS = ("instruction", "output")


def build_prompt(example: dict, template: str = "alpaca") -> str:
    t = TEMPLATES[template]
    if example.get("input"):
        return t["with_input"].format(instruction=example["instruction"], input=example["input"])
    return t["no_input"].format(instruction=example["instruction"])


def load_split(dataset_dir: str, split: str, max_samples: Optional[int] = None) -> List[dict]:
    path = Path(dataset_dir) / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/prepare_data.py first.")
    rows = load_jsonl(path)
    for i, r in enumerate(rows):
        missing = [f for f in REQUIRED_FIELDS if f not in r]
        if missing:
            raise ValueError(f"{path}:{i + 1} missing fields {missing}")
    return rows[:max_samples] if max_samples else rows


def load_meta(dataset_dir: str) -> dict:
    path = Path(dataset_dir) / "meta.json"
    return load_json(path) if path.exists() else {"task_type": "generation", "labels": None}


def tokenize_example(
    example: dict, tokenizer, max_seq_len: int, template: str = "alpaca", mask_prompt: bool = True
) -> Dict[str, List[int]]:
    """Tokenise prompt and response separately so the boundary is exact.

    labels = IGNORE_INDEX over the prompt (if mask_prompt) and the response ids + EOS after it,
    so the loss only teaches the model to produce the response. When the pair is too long,
    the response keeps at least half the budget and the prompt is cut from the left, which
    preserves the "### Response:" header right before the answer.
    """
    prompt_ids = tokenizer(build_prompt(example, template), add_special_tokens=True)["input_ids"]
    answer_ids = tokenizer(example["output"], add_special_tokens=False)["input_ids"]
    if tokenizer.eos_token_id is not None:
        answer_ids = answer_ids + [tokenizer.eos_token_id]

    if len(prompt_ids) + len(answer_ids) > max_seq_len:
        answer_ids = answer_ids[: max(max_seq_len // 2, max_seq_len - len(prompt_ids))]
        keep = max_seq_len - len(answer_ids)
        prompt_ids = prompt_ids[-keep:] if keep > 0 else []

    input_ids = prompt_ids + answer_ids
    prompt_labels = [IGNORE_INDEX] * len(prompt_ids) if mask_prompt else list(prompt_ids)
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": prompt_labels + answer_ids,
    }


class InstructionDataset(Dataset):
    def __init__(self, examples: List[dict], tokenizer, max_seq_len: int, template: str = "alpaca",
                 mask_prompt: bool = True):
        self.examples = examples
        self.features = [
            tokenize_example(e, tokenizer, max_seq_len, template, mask_prompt) for e in examples
        ]

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.features[idx]

    def stats(self) -> dict:
        lengths = [len(f["input_ids"]) for f in self.features]
        targets = [sum(1 for t in f["labels"] if t != IGNORE_INDEX) for f in self.features]
        return {
            "num_examples": len(lengths),
            "mean_seq_len": round(sum(lengths) / max(len(lengths), 1), 1),
            "max_seq_len": max(lengths, default=0),
            "total_tokens": sum(lengths),
            "total_target_tokens": sum(targets),
        }


@dataclass
class CausalLMCollator:
    """Right-pads a batch; padded label positions are IGNORE_INDEX."""

    pad_token_id: int
    pad_to_multiple_of: Optional[int] = 8

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        if self.pad_to_multiple_of:
            m = self.pad_to_multiple_of
            max_len = ((max_len + m - 1) // m) * m
        batch = {"input_ids": [], "attention_mask": [], "labels": []}
        for f in features:
            pad = max_len - len(f["input_ids"])
            batch["input_ids"].append(f["input_ids"] + [self.pad_token_id] * pad)
            batch["attention_mask"].append(f["attention_mask"] + [0] * pad)
            batch["labels"].append(f["labels"] + [IGNORE_INDEX] * pad)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in batch.items()}
