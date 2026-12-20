"""Text-quality metrics: label accuracy / macro-F1, exact match, token F1 and ROUGE-L."""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, List, Optional, Sequence

import numpy as np

_NON_WORD = re.compile(r"[^\w\s]")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = _NON_WORD.sub(" ", text.lower())
    return _SPACES.sub(" ", text).strip()


def exact_match(pred: str, ref: str) -> float:
    return float(normalize(pred) == normalize(ref))


def token_f1(pred: str, ref: str) -> float:
    p, r = normalize(pred).split(), normalize(ref).split()
    if not p or not r:
        return float(p == r)
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(p), common / len(r)
    return 2 * precision * recall / (precision + recall)


def _lcs(a: Sequence[str], b: Sequence[str]) -> int:
    if not a or not b:
        return 0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(pred: str, ref: str) -> float:
    p, r = normalize(pred).split(), normalize(ref).split()
    lcs = _lcs(p, r)
    if lcs == 0:
        return 0.0
    precision, recall = lcs / len(p), lcs / len(r)
    return 2 * precision * recall / (precision + recall)


def extract_label(pred: str, labels: Sequence[str]) -> Optional[str]:
    """Map free text to a label: exact match first, else the label mentioned earliest."""
    norm = normalize(pred)
    by_norm = {normalize(l): l for l in labels}
    if norm in by_norm:
        return by_norm[norm]
    padded = f" {norm} "
    best, best_pos = None, None
    for l in labels:
        for variant in {normalize(l), normalize(l.replace("_", " "))}:
            pos = padded.find(f" {variant} ")
            if pos >= 0 and (best_pos is None or pos < best_pos):
                best, best_pos = l, pos
    return best


def classification_metrics(preds: List[str], refs: List[str], labels: Sequence[str]) -> Dict[str, object]:
    labels = list(labels)
    idx = {l: i for i, l in enumerate(labels)}
    mapped = [extract_label(p, labels) for p in preds]
    k = len(labels)
    conf = np.zeros((k, k + 1), dtype=int)  # last column = no valid label produced
    for m, r in zip(mapped, refs):
        conf[idx[r], idx[m] if m is not None else k] += 1
    tp = np.diag(conf[:, :k]).astype(float)
    predicted = conf[:, :k].sum(axis=0).astype(float)
    actual = conf.sum(axis=1).astype(float)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros_like(tp),
                   where=(precision + recall) > 0)
    present = actual > 0
    return {
        "accuracy": float(tp.sum() / max(len(refs), 1)),
        "macro_f1": float(f1[present].mean()) if present.any() else 0.0,
        "invalid_label_rate": float(conf[:, k].sum() / max(len(refs), 1)),
        "per_class_f1": {l: round(float(f), 4) for l, f in zip(labels, f1)},
        "confusion_matrix": {"labels": labels + ["<invalid>"], "rows=true,cols=pred": conf.tolist()},
    }


def compute_metrics(preds: List[str], refs: List[str], task_type: str = "generation",
                    labels: Optional[Sequence[str]] = None) -> Dict[str, object]:
    out: Dict[str, object] = {
        "exact_match": float(np.mean([exact_match(p, r) for p, r in zip(preds, refs)])),
        "token_f1": float(np.mean([token_f1(p, r) for p, r in zip(preds, refs)])),
        "rouge_l": float(np.mean([rouge_l(p, r) for p, r in zip(preds, refs)])),
    }
    if task_type == "classification" and labels:
        out.update(classification_metrics(preds, refs, labels))
    return out
