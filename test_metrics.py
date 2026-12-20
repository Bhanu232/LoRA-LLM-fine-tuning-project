import pytest

from lora_ft.metrics import classification_metrics, compute_metrics, extract_label, rouge_l, token_f1
from lora_ft.report import pareto_front

LABELS = ["billing", "technical_issue", "shipping"]


def test_extract_label():
    assert extract_label("Billing.", LABELS) == "billing"
    assert extract_label("The category is technical issue", LABELS) == "technical_issue"
    assert extract_label("shipping, not billing", LABELS) == "shipping"
    assert extract_label("no idea", LABELS) is None


def test_classification_metrics():
    m = classification_metrics(["billing", "shipping", "garbage", "shipping"],
                               ["billing", "shipping", "technical_issue", "billing"], LABELS)
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["invalid_label_rate"] == pytest.approx(0.25)
    # per-class F1: billing 2/3, technical 0, shipping 2/3
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0 + 2 / 3) / 3)


def test_text_metrics():
    assert token_f1("the cat sat", "the cat sat") == 1.0
    assert token_f1("a b", "c d") == 0.0
    assert rouge_l("a b c d", "a c d") == pytest.approx(2 * 0.75 * 1.0 / 1.75)
    m = compute_metrics(["Hello world!"], ["hello world"])
    assert m["exact_match"] == 1.0


def test_pareto():
    rows = [{"name": "a", "c": 1, "q": 0.5}, {"name": "b", "c": 2, "q": 0.9},
            {"name": "c", "c": 3, "q": 0.8}, {"name": "d", "c": 1, "q": 0.4}]
    assert pareto_front(rows, "c", "q") == ["a", "b"]
