"""End-to-end: train -> save -> reload -> evaluate, for each adaptation method, on CPU."""
import pytest
import torch

from lora_ft.config import load_config
from lora_ft.evaluate import evaluate_model
from lora_ft.model import load_for_inference
from lora_ft.train import train
from lora_ft.utils import get_device

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def _cfg(assets, out, extra):
    return load_config(str(ROOT / "configs/smoke_test.yaml"), [
        f"model.name_or_path={assets['model']}", f"data.dataset_dir={assets['data']}",
        f"train.output_dir={out}", "train.max_steps=4", "train.batch_size=4", "train.eval_every=2",
        "eval.max_samples=8", "eval.latency_samples=2", "eval.latency_warmup=1", "eval.max_new_tokens=4",
        *extra])


@pytest.mark.parametrize("extra,expect_method", [
    ([], "lora-peft"),
    (["lora.impl=scratch"], "lora-scratch"),
    (["lora.enabled=false"], "full"),
    (["model.gradient_checkpointing=true"], "lora-peft"),
])
def test_train_and_evaluate(tiny_assets, tmp_path, extra, expect_method):
    cfg = _cfg(tiny_assets, tmp_path / "run", extra)
    m = train(cfg)
    assert m["method"] == expect_method and m["optimizer_steps"] == 4
    assert 0 < m["trainable_params"] <= m["total_params"]
    if expect_method == "full":
        assert m["trainable_params"] == m["total_params"]
    device = get_device()
    model, tok, info = load_for_inference(cfg, device, str(tmp_path / "run/adapter"))
    metrics, records = evaluate_model(model, tok, cfg, device)
    assert len(records) == 8 and 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["latency_mean_ms"] > 0


@pytest.mark.parametrize("impl", ["peft", "scratch"])
def test_merged_adapter_matches_unmerged(tiny_assets, tmp_path, impl):
    cfg = _cfg(tiny_assets, tmp_path / "run", [f"lora.impl={impl}", "train.lr=0.05"])
    train(cfg)
    device = get_device()
    ids = torch.randint(5, 100, (2, 12), device=device)
    a, _, _ = load_for_inference(cfg, device, str(tmp_path / "run/adapter"), merge=False)
    b, _, info = load_for_inference(cfg, device, str(tmp_path / "run/adapter"), merge=True)
    base, _, _ = load_for_inference(cfg, device, None)
    assert info["variant"] == "lora-merged"
    with torch.no_grad():
        la, lb, l0 = a(ids).logits, b(ids).logits, base(ids).logits
    assert torch.allclose(la, lb, atol=1e-4)
    assert not torch.allclose(la, l0, atol=1e-4)  # the adapter actually changed the model
