import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.fixture(scope="session")
def tiny_assets(tmp_path_factory):
    """Dataset + tiny model built once per test session (no network)."""
    from lora_ft.datasets import build_dataset
    from lora_ft.data import load_split
    from lora_ft.tiny_model import make_tiny_model

    root = tmp_path_factory.mktemp("assets")
    data_dir = build_dataset("support_tickets", str(root / "data"), n_train=120, n_val=20, n_test=20)
    corpus = [r["input"] for r in load_split(str(data_dir), "train")] + [load_split(str(data_dir), "train")[0]["instruction"]]
    model_dir = make_tiny_model(str(root / "model"), corpus, pretrain_steps=5)
    return {"data": str(data_dir), "model": str(model_dir), "root": root}
