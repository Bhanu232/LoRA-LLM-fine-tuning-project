import pytest

from lora_ft.config import load_config

ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


def test_inheritance_and_overrides():
    cfg = load_config(str(ROOT / "configs/qlora_qwen0.5b.yaml"), ["lora.r=4", "train.lr=1e-4"])
    assert cfg.model.load_in_4bit and cfg.lora.r == 4 and cfg.train.lr == pytest.approx(1e-4)
    assert cfg.lora.target_modules[-1] == "down_proj"  # inherited from the base file
    assert cfg.method == "qlora-peft"


def test_unknown_key_rejected():
    with pytest.raises(ValueError):
        load_config(str(ROOT / "configs/smoke_test.yaml"), ["lora.rank=4"])


@pytest.mark.parametrize("name", ["lora_qwen0.5b", "qlora_qwen0.5b", "full_ft_qwen0.5b",
                                  "lora_qwen1.5b_dolly", "smoke_test"])
def test_all_configs_load(name):
    load_config(str(ROOT / f"configs/{name}.yaml"))
