import torch
from torch import nn

from lora_ft.lora import LoRALinear, inject_lora, lora_state_dict, merge_lora
from lora_ft.model import count_parameters
from lora_ft.tiny_model import build_model


def test_zero_init_matches_base():
    torch.manual_seed(0)
    base = nn.Linear(32, 48)
    x = torch.randn(4, 7, 32)
    expected = base(x)
    layer = LoRALinear(base, r=4, alpha=8)
    assert torch.allclose(layer(x), expected, atol=1e-6)


def test_update_is_low_rank_and_scaled():
    torch.manual_seed(0)
    layer = LoRALinear(nn.Linear(16, 24), r=3, alpha=12)
    nn.init.normal_(layer.lora_B)
    x = torch.randn(5, 16)
    manual = layer.base(x) + (12 / 3) * x @ layer.lora_A.t() @ layer.lora_B.t()
    assert torch.allclose(layer(x), manual, atol=1e-5)
    assert torch.linalg.matrix_rank(layer.delta_weight()) <= 3


def test_merge_unmerge_roundtrip():
    torch.manual_seed(0)
    layer = LoRALinear(nn.Linear(16, 16), r=4, alpha=8)
    nn.init.normal_(layer.lora_B)
    x = torch.randn(3, 16)
    before = layer(x)
    w0 = layer.base.weight.clone()
    layer.merge()
    assert torch.allclose(layer(x), before, atol=1e-5)
    layer.unmerge()
    assert torch.allclose(layer.base.weight, w0, atol=1e-6)


def test_inject_freezes_base_and_counts_params():
    model = build_model(vocab_size=100, hidden=32, layers=2, heads=4)
    names = inject_lora(model, ["q_proj", "v_proj"], r=4, alpha=8)
    assert len(names) == 4
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    q = model.model.layers[0].self_attn.q_proj
    v = model.model.layers[0].self_attn.v_proj
    expected = 2 * 4 * ((q.in_features + q.out_features) + (v.in_features + v.out_features))
    assert trainable == expected
    assert all("lora_" in k for k in lora_state_dict(model))


def test_scratch_matches_peft_param_count_and_output():
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)
    ids = torch.randint(0, 100, (2, 9))
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

    m1 = build_model(100, hidden=32, layers=2, heads=4)
    state = {k: v.clone() for k, v in m1.state_dict().items()}
    inject_lora(m1, targets, r=4, alpha=8)
    m2 = build_model(100, hidden=32, layers=2, heads=4)
    m2.load_state_dict(state)
    m2 = get_peft_model(m2, LoraConfig(r=4, lora_alpha=8, target_modules=targets, task_type="CAUSAL_LM"))
    assert count_parameters(m1)["trainable_params"] == count_parameters(m2)["trainable_params"]
    # both start as the identity update (B = 0)
    m1.eval(); m2.eval()
    assert torch.allclose(m1(ids).logits, m2(ids).logits, atol=1e-5)


def test_all_linear_skips_lm_head_and_merge_restores_plain_linear():
    torch.manual_seed(0)
    model = build_model(100, hidden=32, layers=1, heads=4).eval()
    inject_lora(model, "all-linear", r=2, alpha=4)
    assert not isinstance(model.lm_head, LoRALinear)
    for m in model.modules():
        if isinstance(m, LoRALinear):
            nn.init.normal_(m.lora_B, std=0.1)
    ids = torch.randint(0, 100, (1, 6))
    before = model(ids).logits
    merge_lora(model)
    assert not any(isinstance(m, LoRALinear) for m in model.modules())
    assert torch.allclose(model(ids).logits, before, atol=1e-4)
