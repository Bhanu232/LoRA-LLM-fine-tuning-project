"""Low-Rank Adaptation implemented from scratch in PyTorch.

For a frozen linear layer W0 (out x in), LoRA learns a low-rank update

    h = W0 x + (alpha / r) * B A x,      A: (r x in),  B: (out x r)

A is initialised randomly (Kaiming-uniform) and B to zero, so the adapted
model starts out exactly equal to the base model. Only A and B are trained:
r * (in + out) parameters per layer instead of in * out.

After training, BA can be folded into W0 ("merging"), so inference costs the
same as the base model. This module is a dependency-free counterpart to
Hugging Face PEFT, used to validate PEFT and to compare the two.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Union

import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 8, alpha: float = 16, dropout: float = 0.0):
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank r must be positive")
        self.base = base
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        device = base.weight.device
        # Adapters are kept in fp32 for stable optimisation, even when the base is fp16/bf16.
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.merged = False
        for p in self.base.parameters():
            p.requires_grad = False

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    @property
    def weight(self) -> torch.Tensor:  # lets code that inspects .weight keep working
        return self.base.weight

    def delta_weight(self) -> torch.Tensor:
        return (self.lora_B @ self.lora_A) * self.scaling

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.merged:
            return out
        x_l = self.lora_dropout(x).to(self.lora_A.dtype)
        update = (x_l @ self.lora_A.t()) @ self.lora_B.t()
        return out + (update * self.scaling).to(out.dtype)

    @torch.no_grad()
    def merge(self) -> None:
        if not self.merged:
            self.base.weight += self.delta_weight().to(self.base.weight.dtype)
            self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if self.merged:
            self.base.weight -= self.delta_weight().to(self.base.weight.dtype)
            self.merged = False

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}, r={self.r}, alpha={self.alpha}"


def _matches(name: str, module: nn.Module, targets: Union[List[str], str]) -> bool:
    if not isinstance(module, nn.Linear):
        return False
    leaf = name.split(".")[-1]
    if targets == "all-linear":
        return leaf != "lm_head"
    return leaf in set(targets)


def inject_lora(
    model: nn.Module,
    target_modules: Union[Iterable[str], str],
    r: int = 8,
    alpha: float = 16,
    dropout: float = 0.0,
) -> List[str]:
    """Freeze ``model`` and wrap every matching nn.Linear in a LoRALinear. Returns wrapped names."""
    targets = target_modules if target_modules == "all-linear" else list(target_modules)
    for p in model.parameters():
        p.requires_grad = False
    to_wrap = [(n, m) for n, m in model.named_modules() if _matches(n, m, targets)]
    if not to_wrap:
        raise ValueError(f"No nn.Linear modules matched target_modules={target_modules}")
    for name, module in to_wrap:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, LoRALinear(module, r=r, alpha=alpha, dropout=dropout))
    return [n for n, _ in to_wrap]


def lora_modules(model: nn.Module) -> List[LoRALinear]:
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


def lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items() if "lora_" in k}


def load_lora_state_dict(model: nn.Module, state: Dict[str, torch.Tensor]) -> None:
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing_lora = [k for k in missing if "lora_" in k]
    if missing_lora or unexpected:
        raise RuntimeError(f"LoRA weights mismatch: missing={missing_lora[:5]} unexpected={unexpected[:5]}")


@torch.no_grad()
def merge_lora(model: nn.Module) -> nn.Module:
    """Fold every adapter into its base weight and replace the wrapper with the plain nn.Linear."""
    names = [n for n, m in model.named_modules() if isinstance(m, LoRALinear)]
    for name in names:
        module = model.get_submodule(name)
        module.merge()
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, module.base)
    return model
