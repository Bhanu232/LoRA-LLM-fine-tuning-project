"""Loading base models, applying LoRA / QLoRA / full fine-tuning, saving and reloading adapters."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import lora as scratch_lora
from .config import ExperimentConfig, LoraSpec, ModelConfig
from .utils import load_json, save_json

log = logging.getLogger(__name__)

_DTYPES = {"float32": torch.float32, "fp32": torch.float32, "float16": torch.float16,
           "fp16": torch.float16, "bfloat16": torch.bfloat16, "bf16": torch.bfloat16}


@dataclass
class Precision:
    load_dtype: torch.dtype            # dtype the (frozen or trainable) base weights are stored in
    amp_dtype: Optional[torch.dtype]   # autocast dtype, None = full fp32
    use_grad_scaler: bool              # fp16 autocast needs loss scaling

    def describe(self) -> dict:
        return {"load_dtype": str(self.load_dtype).replace("torch.", ""),
                "amp_dtype": str(self.amp_dtype).replace("torch.", "") if self.amp_dtype else None,
                "grad_scaler": self.use_grad_scaler}


def resolve_precision(cfg: ExperimentConfig, device: torch.device, training: bool = True) -> Precision:
    """Pick storage and compute dtypes.

    * CPU / MPS: fp32 throughout.
    * CUDA + LoRA/QLoRA: the frozen base is stored in half precision (the memory saving), adapters
      stay fp32, forward runs under autocast.
    * CUDA + full fine-tuning: fp32 master weights with autocast (standard mixed precision), since
      AdamW updates on half-precision weights are unstable and GradScaler cannot unscale fp16 grads.
    """
    mp = cfg.train.mixed_precision
    if device.type != "cuda" or mp == "no":
        amp = None
    elif mp == "auto":
        amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        amp = _DTYPES[mp]

    if cfg.model.dtype != "auto":
        load = _DTYPES[cfg.model.dtype]
    elif amp is None:
        load = torch.float32
    elif training and not cfg.lora.enabled:
        load = torch.float32
    else:
        load = amp
    return Precision(load, amp, use_grad_scaler=training and amp == torch.float16)


def load_tokenizer(name_or_path: str, trust_remote_code: bool = False):
    tok = AutoTokenizer.from_pretrained(name_or_path, trust_remote_code=trust_remote_code)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_base_model(model_cfg: ModelConfig, precision: Precision, device: torch.device,
                    name_or_path: Optional[str] = None) -> nn.Module:
    kwargs = dict(dtype=precision.load_dtype, trust_remote_code=model_cfg.trust_remote_code)
    if model_cfg.attn_implementation:
        kwargs["attn_implementation"] = model_cfg.attn_implementation
    if model_cfg.load_in_4bit:
        if device.type != "cuda":
            raise RuntimeError("load_in_4bit (QLoRA) needs a CUDA GPU and bitsandbytes")
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=precision.amp_dtype or torch.bfloat16,
        )
        kwargs["device_map"] = {"": device.index or 0}
    model = AutoModelForCausalLM.from_pretrained(name_or_path or model_cfg.name_or_path, **kwargs)
    if not model_cfg.load_in_4bit:
        model.to(device)
    return model


def apply_adaptation(model: nn.Module, cfg: ExperimentConfig) -> Tuple[nn.Module, dict]:
    """Turn a freshly loaded base model into the trainable model for this experiment."""
    spec, mcfg = cfg.lora, cfg.model
    info: dict = {"method": cfg.method}

    if mcfg.load_in_4bit:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=mcfg.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    elif mcfg.gradient_checkpointing:
        # transformers >= 5 renamed this; support both.
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if spec.enabled:
            model.enable_input_require_grads()
    if mcfg.gradient_checkpointing:
        model.config.use_cache = False

    if not spec.enabled:
        for p in model.parameters():
            p.requires_grad = True
    elif spec.impl == "peft":
        from peft import LoraConfig, get_peft_model

        peft_cfg = LoraConfig(
            r=spec.r, lora_alpha=spec.alpha, lora_dropout=spec.dropout,
            target_modules=spec.target_modules, bias="none", task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, peft_cfg)
    elif spec.impl == "scratch":
        if mcfg.load_in_4bit:
            raise ValueError("The scratch LoRA wraps nn.Linear only; use impl=peft for QLoRA")
        info["wrapped_modules"] = len(
            scratch_lora.inject_lora(model, spec.target_modules, spec.r, spec.alpha, spec.dropout)
        )
    else:
        raise ValueError(f"Unknown lora.impl {spec.impl!r}")

    info.update(count_parameters(model))
    return model, info


def count_parameters(model: nn.Module) -> dict:
    """Trainable vs total parameters. bitsandbytes 4-bit tensors pack two values per byte."""
    trainable = total = 0
    for p in model.parameters():
        n = p.numel()
        if p.__class__.__name__ == "Params4bit":
            n *= 2
        total += n
        if p.requires_grad:
            trainable += n
    return {"trainable_params": trainable, "total_params": total,
            "trainable_pct": round(100.0 * trainable / max(total, 1), 4)}


# ---------------------------------------------------------------- saving / loading

META_FILE = "adaptation_meta.json"


def save_trained(model: nn.Module, tokenizer, out_dir: str, cfg: ExperimentConfig) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spec = cfg.lora
    if not spec.enabled:
        model.save_pretrained(out)
    elif spec.impl == "peft":
        model.save_pretrained(out)
    else:
        from safetensors.torch import save_file

        save_file(scratch_lora.lora_state_dict(model), str(out / "lora_scratch.safetensors"))
    tokenizer.save_pretrained(out)
    save_json({"method": cfg.method, "impl": spec.impl if spec.enabled else None,
               "base_model": cfg.model.name_or_path, "r": spec.r, "alpha": spec.alpha,
               "dropout": spec.dropout, "target_modules": spec.target_modules,
               "load_in_4bit": cfg.model.load_in_4bit}, out / META_FILE)


def load_for_inference(cfg: ExperimentConfig, device: torch.device, adapter_dir: Optional[str] = None,
                       merge: bool = False) -> Tuple[nn.Module, object, dict]:
    """Load the base model, or base + trained adapter (optionally merged), ready for eval.

    Returns (model, tokenizer, info). ``adapter_dir`` may also hold a fully fine-tuned model.
    """
    precision = resolve_precision(cfg, device, training=False)
    info = {"variant": "base", "precision": precision.describe()}
    meta = load_json(Path(adapter_dir) / META_FILE) if adapter_dir else None

    if meta and meta["method"] == "full":
        tokenizer = load_tokenizer(adapter_dir, cfg.model.trust_remote_code)
        model = load_base_model(cfg.model, precision, device, name_or_path=adapter_dir)
        info["variant"] = "full-finetuned"
    else:
        tokenizer = load_tokenizer(cfg.model.name_or_path, cfg.model.trust_remote_code)
        model = load_base_model(cfg.model, precision, device)
        if meta and meta["impl"] == "peft":
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_dir)
            info["variant"] = "lora-adapter"
            if merge:
                if cfg.model.load_in_4bit:
                    log.warning("Not merging into a 4-bit base (lossy); evaluating unmerged adapter")
                else:
                    model = model.merge_and_unload()
                    info["variant"] = "lora-merged"
        elif meta and meta["impl"] == "scratch":
            from safetensors.torch import load_file

            scratch_lora.inject_lora(model, meta["target_modules"], meta["r"], meta["alpha"], 0.0)
            scratch_lora.load_lora_state_dict(model, load_file(str(Path(adapter_dir) / "lora_scratch.safetensors")))
            model.to(device)
            info["variant"] = "lora-adapter"
            if merge:
                scratch_lora.merge_lora(model)
                info["variant"] = "lora-merged"
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    info.update(count_parameters(model))
    try:
        info["model_memory_mb"] = round(model.get_memory_footprint() / 2**20, 1)
    except Exception:
        info["model_memory_mb"] = round(sum(p.numel() * p.element_size() for p in model.parameters()) / 2**20, 1)
    return model, tokenizer, info
