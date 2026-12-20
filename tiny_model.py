"""Build a tiny Llama-architecture model + BPE tokenizer locally, with no downloads.

Used for CPU smoke tests and unit tests. It shares the module names of real Llama/Qwen/Mistral
checkpoints (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj), so every config
and code path is exercised exactly as with a real model. To make the "base model" meaningful,
it can be briefly pre-trained as a language model on raw text (no instruction format).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from .data import TEMPLATES

SPECIALS = ["<unk>", "<s>", "</s>", "<pad>"]


def build_tokenizer(texts: Iterable[str], vocab_size: int = 2048) -> PreTrainedTokenizerFast:
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, special_tokens=SPECIALS,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(list(texts), trainer=trainer)
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A", pair="<s> $A <s> $B", special_tokens=[("<s>", tok.token_to_id("<s>"))])
    return PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", eos_token="</s>",
                                   pad_token="<pad>", unk_token="<unk>")


def build_model(vocab_size: int, hidden: int = 128, layers: int = 4, heads: int = 4) -> LlamaForCausalLM:
    cfg = LlamaConfig(
        vocab_size=vocab_size, hidden_size=hidden, intermediate_size=hidden * 8 // 3,
        num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=heads // 2,
        max_position_embeddings=1024, bos_token_id=1, eos_token_id=2, pad_token_id=3,
        tie_word_embeddings=False,
    )
    return LlamaForCausalLM(cfg)


def pretrain_lm(model, tokenizer, texts: List[str], steps: int = 200, batch_size: int = 16,
                lr: float = 3e-3, seed: int = 0) -> List[float]:
    """Plain next-token prediction on raw text so the base model knows the vocabulary."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    losses = []
    for _ in range(steps):
        idx = torch.randint(len(texts), (batch_size,), generator=g).tolist()
        # EOS is appended so the base model knows how to stop, like any real pretrained LM.
        enc = tokenizer([texts[i] + tokenizer.eos_token for i in idx], return_tensors="pt", padding=True, truncation=True, max_length=128)
        labels = enc["input_ids"].masked_fill(enc["attention_mask"] == 0, -100)
        loss = model(**enc, labels=labels).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(float(loss.detach()))
    model.eval()
    return losses


def make_tiny_model(out_dir: str, corpus: List[str], pretrain_steps: int = 200, seed: int = 0,
                    hidden: int = 128, layers: int = 4) -> Path:
    torch.manual_seed(seed)
    template_text = [t for v in TEMPLATES.values() for t in v.values()]
    tokenizer = build_tokenizer(corpus + template_text * 20)
    model = build_model(len(tokenizer), hidden=hidden, layers=layers)
    if pretrain_steps > 0:
        pretrain_lm(model, tokenizer, corpus, steps=pretrain_steps, seed=seed)
    out = Path(out_dir)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    return out
