from transformers import AutoTokenizer

from lora_ft.data import IGNORE_INDEX, CausalLMCollator, build_prompt, tokenize_example

EX = {"instruction": "Classify the ticket.", "input": "My parcel is late.", "output": "shipping"}


def test_prompt_contains_parts():
    p = build_prompt(EX)
    assert "Classify the ticket." in p and "My parcel is late." in p and p.endswith("### Response:\n")
    assert "### Input" not in build_prompt({**EX, "input": ""})


def test_prompt_masking_and_eos(tiny_assets):
    tok = AutoTokenizer.from_pretrained(tiny_assets["model"])
    f = tokenize_example(EX, tok, max_seq_len=256)
    n_prompt = len(tok(build_prompt(EX))["input_ids"])
    assert f["labels"][:n_prompt] == [IGNORE_INDEX] * n_prompt
    assert f["labels"][n_prompt:] == f["input_ids"][n_prompt:]
    assert f["input_ids"][-1] == tok.eos_token_id
    assert tok.decode(f["input_ids"][n_prompt:], skip_special_tokens=True) == "shipping"
    unmasked = tokenize_example(EX, tok, 256, mask_prompt=False)
    assert IGNORE_INDEX not in unmasked["labels"]


def test_truncation_keeps_answer_and_response_header(tiny_assets):
    tok = AutoTokenizer.from_pretrained(tiny_assets["model"])
    long = {**EX, "input": "very long text " * 200}
    f = tokenize_example(long, tok, max_seq_len=64)
    assert len(f["input_ids"]) == 64
    assert f["input_ids"][-1] == tok.eos_token_id
    assert "Response" in tok.decode(f["input_ids"])


def test_collator_pads_right_and_ignores_pad():
    c = CausalLMCollator(pad_token_id=0, pad_to_multiple_of=8)
    b = c([{"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1], "labels": [-100, 6, 7]},
           {"input_ids": [5], "attention_mask": [1], "labels": [5]}])
    assert b["input_ids"].shape == (2, 8)
    assert b["attention_mask"][1].tolist() == [1] + [0] * 7
    assert b["labels"][1, 1:].eq(IGNORE_INDEX).all()
