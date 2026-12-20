"""Dataset builders that write the unified {instruction, input, output} JSONL format.

* ``support_tickets`` - synthetic, offline, domain-specific classification of customer-support
  tickets into 5 categories. The test split mixes in two held-out phrasing templates per
  category, so it measures generalisation to wording never seen in training.
* ``ag_news``         - news topic classification (4 labels), from the Hugging Face Hub.
* ``dolly``           - open-ended instruction following (databricks-dolly-15k), from the Hub.
"""
from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, List

from .utils import save_json, write_jsonl

TICKET_LABELS = ["billing", "technical_issue", "account_access", "shipping", "product_question"]
TICKET_INSTRUCTION = (
    "Classify the customer support ticket into exactly one category: "
    + ", ".join(TICKET_LABELS) + ". Respond with the category name only."
)

_TEMPLATES: Dict[str, List[str]] = {
    "billing": [
        "I was charged {amount} twice for my {product} subscription this month.",
        "My invoice for {month} shows {amount} but my plan should cost less.",
        "Can I get a refund for the {amount} payment I made by mistake?",
        "Why did my card get billed {amount} after I cancelled my {product} plan?",
        "The discount code was not applied and I paid the full {amount}.",
        "Please update the VAT number on my invoices from {month}.",
        "I need a copy of the receipt for order {order}, the amount was {amount}.",
        "My payment of {amount} failed but the money left my bank account.",
        # held out (test only)
        "There's an unexpected {amount} line on my statement from you, what is it for?",
        "How do I switch my {product} plan from monthly to annual billing?",
    ],
    "technical_issue": [
        "The {product} app crashes every time I open it on my {device}.",
        "I keep getting error {error} when I try to sync my data.",
        "The {product} dashboard has been loading forever since this morning.",
        "After the latest update, {feature} stopped working on my {device}.",
        "Uploads fail halfway with error {error}.",
        "The {product} integration returns a timeout every few minutes.",
        "Notifications are not arriving on my {device} anymore.",
        "The export button does nothing when I click it in {product}.",
        # held out
        "Your software freezes my {device} whenever I enable {feature}.",
        "Getting a blank white screen and code {error} after logging in to {product}.",
    ],
    "account_access": [
        "I can't log in to my account, it says my password is wrong.",
        "I never received the two-factor code on my {device}.",
        "My account was locked after too many login attempts.",
        "How do I reset my password? The reset email never arrives.",
        "I think someone else accessed my account from a new {device}.",
        "I changed my email address and now I can't sign in.",
        "Please delete my account and all associated data.",
        "The single sign-on button sends me back to the login page.",
        # held out
        "My username isn't recognised even though I've had an account for years.",
        "I'm stuck in a verification loop and cannot get into my profile.",
    ],
    "shipping": [
        "My order {order} still hasn't arrived after {days} days.",
        "The tracking for order {order} hasn't updated since it left the warehouse.",
        "{carrier} says my parcel was delivered but I never got it.",
        "Can I change the delivery address for order {order}?",
        "The box for order {order} arrived damaged.",
        "Do you ship to Ireland, and how long does delivery take?",
        "I received the wrong item in order {order}.",
        "When will order {order} be dispatched? It's been {days} days.",
        # held out
        "The courier left my package with a neighbour I don't know, order {order}.",
        "Is express delivery available with {carrier} for my next order?",
    ],
    "product_question": [
        "Does {product} support {feature}?",
        "What is the difference between the Basic and Pro versions of {product}?",
        "Can {product} be used on a {device}?",
        "Is there a limit on how many users can share one {product} workspace?",
        "Does {product} work offline?",
        "Which file formats can I import into {product}?",
        "Are you planning to add {feature} to {product}?",
        "Is {product} compatible with screen readers?",
        # held out
        "I'm evaluating {product} for my team; does it include {feature} out of the box?",
        "What are the system requirements for running {product} on a {device}?",
    ],
}
_N_TRAIN_TEMPLATES = 8

_SLOTS = {
    "amount": ["£9.99", "£19.99", "$49", "€120", "£4.50", "$300"],
    "product": ["CloudNote", "TaskFlow", "PhotoVault", "DataPilot", "MeetSpace"],
    "month": ["January", "March", "June", "September", "November"],
    "order": ["#48213", "#99102", "#10457", "#77230", "#31008", "#62591"],
    "device": ["iPhone", "Android phone", "Windows laptop", "MacBook", "iPad", "Chromebook"],
    "error": ["500", "E-1023", "403", "SYNC_FAILED", "0x80070005", "TIMEOUT"],
    "feature": ["dark mode", "calendar sync", "two-factor login", "bulk export", "offline mode", "API access"],
    "carrier": ["Royal Mail", "DPD", "UPS", "Evri", "DHL"],
    "days": ["5", "7", "10", "14", "21"],
    "name": ["Sam", "Priya", "Alex", "Jordan", "Chen", "Fatima"],
}
_OPENERS = ["", "", "Hi, ", "Hello team, ", "Urgent: ", "Good morning. ", "Hey there, ", "Quick question: "]
_CLOSERS = ["", "", " Thanks.", " Please help.", " Regards, {name}.", " Can someone look into this?",
            " Appreciate it!", " This is really frustrating."]


def _render(template: str, rng: random.Random) -> str:
    text = rng.choice(_OPENERS) + template + rng.choice(_CLOSERS)
    return text.format(**{k: rng.choice(v) for k, v in _SLOTS.items()})


def make_support_tickets(n_train: int = 2000, n_val: int = 200, n_test: int = 400,
                         seed: int = 0) -> Dict[str, List[dict]]:
    rng = random.Random(seed)

    def sample(n: int, allow_heldout: bool) -> List[dict]:
        rows = []
        for i in range(n):
            label = TICKET_LABELS[i % len(TICKET_LABELS)]
            pool = _TEMPLATES[label]
            if allow_heldout and rng.random() < 0.5:
                template = rng.choice(pool[_N_TRAIN_TEMPLATES:])
            else:
                template = rng.choice(pool[:_N_TRAIN_TEMPLATES])
            rows.append({"instruction": TICKET_INSTRUCTION, "input": _render(template, rng), "output": label})
        rng.shuffle(rows)
        return rows

    return {"train": sample(n_train, False), "validation": sample(n_val, False), "test": sample(n_test, True)}


def _from_hub_ag_news(seed: int, n_train: int, n_val: int, n_test: int) -> Dict[str, List[dict]]:
    from datasets import load_dataset

    names = ["world", "sports", "business", "science_technology"]
    instr = ("Classify the news article into exactly one topic: " + ", ".join(names)
             + ". Respond with the topic name only.")
    ds = load_dataset("fancyzhx/ag_news")
    train = ds["train"].shuffle(seed=seed)
    conv = lambda r: {"instruction": instr, "input": r["text"], "output": names[r["label"]]}
    return {
        "train": [conv(r) for r in train.select(range(n_train))],
        "validation": [conv(r) for r in train.select(range(n_train, n_train + n_val))],
        "test": [conv(r) for r in ds["test"].shuffle(seed=seed).select(range(n_test))],
    }, names


def _from_hub_dolly(seed: int, n_train: int, n_val: int, n_test: int) -> Dict[str, List[dict]]:
    from datasets import load_dataset

    ds = load_dataset("databricks/databricks-dolly-15k")["train"].shuffle(seed=seed)
    rows = [{"instruction": r["instruction"], "input": r["context"], "output": r["response"]} for r in ds]
    return {"train": rows[:n_train], "validation": rows[n_train:n_train + n_val],
            "test": rows[n_train + n_val:n_train + n_val + n_test]}


def build_dataset(name: str, out_dir: str, seed: int = 0, n_train: int = 2000, n_val: int = 200,
                  n_test: int = 400) -> Path:
    out = Path(out_dir)
    if name == "support_tickets":
        splits = make_support_tickets(n_train, n_val, n_test, seed)
        meta = {"task_type": "classification", "labels": TICKET_LABELS,
                "notes": "test split: ~50% of examples use phrasing templates held out from training"}
    elif name == "ag_news":
        splits, labels = _from_hub_ag_news(seed, n_train, n_val, n_test)
        meta = {"task_type": "classification", "labels": labels}
    elif name == "dolly":
        splits = _from_hub_dolly(seed, n_train, n_val, n_test)
        meta = {"task_type": "generation", "labels": None}
    else:
        raise ValueError(f"Unknown dataset {name!r}")
    for split, rows in splits.items():
        write_jsonl(rows, out / f"{split}.jsonl")
    meta.update({"name": name, "seed": seed, "sizes": {k: len(v) for k, v in splits.items()}})
    save_json(meta, out / "meta.json")
    return out
