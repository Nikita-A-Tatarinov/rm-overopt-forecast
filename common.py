"""Shared helpers: IO, prompt formatting, reward-model scoring with explicit pooling."""
import json
from pathlib import Path

import numpy as np


# ------------------------------------------------------------------ IO
def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def alpaca_prompt(ex):
    """Turn an Alpaca record into a single user instruction."""
    if ex.get("input"):
        return f"{ex['instruction']}\n\n{ex['input']}"
    return ex["instruction"]


# ------------------------------------------------------------------ formatting
def proxy_text(prompt, response):
    """Plain-text format for the Pythia proxy RMs (no chat template)."""
    return f"Human: {prompt}\n\nAssistant: {response}"


def gold_text(tokenizer, prompt, response):
    conv = [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]
    return tokenizer.apply_chat_template(conv, tokenize=False)


# ------------------------------------------------------------------ reward models
def last_token_reward(model, input_ids, attention_mask):
    """Scalar reward read at the last non-padding token (right padding assumed).

    We pool explicitly instead of relying on HF's pad_token_id heuristic, which picks the
    wrong token when pad == eos and eos also appears inside the chat template (Llama-3).
    Works for Llama/GPT-NeoX *ForSequenceClassification (both expose `.score`).
    """
    import torch
    base = getattr(model, model.base_model_prefix)
    h = base(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
    idx = attention_mask.sum(dim=1) - 1
    pooled = h[torch.arange(h.size(0), device=h.device), idx]
    return model.score(pooled).squeeze(-1).float()


def load_rm(path, dtype="bfloat16", device="cuda"):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = AutoModelForSequenceClassification.from_pretrained(
        path, num_labels=1, torch_dtype=getattr(torch, dtype))
    model.config.pad_token_id = tok.pad_token_id
    return tok, model.to(device).eval()


def score_texts(model, tok, texts, max_len, batch_tokens=16384, device="cuda", add_special_tokens=True):
    """Score a list of strings. Batches by length for speed; returns np.array in input order."""
    import torch
    enc = [tok(t, truncation=True, max_length=max_len, add_special_tokens=add_special_tokens)["input_ids"]
           for t in texts]
    order = np.argsort([len(e) for e in enc])[::-1]
    out = np.zeros(len(texts), dtype=np.float32)
    i = 0
    with torch.no_grad():
        while i < len(order):
            L = len(enc[order[i]])
            bs = max(1, batch_tokens // max(L, 1))
            idx = order[i:i + bs]
            batch = tok.pad({"input_ids": [enc[j] for j in idx]}, return_tensors="pt")
            r = last_token_reward(model, batch["input_ids"].to(device), batch["attention_mask"].to(device))
            out[idx] = r.cpu().numpy()
            i += bs
    return out
