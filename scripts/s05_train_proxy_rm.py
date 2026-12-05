"""Train one proxy reward model (Bradley-Terry loss) on gold-labeled comparisons.

  python scripts/s05_train_proxy_rm.py --size 160m --seed 0
  -> runs/rm_160m_s0/  (HF model + tokenizer + metrics.json)

The seed controls the reward-head initialization and the data order. Optionally
--n_train subsamples the training comparisons (seeded) for data-size sweeps.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from common import last_token_reward, proxy_text, read_jsonl


def batches(rows, bs):
    for i in range(0, len(rows), bs):
        yield rows[i:i + bs]


def encode_pairs(tok, rows, device):
    texts = [proxy_text(r["prompt"], r["chosen"]) for r in rows] + \
            [proxy_text(r["prompt"], r["rejected"]) for r in rows]
    enc = tok(texts, truncation=True, max_length=C.RM_MAX_LEN, padding=True, return_tensors="pt")
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def evaluate(model, tok, rows, device, bs=32):
    import torch
    import torch.nn.functional as F
    model.eval()
    losses, accs = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for b in batches(rows, bs):
            ids, am = encode_pairs(tok, b, device)
            r = last_token_reward(model, ids, am)
            diff = r[:len(b)] - r[len(b):]
            losses.append(-F.logsigmoid(diff).sum().item())
            accs.append((diff > 0).float().sum().item())
    model.train()
    return sum(losses) / len(rows), sum(accs) / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True, choices=list(C.PROXY_SIZES))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n_train", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

    out = Path(args.out or C.RUNS / f"rm_{args.size}_s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda"

    train = read_jsonl(C.DATA / "comparisons_train.jsonl")
    val = read_jsonl(C.DATA / "comparisons_val.jsonl")
    rng = random.Random(args.seed)
    rng.shuffle(train)
    if args.n_train:
        train = train[:args.n_train]

    hf_id, _ = C.PROXY_SIZES[args.size]
    tok = AutoTokenizer.from_pretrained(hf_id)
    tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    torch.manual_seed(args.seed)  # head init depends on seed
    model = AutoModelForSequenceClassification.from_pretrained(hf_id, num_labels=1, torch_dtype=torch.float32)
    model.config.pad_token_id = tok.pad_token_id
    if args.size in ("1b",):
        model.gradient_checkpointing_enable()
    model.to(device).train()

    accum = C.RM_BATCH // C.RM_MICRO_BATCH
    steps = math.ceil(len(train) / C.RM_BATCH) * C.RM_EPOCHS
    opt = torch.optim.AdamW(model.parameters(), lr=C.RM_LR[args.size], weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, int(C.RM_WARMUP_FRAC * steps), steps)

    log, step, t0 = [], 0, time.time()
    for epoch in range(C.RM_EPOCHS):
        for big in batches(train, C.RM_BATCH):
            opt.zero_grad(set_to_none=True)
            tot = 0.0
            for b in batches(big, C.RM_MICRO_BATCH):
                ids, am = encode_pairs(tok, b, device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    r = last_token_reward(model, ids, am)
                loss = -F.logsigmoid(r[:len(b)] - r[len(b):]).mean() * len(b) / len(big)
                loss.backward()
                tot += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            if step % 50 == 0:
                print(f"step {step}/{steps} loss {tot:.4f} {time.time()-t0:.0f}s", flush=True)
                log.append({"step": step, "train_loss": tot})

    val_loss, val_acc = evaluate(model, tok, val, device)
    print(f"val loss {val_loss:.4f} acc {val_acc:.4f}")
    model.save_pretrained(out)
    tok.save_pretrained(out)
    json.dump({"size": args.size, "seed": args.seed, "n_train": len(train), "val_loss": val_loss,
               "val_acc": val_acc, "params": C.PROXY_SIZES[args.size][1], "log": log},
              open(out / "metrics.json", "w"), indent=1)


if __name__ == "__main__":
    main()
