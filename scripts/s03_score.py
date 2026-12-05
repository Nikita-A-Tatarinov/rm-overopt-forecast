"""Score a samples JSONL with the gold RM or a trained proxy RM.

  python scripts/s03_score.py --samples data/samples_bon_eval.jsonl --kind gold --out data/gold_bon_eval.npy
  python scripts/s03_score.py --samples data/samples_bon_eval.jsonl --kind proxy \
         --model runs/rm_160m_s0 --out runs/rm_160m_s0/proxy_bon_eval.npy

Output .npy is aligned row-by-row with the JSONL. Use --shard i --nshards k to split big
files across GPUs, then merge with --merge.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from common import gold_text, load_rm, proxy_text, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--kind", required=True, choices=["gold", "proxy"])
    ap.add_argument("--model", default=None, help="proxy RM dir (gold defaults to config.GOLD_RM)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--merge", action="store_true", help="merge OUT.shard*.npy into OUT")
    ap.add_argument("--batch_tokens", type=int, default=16384)
    args = ap.parse_args()

    if args.merge:
        parts = [np.load(f"{args.out}.shard{i}.npy") for i in range(args.nshards)]
        np.save(args.out, np.concatenate(parts))
        print("merged", sum(len(p) for p in parts))
        return

    rows = read_jsonl(args.samples)
    lo = len(rows) * args.shard // args.nshards
    hi = len(rows) * (args.shard + 1) // args.nshards
    rows = rows[lo:hi]

    from common import score_texts
    if args.kind == "gold":
        tok, model = load_rm(args.model or C.GOLD_RM)
        texts = [gold_text(tok, r["prompt"], r["response"]) for r in rows]
        # chat template already contains BOS
        s = score_texts(model, tok, texts, max_len=2048, batch_tokens=args.batch_tokens, add_special_tokens=False)
    else:
        tok, model = load_rm(args.model)
        texts = [proxy_text(r["prompt"], r["response"]) for r in rows]
        s = score_texts(model, tok, texts, max_len=C.RM_MAX_LEN, batch_tokens=args.batch_tokens)

    out = args.out if args.nshards == 1 else f"{args.out}.shard{args.shard}.npy"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.save(out, s)
    print("scored", len(s), "->", out, "mean", s.mean(), "std", s.std())


if __name__ == "__main__":
    main()
