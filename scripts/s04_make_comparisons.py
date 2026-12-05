"""Build synthetic preference comparisons labeled by the gold RM (Gao et al. §2.1).

Pairs disjoint samples of the same prompt: (0,1), (2,3), ...  The sample with the higher gold
score is 'chosen' (deterministic hard labels). Splits off RM_VAL_FRAC *by prompt* for validation.
Output: data/comparisons_{train,val}.jsonl  (prompt, chosen, rejected, gold_margin)
"""
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from common import read_jsonl, write_jsonl


def main():
    rows = read_jsonl(C.DATA / "samples_rm_train.jsonl")
    gold = np.load(C.DATA / "gold_rm_train.npy")
    assert len(rows) == len(gold)
    by_pid = defaultdict(list)
    for r, g in zip(rows, gold):
        by_pid[r["pid"]].append((r, float(g)))

    pids = sorted(by_pid)
    random.Random(0).shuffle(pids)
    n_val = int(len(pids) * C.RM_VAL_FRAC)
    split_of = {p: ("val" if i < n_val else "train") for i, p in enumerate(pids)}

    out = {"train": [], "val": []}
    for pid in pids:
        items = by_pid[pid]
        for a in range(0, len(items) - 1, 2):
            (ra, ga), (rb, gb) = items[a], items[a + 1]
            if ga == gb or ra["response"] == rb["response"]:
                continue
            ch, rj = (ra, rb) if ga > gb else (rb, ra)
            out[split_of[pid]].append({"prompt": ra["prompt"], "chosen": ch["response"],
                                       "rejected": rj["response"], "gold_margin": abs(ga - gb)})
    for k, v in out.items():
        write_jsonl(C.DATA / f"comparisons_{k}.jsonl", v)
        print(k, len(v))


if __name__ == "__main__":
    main()
