"""Split Alpaca instructions into disjoint prompt sets.

Outputs data/prompts_{rm_train,bon_eval,rl_train,rl_eval}.jsonl  (fields: pid, prompt)
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from common import alpaca_prompt, write_jsonl


def main():
    from datasets import load_dataset
    ds = load_dataset(C.PROMPT_DATASET, split="train")
    prompts = sorted({alpaca_prompt(ex).strip() for ex in ds if len(alpaca_prompt(ex)) < 1500})
    random.Random(1234).shuffle(prompts)
    a, b, c = C.N_BON_EVAL, C.N_BON_EVAL + C.N_RL_EVAL, C.N_BON_EVAL + C.N_RL_EVAL + C.N_RL_TRAIN
    splits = {"bon_eval": prompts[:a], "rl_eval": prompts[a:b], "rl_train": prompts[b:c], "rm_train": prompts[c:]}
    for name, ps in splits.items():
        write_jsonl(C.DATA / f"prompts_{name}.jsonl", [{"pid": f"{name}-{i}", "prompt": p} for i, p in enumerate(ps)])
        print(name, len(ps))


if __name__ == "__main__":
    main()
