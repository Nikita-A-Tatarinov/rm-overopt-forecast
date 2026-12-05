"""Sample responses from the initial policy with vLLM (temperature 1, top_p 1).

  --split rm_train   ->  RM_SAMPLES_PER_PROMPT samples/prompt  (for proxy-RM comparisons)
  --split bon_eval   ->  BON_N samples/prompt                  (for best-of-n curves)

Output: data/samples_{split}.jsonl with fields pid, prompt, k (sample index), response.
Rows for one prompt are contiguous and ordered by k.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from common import read_jsonl, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["rm_train", "bon_eval"])
    ap.add_argument("--policy", default=C.POLICY)
    ap.add_argument("--chunk", type=int, default=250, help="samples per vLLM request (memory)")
    ap.add_argument("--tp", type=int, default=1, help="tensor parallel size")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams
    rows = read_jsonl(C.DATA / f"prompts_{args.split}.jsonl")
    n_total = C.RM_SAMPLES_PER_PROMPT if args.split == "rm_train" else C.BON_N

    llm = LLM(model=args.policy, tensor_parallel_size=args.tp, seed=0)
    tok = llm.get_tokenizer()
    texts = [tok.apply_chat_template([{"role": "user", "content": r["prompt"]}], tokenize=False,
                                     add_generation_prompt=True) for r in rows]

    responses = [[] for _ in rows]
    done, c = 0, 0
    while done < n_total:
        n = min(args.chunk, n_total - done)
        sp = SamplingParams(n=n, temperature=C.TEMPERATURE, top_p=1.0, top_k=-1, repetition_penalty=1.0, min_p=0.0,
                            max_tokens=C.MAX_NEW_TOKENS, seed=1000 + c)
        outs = llm.generate(texts, sp)
        for i, o in enumerate(outs):
            responses[i].extend(x.text for x in o.outputs)
        done += n
        c += 1
        print(f"{done}/{n_total} samples per prompt", flush=True)

    out = [{"pid": r["pid"], "prompt": r["prompt"], "k": k, "response": resp}
           for r, resps in zip(rows, responses) for k, resp in enumerate(resps)]
    write_jsonl(C.DATA / f"samples_{args.split}.jsonl", out)
    print("wrote", len(out))


if __name__ == "__main__":
    main()
