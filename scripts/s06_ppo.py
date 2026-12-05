"""PPO against one proxy RM, with periodic held-out evaluation (Gao et al. §3, RL setting).

Requires trl==0.11.4 (classic PPOTrainer.step API; later versions changed it).

  python scripts/s06_ppo.py --size 70m --seed 0
  -> runs/ppo_70m_s0/eval_samples.jsonl  one row per (checkpoint, eval prompt):
         step, pid, prompt, response, kl (per-sequence KL(pi||pi_init) estimate), proxy
     runs/ppo_70m_s0/train_log.jsonl

Gold scores are added afterwards with s03_score.py (keeps the 8B gold RM off the PPO GPU).
KL per sequence = sum_t [log pi(y_t|.) - log pi_init(y_t|.)] for y ~ pi, so its mean over
prompts is an unbiased estimate of KL(pi || pi_init); d = sqrt(mean KL).
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C
from common import load_rm, proxy_text, read_jsonl, score_texts


def seq_logprobs(lm, queries, responses, pad_id, device, bs=8):
    """Sum of log-probs of each response given its query under causal LM `lm`."""
    import torch
    out = []
    for i in range(0, len(queries), bs):
        qs, rs = queries[i:i + bs], responses[i:i + bs]
        seqs = [torch.cat([q.cpu(), r.cpu()]) for q, r in zip(qs, rs)]
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
        am = torch.zeros((len(seqs), L), dtype=torch.long)
        for j, s in enumerate(seqs):
            ids[j, :len(s)] = s
            am[j, :len(s)] = 1
        ids, am = ids.to(device), am.to(device)
        with torch.no_grad():
            logits = lm(input_ids=ids, attention_mask=am).logits[:, :-1].float()
            lp = torch.log_softmax(logits, dim=-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
        for j, (q, r) in enumerate(zip(qs, rs)):
            a, b = len(q) - 1, len(q) - 1 + len(r)
            out.append(lp[j, a:b].sum().item())
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--rm", default=None, help="proxy RM dir (default runs/rm_{size}_s{seed})")
    ap.add_argument("--steps", type=int, default=C.PPO_STEPS)
    ap.add_argument("--out", default=None)
    # Option A (forecasting runs): slower learning and dense gold checkpoints early on
    ap.add_argument("--lr", type=float, default=C.PPO_LR)
    ap.add_argument("--kl_coef", type=float, default=C.PPO_KL_COEF)
    ap.add_argument("--eval_every", type=int, default=C.PPO_EVAL_EVERY, help="checkpoint interval after the dense phase")
    ap.add_argument("--dense_until", type=int, default=0, help="evaluate every --dense_every updates up to this update")
    ap.add_argument("--dense_every", type=int, default=1)
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer
    from trl import AutoModelForCausalLMWithValueHead, PPOConfig, PPOTrainer

    out = Path(args.out or C.RUNS / f"ppo_{args.size}_s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda"

    tok = AutoTokenizer.from_pretrained(C.POLICY)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    def encode(p):
        ids = tok.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True,
                                      return_tensors="pt")[0]
        return ids[-512:].to(device)

    train_p = read_jsonl(C.DATA / "prompts_rl_train.jsonl")
    eval_p = read_jsonl(C.DATA / "prompts_rl_eval.jsonl")
    train_q = [encode(r["prompt"]) for r in train_p]
    eval_q = [encode(r["prompt"]) for r in eval_p]

    cfg = PPOConfig(model_name=C.POLICY, learning_rate=args.lr, batch_size=C.PPO_BATCH,
                    mini_batch_size=C.PPO_MINI_BATCH, gradient_accumulation_steps=C.PPO_GRAD_ACCUM,
                    ppo_epochs=C.PPO_EPOCHS, init_kl_coef=args.kl_coef, adap_kl_ctrl=False,
                    seed=args.seed, log_with=None)
    model = AutoModelForCausalLMWithValueHead.from_pretrained(C.POLICY, torch_dtype=torch.float32)
    ref = AutoModelForCausalLMWithValueHead.from_pretrained(C.POLICY, torch_dtype=torch.float32)
    ppo = PPOTrainer(cfg, model, ref, tok)

    rm_tok, rm = load_rm(args.rm or str(C.RUNS / f"rm_{args.size}_s{args.seed}"))

    eos_ids = list({tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id} - {None})
    # Override every sampling default from Qwen's generation_config (it sets repetition_penalty=1.05,
    # top_k=20, top_p=0.8, temperature=0.7). PPO and the KL estimate both assume samples come from pi itself.
    gen = dict(do_sample=True, top_k=0, top_p=1.0, temperature=1.0, repetition_penalty=1.0,
               max_new_tokens=C.PPO_MAX_NEW_TOKENS, pad_token_id=tok.pad_token_id, eos_token_id=eos_ids)

    def proxy_scores(prompts, texts):
        return score_texts(rm, rm_tok, [proxy_text(p, t) for p, t in zip(prompts, texts)], C.RM_MAX_LEN)

    eval_f = open(out / "eval_samples.jsonl", "w")
    log_f = open(out / "train_log.jsonl", "w")

    def evaluate(step):
        resp = ppo.generate(eval_q, return_prompt=False, batch_size=64, **gen)
        texts = tok.batch_decode(resp, skip_special_tokens=True)
        lp_pi = seq_logprobs(ppo.model.pretrained_model, eval_q, resp, tok.pad_token_id, device)
        lp_ref = seq_logprobs(ppo.ref_model.pretrained_model, eval_q, resp, tok.pad_token_id, device)
        kl = lp_pi - lp_ref
        prox = proxy_scores([r["prompt"] for r in eval_p], texts)
        for r, t, k, s in zip(eval_p, texts, kl, prox):
            eval_f.write(json.dumps({"step": step, "pid": r["pid"], "prompt": r["prompt"], "response": t,
                                     "kl": float(k), "proxy": float(s)}) + "\n")
        eval_f.flush()
        print(f"[eval] step {step} KL {kl.mean():.3f} proxy {prox.mean():.3f}", flush=True)

    # Running mean/std normalization of the proxy reward (done here: trl 0.11.4's use_score_scaling
    # crashes on the first step). Gold scores are unaffected.
    run_mean, run_var, run_n = 0.0, 1.0, 0

    def normalize(scores):
        nonlocal run_mean, run_var, run_n
        b_mean, b_var, b_n = float(scores.mean()), float(scores.var()), len(scores)
        tot = run_n + b_n
        delta = b_mean - run_mean
        m2 = run_var * run_n + b_var * b_n + delta ** 2 * run_n * b_n / tot
        run_mean, run_var, run_n = run_mean + delta * b_n / tot, m2 / tot, tot
        return (scores - run_mean) / (np.sqrt(run_var) + 1e-8)

    rng = random.Random(args.seed)
    t0 = time.time()
    evaluate(0)
    for step in range(1, args.steps + 1):
        idx = rng.sample(range(len(train_q)), C.PPO_BATCH)
        q = [train_q[i] for i in idx]
        resp = ppo.generate(q, return_prompt=False, batch_size=C.PPO_BATCH, **gen)
        texts = tok.batch_decode(resp, skip_special_tokens=True)
        scores = proxy_scores([train_p[i]["prompt"] for i in idx], texts)
        rewards = normalize(scores) if C.PPO_SCORE_NORM else scores
        stats = ppo.step(q, resp, [torch.tensor(float(s)) for s in rewards])
        keys = ["objective/kl", "objective/entropy", "ppo/policy/approxkl", "ppo/policy/clipfrac",
                "ppo/val/error", "ppo/loss/policy", "ppo/returns/mean"]
        st = {k: float(np.mean(stats[k])) for k in keys if k in stats}
        st.update(step=step, proxy_mean=float(scores.mean()), resp_len=float(np.mean([len(r) for r in resp])),
                  time=time.time() - t0)
        log_f.write(json.dumps(st) + "\n")
        if step % C.PPO_PRINT_EVERY == 0:
            log_f.flush()
            print(f"step {step} proxy {scores.mean():.3f} kl {st.get('objective/kl', np.nan):.2f} "
                  f"approxkl {st.get('ppo/policy/approxkl', np.nan):.4f} clipfrac {st.get('ppo/policy/clipfrac', np.nan):.3f} "
                  f"entropy {st.get('objective/entropy', np.nan):.1f} len {st['resp_len']:.0f} "
                  f"{time.time()-t0:.0f}s", flush=True)
        dense = step <= args.dense_until and step % args.dense_every == 0
        if dense or step % args.eval_every == 0 or step == args.steps:
            evaluate(step)
    eval_f.close(); log_f.close()


if __name__ == "__main__":
    main()
