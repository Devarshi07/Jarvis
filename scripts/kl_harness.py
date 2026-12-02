#!/usr/bin/env python3
"""Measure how far a quantized model drifts from a reference model, token by token.

  make   Generate reference answers from the server currently running (the reference
         model), then score those same answers teacher-forced on that server, saving its
         top-20 logprobs per answer token. The reference server is only needed once.
  score  Teacher-force the saved reference answers through the server currently running
         (a candidate) and compare its logprobs with the saved reference ones.

Metrics, over answer tokens only:
  dNLL     mean extra negative log-likelihood the candidate assigns to the reference
           answer (nats/token; 0 = identical, lower is better)
  KL       approximate KL(ref || cand) over the reference's top-20 tokens (a token missing
           from the candidate's top-20 gets the candidate's lowest top-20 logprob)
  top1     fraction of positions where both models' most likely token agree

Usage:
  envs/vllm/bin/python scripts/kl_harness.py make  --tokenizer models/X --out eval/reference/ref.jsonl
  envs/vllm/bin/python scripts/kl_harness.py score --tokenizer models/X --ref eval/reference/ref.jsonl
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import math
import os
import pathlib
import random
import statistics
import sys

from openai import OpenAI
from transformers import AutoTokenizer

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPEC_BENCH = ROOT / "eval/datasets/spec_bench/question.jsonl"
EXTRA_PROMPTS = [
    ("code", "Write a Python function that returns the n-th Fibonacci number using memoization, with a docstring and two doctests."),
    ("code", "Explain what this does and fix the bug:\n```python\ndef avg(xs):\n    return sum(xs) / len(xs) if xs else sum(xs) / 0\n```"),
    ("code", "Write a SQL query that returns the top 3 customers by total order value from tables customers(id, name) and orders(id, customer_id, amount)."),
    ("tool", "You can call get_weather(city: str). The user asks: 'Should I take an umbrella in Tokyo today?' Reply with the JSON function call only."),
    ("json", "Return a JSON object with keys 'planet', 'moons' (integer) and 'has_rings' (boolean) for Saturn. JSON only."),
    ("multilingual", "Traduce al inglés y explica brevemente el sentido: 'Más vale pájaro en mano que ciento volando.'"),
    ("multilingual", "用三句话解释什么是量子纠缠。"),
]


def api_key() -> str:
    if os.environ.get("VLLM_API_KEY"):
        return os.environ["VLLM_API_KEY"]
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("VLLM_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("VLLM_API_KEY missing")


def build_prompts(n: int, seed: int = 0) -> list[dict]:
    rows = [json.loads(l) for l in SPEC_BENCH.read_text().splitlines() if l.strip()]
    if seed != 0:  # held-out sets never reuse a prompt from the seed-0 (calibration) set
        used = {p["text"] for p in build_prompts(96, 0)}
        rows = [r for r in rows if r["turns"][0] not in used]
    by_cat: dict[str, list] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r)
    rng = random.Random(seed)
    picked, cats = [], sorted(by_cat)
    want = n - (len(EXTRA_PROMPTS) if seed == 0 else 0)
    while len(picked) < want and any(by_cat.values()):
        for c in cats:
            if by_cat[c] and len(picked) < want:
                picked.append(by_cat[c].pop(rng.randrange(len(by_cat[c]))))
    prompts = [{"category": r["category"], "text": r["turns"][0]} for r in picked]
    if seed == 0:
        prompts += [{"category": c, "text": t} for c, t in EXTRA_PROMPTS]
    for p in prompts:  # reasoning-type prompts are scored in thinking mode
        p["thinking"] = p["category"] in ("math_reasoning", "math", "reasoning")
    return prompts


def prompt_ids(tok, text: str, thinking: bool) -> list[int]:
    return tok.apply_chat_template(
        [{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True,
        enable_thinking=thinking, return_dict=False,
    )


def teacher_forced(client: OpenAI, model: str, ids: list[int], start: int, k: int = 20):
    """Return per-position (actual token logprob, top-k dict) for positions >= start."""
    r = client.completions.create(
        model=model, prompt=ids, max_tokens=1, temperature=0.0,
        extra_body={"prompt_logprobs": k},
    )
    plp = r.choices[0].model_extra.get("prompt_logprobs") or getattr(r.choices[0], "prompt_logprobs")
    out = []
    for pos in range(start, len(ids)):
        entry = plp[pos] or {}
        top = {int(t): v["logprob"] for t, v in entry.items()}
        actual = top.get(ids[pos])
        out.append((actual, top))
    return out


def cmd_make(args, client, model, tok):
    prompts = build_prompts(args.n, seed=args.seed)

    def one(p):
        ids = prompt_ids(tok, p["text"], p["thinking"])
        r = client.completions.create(
            model=model, prompt=ids, temperature=0.0,
            max_tokens=args.max_tokens_think if p["thinking"] else args.max_tokens,
        )
        ans_ids = tok(r.choices[0].text, add_special_tokens=False)["input_ids"]
        full = ids + ans_ids
        tf = teacher_forced(client, model, full, len(ids))
        return {**p, "prompt_ids": ids, "answer_ids": ans_ids, "answer": r.choices[0].text,
                "ref": [[a, {str(t): v for t, v in top.items()}] for a, top in tf]}

    with cf.ThreadPoolExecutor(args.workers) as ex:
        rows = list(ex.map(one, prompts))
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    n_tok = sum(len(r["answer_ids"]) for r in rows)
    print(f"saved {len(rows)} reference answers ({n_tok} answer tokens) from '{model}' to {out}")


def cmd_score(args, client, model, tok):
    rows = [json.loads(l) for l in pathlib.Path(args.ref).read_text().splitlines() if l.strip()]

    def one(row):
        full = row["prompt_ids"] + row["answer_ids"]
        cand = teacher_forced(client, model, full, len(row["prompt_ids"]))
        dnll, kl, agree = [], [], []
        for (ref_actual, ref_top), (cand_actual, cand_top) in zip(row["ref"], cand):
            ref_top = {int(t): v for t, v in ref_top.items()}
            if ref_actual is not None and cand_actual is not None:
                dnll.append(ref_actual - cand_actual)
            if ref_top and cand_top:
                floor = min(cand_top.values())
                kl.append(sum(math.exp(lp) * (lp - cand_top.get(t, floor)) for t, lp in ref_top.items()))
                agree.append(max(ref_top, key=ref_top.get) == max(cand_top, key=cand_top.get))
        return row["category"], dnll, kl, agree

    with cf.ThreadPoolExecutor(args.workers) as ex:
        results = list(ex.map(one, rows))
    cats: dict[str, list] = {}
    all_d, all_k, all_a = [], [], []
    for cat, d, k, a in results:
        cats.setdefault(cat, [[], [], []])
        for lst, vals in zip(cats[cat], (d, k, a)):
            lst.extend(vals)
        all_d += d
        all_k += k
        all_a += a
    summary = {"model": model, "tokens": len(all_d), "dNLL": statistics.fmean(all_d),
               "KL": statistics.fmean(all_k), "top1": statistics.fmean(all_a),
               "by_category": {c: {"dNLL": statistics.fmean(v[0]) if v[0] else None,
                                   "KL": statistics.fmean(v[1]) if v[1] else None,
                                   "top1": statistics.fmean(v[2]) if v[2] else None}
                               for c, v in sorted(cats.items())}}
    print(f"{model}: dNLL {summary['dNLL']:+.4f}  KL {summary['KL']:.4f}  top1 {summary['top1']:.3f}  ({summary['tokens']} tokens)")
    worst = sorted(summary["by_category"].items(), key=lambda kv: -(kv[1]["KL"] or 0))[:4]
    print("  worst categories by KL:", ", ".join(f"{c} {v['KL']:.3f}" for c, v in worst))
    if args.save:
        pathlib.Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(args.save).write_text(json.dumps(summary, indent=2))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["make", "score"])
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--out", help="make: output JSONL")
    ap.add_argument("--ref", help="score: reference JSONL")
    ap.add_argument("--save", help="score: write summary JSON here")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--seed", type=int, default=0, help="prompt sampling seed (use a new one for held-out sets)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-tokens-think", type=int, default=768)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    client = OpenAI(base_url=args.base_url, api_key=api_key(), timeout=3600)
    model = client.models.list().data[0].id
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    (cmd_make if args.cmd == "make" else cmd_score)(args, client, model, tok)
    return 0


if __name__ == "__main__":
    sys.exit(main())
