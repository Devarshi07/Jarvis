#!/usr/bin/env python3
"""Thinking-mode robustness: how often does reasoning loop until the token cap?

Runs reasoning prompts (GSM8K-style word problems with known answers) in thinking mode and
reports: finished vs hit max_tokens (a loop), answer accuracy, and median reasoning length.

Usage: envs/vllm/bin/python scripts/think_check.py [--n 24] [--top-k 20] [--max-tokens 8192]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import re
import statistics
import sys
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).parent))
from smoke_test import load_api_key, reasoning_of  # noqa: E402

PROBLEMS = [
    ("A train travels 120 km in 1.5 hours. What is its average speed in km/h?", "80"),
    ("A shop sells pens at 3 for $2. How many dollars do 27 pens cost?", "18"),
    ("Tom has 3 times as many marbles as Ann. Together they have 48. How many does Tom have?", "36"),
    ("A rectangle has perimeter 50 and length 15. What is its area?", "150"),
    ("If 5 workers build a wall in 12 days, how many days do 6 workers need at the same rate?", "10"),
    ("What is 17% of 400?", "68"),
    ("A recipe needs 2.5 cups of flour per cake. How many cups for 7 cakes?", "17.5"),
    ("The sum of three consecutive integers is 72. What is the largest?", "25"),
    ("A car uses 6 liters per 100 km. How many liters for 350 km?", "21"),
    ("Sara reads 35 pages a day. How many days to finish a 420-page book?", "12"),
    ("A price rises from 80 to 100. What is the percentage increase?", "25"),
    ("How many minutes are there in 3.5 hours?", "210"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--top-k", type=int, default=20, help="-1 disables top-k")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--max-loops", type=int, help="exit 1 if more responses than this hit the cap (gate use)")
    ap.add_argument("--min-correct", type=int, help="exit 1 if fewer correct answers than this (gate use)")
    args = ap.parse_args()
    client = OpenAI(base_url=args.base_url, api_key=load_api_key(), timeout=3600)
    model = client.models.list().data[0].id

    def one(i):
        q, ans = PROBLEMS[i % len(PROBLEMS)]
        r = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": q + " Give the final number at the end."}],
            temperature=args.temperature, top_p=0.95, max_tokens=args.max_tokens, seed=1000 + i,
            extra_body={"top_k": args.top_k, "chat_template_kwargs": {"enable_thinking": True}})
        ch = r.choices[0]
        content = ch.message.content or ""
        nums = re.findall(r"-?\d+(?:\.\d+)?", content.replace(",", ""))
        correct = bool(nums) and nums[-1].rstrip("0").rstrip(".") == ans.rstrip("0").rstrip(".")
        return ch.finish_reason, correct, r.usage.completion_tokens, len(reasoning_of(ch.message))

    with cf.ThreadPoolExecutor(args.workers) as ex:
        rs = list(ex.map(one, range(args.n)))
    loops = sum(f == "length" for f, *_ in rs)
    acc = sum(c for _, c, *_ in rs)
    toks = statistics.median(t for _, _, t, _ in rs)
    print(f"{model} top_k={args.top_k} T={args.temperature}: loops(hit cap) {loops}/{args.n}, "
          f"correct {acc}/{args.n}, median completion {toks:.0f} tokens")
    if args.max_loops is not None and loops > args.max_loops:
        print(f"GATE FAIL: {loops} loops > {args.max_loops}")
        return 1
    if args.min_correct is not None and acc < args.min_correct:
        print(f"GATE FAIL: {acc} correct < {args.min_correct}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
