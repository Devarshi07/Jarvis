#!/usr/bin/env python3
"""Long-context gate: can the server actually take a ~120K-token prompt and recall a fact from it?

Builds a haystack of varied filler sentences sized with the model's tokenizer, hides a random
7-digit passkey at each --depths fraction, and asks for it (thinking off, temperature 0). Every
sample must return the exact passkey. This proves the whole 128K path end to end: the prompt fits
max-model-len, prefill runs without OOM, and 4-bit KV still supports precise retrieval at that range.

Usage: envs/vllm/bin/python scripts/longctx_check.py [--tokens 120000] [--depths 0.25 0.75]
Exit 0 = all samples correct. Requests run one at a time: one 128K request fills the KV pool.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

from openai import OpenAI
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from smoke_test import load_api_key  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SUBJECTS = ["The river", "A merchant", "The old clock", "Every lighthouse", "The committee", "A small boat",
            "The orchard", "Our neighbor", "The library", "A distant storm", "The baker", "The mountain road"]
VERBS = ["noticed", "carried", "remembered", "described", "ignored", "measured", "painted", "followed"]
OBJECTS = ["the morning fog", "a quiet melody", "the harvest numbers", "an unfinished letter", "the tide tables",
           "a faded map", "the evening bells", "a wooden crate", "the price of salt", "a row of lanterns"]


def haystack(tok, n_tokens: int, rng: random.Random) -> list[str]:
    sents, count = [], 0
    while count < n_tokens:
        chunk = [f"{rng.choice(SUBJECTS)} {rng.choice(VERBS)} {rng.choice(OBJECTS)} on day {rng.randint(1, 999)}."
                 for _ in range(200)]
        count += len(tok(" ".join(chunk), add_special_tokens=False)["input_ids"])
        sents.extend(chunk)
    return sents


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--tokens", type=int, default=120000, help="approx prompt tokens")
    ap.add_argument("--depths", type=float, nargs="+", default=[0.25, 0.75])
    ap.add_argument("--tokenizer", default=str(ROOT / "models/qwen3.5-9b-bf16"))
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    client = OpenAI(base_url=a.base_url, api_key=load_api_key(), timeout=1800)
    model = client.models.list().data[0].id
    rng = random.Random(a.seed)
    fails = 0
    for depth in a.depths:
        sents = haystack(tok, a.tokens, rng)
        key = str(rng.randint(1_000_000, 9_999_999))
        sents.insert(int(len(sents) * depth), f"IMPORTANT: the secret passkey is {key}. Remember the passkey {key}.")
        prompt = ("Below is a long document. Somewhere inside it is a secret passkey.\n\n" + " ".join(sents)
                  + "\n\nWhat is the secret passkey? Reply with only the 7-digit number.")
        n = len(tok(prompt, add_special_tokens=False)["input_ids"])
        t0 = time.time()
        r = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}], max_tokens=24, temperature=0.0,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        dt = time.time() - t0
        got = (r.choices[0].message.content or "").strip()
        ok = key in got
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} depth {depth:.0%}: {r.usage.prompt_tokens} prompt tokens "
              f"(tokenizer {n}), {dt:.1f}s, expected {key}, got {got[:40]!r}")
    print(f"longctx: {len(a.depths) - fails}/{len(a.depths)} correct")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
