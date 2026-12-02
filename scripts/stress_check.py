#!/usr/bin/env python3
"""Rollout gate: peak-memory stress at the configured limits (3 concurrent long prompts + an image).

Born from the 2026-11-30 01:21 OOM: k=2 passed the smoke test, then 3 concurrent requests with a
1024-token mixed prefill exhausted VRAM. This drives the worst case the config allows at once:
max-num-seqs (3) long prompts, so the scheduler fills max-num-batched-tokens (2048) prefill chunks
while other sequences decode with k drafts, plus an image request (vision encoder activations)
in the same moment. Pass = every request completes with a sane answer and vLLM is still healthy.

    envs/vllm/bin/python scripts/stress_check.py [--prompt-tokens 6000] [--rounds 2]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_test import load_api_key, make_test_image  # noqa: E402

FILLER = ("The quick brown fox jumps over the lazy dog while the river keeps flowing past the old mill. "
          "Numbers like 3, 14, 159 and 2653 appear in the ledger next to names of towns. ")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--prompt-tokens", type=int, default=6000)
    ap.add_argument("--rounds", type=int, default=2)
    a = ap.parse_args()
    from openai import OpenAI

    client = OpenAI(base_url=a.base_url, api_key=load_api_key(), timeout=600)
    model = client.models.list().data[0].id
    reps = max(1, a.prompt_tokens // 40)

    def long_req(i: int) -> tuple[bool, str]:
        text = f"Document {i}:\n" + FILLER * reps + f"\nQuestion: what is {i} + {i}? Reply with the number only."
        r = client.chat.completions.create(
            model=model, temperature=0.7, max_tokens=256,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            messages=[{"role": "user", "content": text}])
        out = (r.choices[0].message.content or "").strip()
        return str(2 * i) in out, f"long#{i} ({r.usage.prompt_tokens} tok) -> {out[:40]!r}"

    def image_req() -> tuple[bool, str]:
        r = client.chat.completions.create(
            model=model, temperature=0.0, max_tokens=120,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": make_test_image()}},
                {"type": "text", "text": "What arithmetic problem is written in this image, what is its answer, "
                                         "and what color is the circle? Be brief."}]}])
        out = (r.choices[0].message.content or "").lower()
        return "12" in out and "red" in out, f"image -> {out[:60]!r}"

    ok_all = True
    for rnd in range(a.rounds):
        with cf.ThreadPoolExecutor(4) as ex:
            futs = [ex.submit(long_req, 7 + 10 * rnd + i) for i in range(3)] + [ex.submit(image_req)]
            for f in futs:
                try:
                    ok, msg = f.result()
                except Exception as e:  # a dead engine shows up as a connection error here
                    ok, msg = False, f"request failed: {type(e).__name__}: {str(e)[:120]}"
                ok_all &= ok
                print(f"  round {rnd + 1} [{'PASS' if ok else 'FAIL'}] {msg}")
    try:
        healthy = urllib.request.urlopen(a.base_url.rsplit("/v1", 1)[0] + "/health", timeout=10).status == 200
    except Exception:
        healthy = False
    print(f"  vLLM healthy after stress: {healthy}")
    ok_all &= healthy
    print("stress_check:", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
