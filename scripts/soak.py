#!/usr/bin/env python3
"""Soak test: N simulated users hammering the server with a realistic mix for a fixed time.

Each user loops over: short chat, long-document Q&A (~8-20K tokens), image question,
tool call, thinking-mode reasoning. Reports errors, per-request decode speed over time
(to catch slowdowns/leaks) and whether the server stayed up.

Usage: envs/vllm/bin/python scripts/soak.py [--minutes 60] [--users 3]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import random
import statistics
import sys
import time

from openai import AsyncOpenAI

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from smoke_test import load_api_key, make_test_image  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
SPEC = [json.loads(l) for l in (ROOT / "eval/datasets/spec_bench/question.jsonl").read_text().splitlines() if l]
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]


def long_document(rng: random.Random) -> str:
    paras = [r["turns"][0] for r in rng.sample(SPEC, 60)]
    target = rng.randint(30_000, 75_000)  # characters ~ 8-20K tokens
    doc = []
    while sum(map(len, doc)) < target:
        doc.append(rng.choice(paras))
    secret = f"The vault code is {rng.randint(1000, 9999)}."
    doc.insert(rng.randrange(len(doc)), secret)
    return "\n\n".join(doc), secret.split()[-1].rstrip(".")


async def one_request(client, model, kind: str, rng: random.Random) -> dict:
    t0 = time.perf_counter()
    extra = {"chat_template_kwargs": {"enable_thinking": kind == "think"}}
    kw: dict = {"temperature": 0.7, "max_tokens": 512, "stream": True,
                "stream_options": {"include_usage": True}, "extra_body": extra}
    check = None
    if kind == "short":
        msgs = [{"role": "user", "content": rng.choice(SPEC)["turns"][0]}]
    elif kind == "long":
        doc, code = long_document(rng)
        msgs = [{"role": "user", "content": doc + "\n\nWhat is the vault code mentioned above? Reply with the number only."}]
        kw["max_tokens"] = 32
        check = code
    elif kind == "image":
        msgs = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": make_test_image()}},
                                             {"type": "text", "text": "What is written in the image and its answer?"}]}]
        check = "12"
    elif kind == "tool":
        msgs = [{"role": "user", "content": f"What's the weather in {rng.choice(['Paris', 'Tokyo', 'Lima'])}?"}]
        kw.update(tools=TOOLS, tool_choice="auto", stream=False)
        kw.pop("stream_options")
    else:  # think
        msgs = [{"role": "user", "content": "A store sells pens at 3 for $2. How much do 27 pens cost? Explain briefly."}]
        kw["max_tokens"] = 4096
        check = "18"
    first = None
    text, toks = "", 0
    if kw.get("stream"):
        stream = await client.chat.completions.create(model=model, messages=msgs, **kw)
        async for ch in stream:
            if ch.usage:
                toks = ch.usage.completion_tokens
            if ch.choices and ch.choices[0].delta:
                d = ch.choices[0].delta
                piece = (d.content or "") + (getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None) or "")
                if piece and first is None:
                    first = time.perf_counter()
                text += d.content or ""
    else:
        r = await client.chat.completions.create(model=model, messages=msgs, **kw)
        first = time.perf_counter()
        toks = r.usage.completion_tokens if r.usage else 0
        calls = r.choices[0].message.tool_calls or []
        text = calls[0].function.name if calls else (r.choices[0].message.content or "")
        check = "get_weather"
    t1 = time.perf_counter()
    tps = (toks - 1) / (t1 - first) if first and toks > 1 and t1 > first else None
    return {"kind": kind, "ok": check is None or check in text, "tps": tps, "ttft": (first or t1) - t0,
            "secs": t1 - t0, "t": t1}


async def user(uid: int, client, model, deadline: float, results: list, errors: list):
    rng = random.Random(uid)
    kinds = ["short", "long", "image", "tool", "think"]
    i = 0
    while time.time() < deadline:
        kind = kinds[(uid + i) % len(kinds)]
        i += 1
        try:
            results.append(await one_request(client, model, kind, rng))
        except Exception as e:  # record and keep going
            errors.append(f"user{uid} {kind}: {type(e).__name__}: {str(e)[:160]}")
            await asyncio.sleep(5)


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--users", type=int, default=3)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    args = ap.parse_args()
    client = AsyncOpenAI(base_url=args.base_url, api_key=load_api_key(), timeout=900)
    model = (await client.models.list()).data[0].id
    start, deadline = time.time(), time.time() + args.minutes * 60
    results, errors = [], []
    await asyncio.gather(*(user(u, client, model, deadline, results, errors) for u in range(args.users)))
    by_kind: dict[str, list] = {}
    for r in results:
        by_kind.setdefault(r["kind"], []).append(r)
    print(f"soak: {args.users} users x {args.minutes:.0f} min -> {len(results)} requests, {len(errors)} errors")
    for k, rs in sorted(by_kind.items()):
        tps = [r["tps"] for r in rs if r["tps"]]
        print(f"  {k:<6} n={len(rs):<4} correct={sum(r['ok'] for r in rs)}/{len(rs)}  "
              f"tok/s p50={statistics.median(tps) if tps else 0:.1f}  TTFT p50={statistics.median(r['ttft'] for r in rs):.1f}s")
    # drift: decode speed in first vs last quarter of the run (short + think requests)
    span = max(r["t"] for r in results) - start if results else 0
    early = [r["tps"] for r in results if r["tps"] and r["kind"] in ("short", "think") and r["t"] - start < span / 4]
    late = [r["tps"] for r in results if r["tps"] and r["kind"] in ("short", "think") and r["t"] - start > 3 * span / 4]
    if early and late:
        print(f"  decode drift: first quarter {statistics.median(early):.1f} tok/s -> last quarter {statistics.median(late):.1f} tok/s")
    for e in errors[:10]:
        print("  ERROR", e)
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
