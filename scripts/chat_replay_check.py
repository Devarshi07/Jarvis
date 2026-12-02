#!/usr/bin/env python3
"""Rollout gate: replay the shape of a real web-search chat, then check VRAM headroom.

Born from the 2026-11-30 02:30:40 production OOM. One user, thinking on, tool definitions in the
request, a ~10.9K-token prompt whose first 7,168 tokens came from the prefix cache; the next
2,048-token prefill chunk asked for 96 MiB in the MTP layer's gate_up GEMM with 86 MiB free and
244 MiB reserved-but-fragmented. stress_check (3 x 6K, thinking off, no tools, no prefix reuse)
and longctx_check (one 120K prompt) both passed on that config an hour earlier.

This gate grows one conversation turn by turn the way Open WebUI does (system prompt + tools,
assistant tool calls, ~2K-token search results), so every request after the first is a prefix-cache
hit followed by full 2,048-token chunks. It then runs 3 concurrent branches of the same chat, and
finally reads free VRAM from nvidia-smi. The caching allocator keeps what it reserved at peak, so
free memory after the replay is the margin left beyond the worst moment the replay reached.

Run it LAST in the gate list so it inherits the fragmentation the earlier gates leave behind.

    envs/vllm/bin/python scripts/chat_replay_check.py [--turns 6] [--min-free-mib 160]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import random
import subprocess
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_test import load_api_key  # noqa: E402

TOOLS = [
    {"type": "function", "function": {
        "name": "search_web", "description": "Search the web and return result titles, links and snippets.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "fetch_url", "description": "Fetch a web page and return its main text.",
        "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}},
    {"type": "function", "function": {
        "name": "ask_user", "description": "Ask the user 1-3 multiple-choice questions (2-3 options each).",
        "parameters": {"type": "object", "properties": {"questions": {"type": "array", "items": {
            "type": "object", "properties": {"id": {"type": "string"}, "question": {"type": "string"},
                                             "options": {"type": "array", "items": {"type": "string"}}}}}},
            "required": ["questions"]}}},
]
SYSTEM = ("You are a helpful assistant. Today is Monday, 2026-11-30. When you use web search, results are "
          "snippets and may be stale; prefer the newest and most official source and cite pages as links.\n\n"
          + "Guidelines: " + " ".join(f"Rule {i}: be accurate, be brief, and check dates before recommending "
                                      f"seasonal activities." for i in range(1, 260)))
PLACES = ["Harbor Walk", "Public Garden", "Castle Island", "the Esplanade", "Navy Yard", "the North End",
          "Beacon Hill", "Seaport", "Fenway", "Back Bay", "Jamaica Plain", "the Arboretum", "Cambridge"]


def search_result(rng: random.Random, n_items: int = 14) -> str:
    items = []
    for _ in range(n_items):
        p = rng.choice(PLACES)
        items.append({"title": f"{p}: things to do this week | Guide {rng.randint(1, 999)}",
                      "link": f"https://example.org/{p.replace(' ', '-').lower()}/{rng.randint(1000, 9999)}",
                      "snippet": f"{p} is open daily from {rng.randint(6, 10)} AM. Winter hours apply from "
                                 f"November {rng.randint(1, 30)}. Tickets cost ${rng.randint(0, 40)}; free on "
                                 f"Thursdays after {rng.randint(4, 7)} PM. Visitors recommend arriving early "
                                 f"and bringing warm layers; the waterfront wind is strong in late autumn."})
    return json.dumps(items)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--turns", type=int, default=6, help="tool-call rounds appended to the conversation")
    ap.add_argument("--branches", type=int, default=3, help="concurrent continuations at the end")
    ap.add_argument("--min-free-mib", type=int, default=160, help="free VRAM required after the replay")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    from openai import OpenAI

    client = OpenAI(base_url=a.base_url, api_key=load_api_key(), timeout=900)
    model = client.models.list().data[0].id
    rng = random.Random(a.seed)

    def ask(msgs: list[dict], max_tokens: int = 160) -> tuple[int, str]:
        r = client.chat.completions.create(
            model=model, messages=msgs, tools=TOOLS, temperature=0.6, top_p=0.95, max_tokens=max_tokens,
            extra_body={"top_k": 20, "chat_template_kwargs": {"enable_thinking": True}})
        m = r.choices[0].message
        return r.usage.prompt_tokens, (m.content or "") + "".join(t.function.name for t in (m.tool_calls or []))

    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Help me plan a 2-day budget date in Boston starting today."}]
    ok_all = True
    try:
        for t in range(a.turns):
            n, _ = ask(msgs)
            print(f"  turn {t + 1}: {n} prompt tokens [PASS]")
            cid = f"call_{t}"
            msgs += [{"role": "assistant", "content": "", "tool_calls": [{
                         "id": cid, "type": "function",
                         "function": {"name": "search_web", "arguments": json.dumps({"query": f"boston {t}"})}}]},
                     {"role": "tool", "tool_call_id": cid, "content": search_result(rng)}]
        def branch(i: int) -> str:
            n, out = ask(msgs + [{"role": "user", "content": f"Variant {i}: now give the final plan."}], 256)
            return f"branch {i}: {n} prompt tokens, {len(out)} chars"
        with cf.ThreadPoolExecutor(a.branches) as ex:
            for msg in ex.map(branch, range(a.branches)):
                print(f"  {msg} [PASS]")
    except Exception as e:  # a dead engine shows up as a connection / 500 error here
        ok_all = False
        print(f"  [FAIL] request failed: {type(e).__name__}: {str(e)[:200]}")

    try:
        healthy = urllib.request.urlopen(a.base_url.rsplit("/v1", 1)[0] + "/health", timeout=10).status == 200
    except Exception:
        healthy = False
    print(f"  vLLM healthy after replay: {healthy}")
    ok_all &= healthy
    free = int(subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=True).stdout.split()[0])
    print(f"  free VRAM after replay: {free} MiB (need >= {a.min_free_mib})")
    ok_all &= free >= a.min_free_mib
    print("chat_replay_check:", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
