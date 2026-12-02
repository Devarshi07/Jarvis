#!/usr/bin/env python3
"""Build a calibration set that looks like real traffic, as chat-templated token sequences.

Mix (default 224 samples):
  * tool-calling conversations rendered by the model's own chat template, so the
    assistant's tool calls appear in Qwen3.5's exact XML format (tool schema in the system
    prompt -> user request -> assistant <tool_call> -> tool result -> final answer);
    multiple tools, multiple calls, nested/array args, thinking and non-thinking
  * the FP8 reference model's own answers (eval/reference/ref-9b-fp8.jsonl), including
    thinking traces for math/reasoning prompts
  * general multi-turn chat (UltraChat)

Why: the first 9B quant was calibrated on UltraChat only and its tool-call formatting at
temperature 0.7 dropped from 100% (FP8 reference) to ~70% well-formed. GPTQ only preserves
what the calibration activations exercise.

Output: JSONL of {"input_ids": [...]} consumed by quantize_qwen35.py --calib-ids.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random

from transformers import AutoTokenizer

TOOLSETS = [
    [{"name": "get_weather", "description": "Current weather for a city",
      "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                     "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}],
    [{"name": "search_web", "description": "Search the web and return the top results",
      "parameters": {"type": "object", "properties": {"query": {"type": "string"}, "max_results": {"type": "integer"}},
                     "required": ["query"]}},
     {"name": "fetch_page", "description": "Fetch the text of a web page",
      "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}}],
    [{"name": "run_python", "description": "Execute Python code and return stdout",
      "parameters": {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}],
    [{"name": "create_event", "description": "Create a calendar event",
      "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "start": {"type": "string"},
                     "duration_minutes": {"type": "integer"}, "attendees": {"type": "array", "items": {"type": "string"}}},
                     "required": ["title", "start"]}},
     {"name": "list_events", "description": "List events on a date",
      "parameters": {"type": "object", "properties": {"date": {"type": "string"}}, "required": ["date"]}}],
    [{"name": "query_database", "description": "Run a read-only SQL query",
      "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}},
     {"name": "plot_chart", "description": "Plot a chart from rows",
      "parameters": {"type": "object", "properties": {"kind": {"type": "string", "enum": ["bar", "line", "pie"]},
                     "x": {"type": "string"}, "y": {"type": "string"}}, "required": ["kind", "x", "y"]}}],
    [{"name": "read_file", "description": "Read a file from the repository",
      "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}},
     {"name": "write_file", "description": "Write a file in the repository",
      "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                     "required": ["path", "content"]}}],
]
CITIES = ["Paris", "Tokyo", "Lima", "Nairobi", "Oslo", "Mumbai", "Toronto", "Seoul", "Cairo", "Sydney"]


def tool_conversation(rng: random.Random) -> tuple[list, list]:
    tools = rng.choice(TOOLSETS)
    names = [t["name"] for t in tools]
    if "get_weather" in names:
        cities = rng.sample(CITIES, rng.choice([1, 1, 2]))
        user = "What's the weather like in " + " and ".join(cities) + rng.choice(["?", " right now?", " today? Use celsius."])
        calls = [("get_weather", {"city": c, "unit": "celsius"}) for c in cities]
        results = [{"city": c, "temp_c": rng.randint(-5, 35), "conditions": rng.choice(["sunny", "rain", "cloudy"])} for c in cities]
        answer = " ".join(f"{r['city']}: {r['temp_c']}°C and {r['conditions']}." for r in results)
    elif "search_web" in names:
        q = rng.choice(["latest vLLM release notes", "how do NVFP4 scales work", "Qwen3.5 benchmark results", "best hiking trails near Kyoto"])
        user = f"Can you look up {q} and summarize it?"
        calls = [("search_web", {"query": q, "max_results": 3})]
        results = [{"results": [{"title": f"Result {i}", "url": f"https://example.org/{i}"} for i in range(3)]}]
        answer = "Here is a short summary of the top results."
    elif "run_python" in names:
        n = rng.randint(10, 40)
        user = f"Compute the sum of the first {n} prime numbers."
        calls = [("run_python", {"code": f"import sympy\nprint(sum(sympy.prime(i) for i in range(1, {n + 1})))"})]
        results = [{"stdout": str(rng.randint(100, 5000))}]
        answer = f"The sum of the first {n} primes is {results[0]['stdout']}."
    elif "create_event" in names:
        user = "Book a 30 minute sync with Ana and Raj tomorrow at 10am called 'Model review'."
        calls = [("create_event", {"title": "Model review", "start": "2026-11-29T10:00", "duration_minutes": 30,
                                   "attendees": ["Ana", "Raj"]})]
        results = [{"ok": True, "id": rng.randint(1000, 9999)}]
        answer = "Done. 'Model review' is booked for tomorrow at 10:00 with Ana and Raj."
    elif "query_database" in names:
        user = "Show monthly revenue for 2025 as a bar chart."
        calls = [("query_database", {"sql": "SELECT month, SUM(amount) AS revenue FROM orders WHERE year = 2025 GROUP BY month ORDER BY month"})]
        results = [{"rows": [{"month": m, "revenue": rng.randint(1000, 9000)} for m in range(1, 13)]}]
        answer = "Here are the 2025 monthly revenues; I can plot them next."
    else:
        user = "Open src/app.py and add a /health endpoint that returns {'ok': true}."
        calls = [("read_file", {"path": "src/app.py"})]
        results = [{"content": "from flask import Flask\napp = Flask(__name__)\n"}]
        answer = "I read the file; next I'll add the endpoint."
    msgs = [{"role": "user", "content": user},
            {"role": "assistant", "content": "", "tool_calls": [
                {"type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]}]
    for r in results:
        msgs.append({"role": "tool", "content": json.dumps(r)})
    msgs.append({"role": "assistant", "content": answer})
    return msgs, [{"type": "function", "function": t} for t in tools]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", default="models/qwen3.5-9b-bf16")
    ap.add_argument("--reference", default="eval/reference/ref-9b-fp8.jsonl")
    ap.add_argument("--out", default="eval/calibration/calib-9b.jsonl")
    ap.add_argument("--tool", type=int, default=64)
    ap.add_argument("--chat", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=2048)
    args = ap.parse_args()
    rng = random.Random(0)
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    samples: list[list[int]] = []

    for i in range(args.tool):
        msgs, tools = tool_conversation(rng)
        ids = tok.apply_chat_template(msgs, tools=tools, tokenize=True, return_dict=False,
                                      enable_thinking=bool(i % 2))
        samples.append(ids[: args.seq_len])

    for line in pathlib.Path(args.reference).read_text().splitlines():
        r = json.loads(line)
        samples.append((r["prompt_ids"] + r["answer_ids"])[: args.seq_len])

    from datasets import load_dataset
    for r in load_dataset("HuggingFaceH4/ultrachat_200k", split=f"test_sft[:{args.chat}]"):
        ids = tok.apply_chat_template(r["messages"], tokenize=True, return_dict=False, enable_thinking=False)
        samples.append(ids[: args.seq_len])

    rng.shuffle(samples)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps({"input_ids": s}) for s in samples) + "\n")
    toks = sum(map(len, samples))
    print(f"wrote {len(samples)} samples ({toks} tokens): {args.tool} tool-call, "
          f"{len(samples) - args.tool - args.chat} reference answers, {args.chat} chat -> {out}")
    print("example tool sample tail:", repr(tok.decode(samples[0][-120:]))[:400])


if __name__ == "__main__":
    main()
