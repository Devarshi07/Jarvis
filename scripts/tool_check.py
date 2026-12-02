#!/usr/bin/env python3
"""Held-out tool-calling check: tool schemas and requests NOT in the calibration set.

Sends chat requests with tools (temperature 0.7, thinking on and off, 3 concurrent) and
counts calls that are parsed by the server's tool parser with the right function name and
all required arguments. Run against the FP8 reference and a candidate to compare.

Usage: envs/vllm/bin/python scripts/tool_check.py [--n 96] [--workers 3]
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import sys
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).parent))
from smoke_test import load_api_key  # noqa: E402

TOOLS = [
    {"type": "function", "function": {"name": "get_stock_price", "description": "Latest price for a ticker",
     "parameters": {"type": "object", "properties": {"ticker": {"type": "string"}}, "required": ["ticker"]}}},
    {"type": "function", "function": {"name": "translate_text", "description": "Translate text",
     "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "target_language": {"type": "string"}},
                    "required": ["text", "target_language"]}}},
    {"type": "function", "function": {"name": "send_email", "description": "Send an email",
     "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"},
                    "body": {"type": "string"}}, "required": ["to", "subject", "body"]}}},
    {"type": "function", "function": {"name": "convert_units", "description": "Convert a quantity between units",
     "parameters": {"type": "object", "properties": {"value": {"type": "number"}, "from_unit": {"type": "string"},
                    "to_unit": {"type": "string"}}, "required": ["value", "from_unit", "to_unit"]}}},
]
CASES = [
    ("What's NVIDIA trading at right now?", "get_stock_price"),
    ("How much is one share of Apple?", "get_stock_price"),
    ("Translate 'where is the train station' into Japanese.", "translate_text"),
    ("Can you say 'thank you for your help' in German?", "translate_text"),
    ("Email maria@example.com that the meeting moved to 3pm, subject 'Meeting time'.", "send_email"),
    ("Send bob@example.org a note titled 'Invoice' saying the invoice is attached.", "send_email"),
    ("How many kilometers is 26.2 miles?", "convert_units"),
    ("Convert 180 pounds to kilograms.", "convert_units"),
]
REQUIRED = {t["function"]["name"]: t["function"]["parameters"]["required"] for t in TOOLS}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--temperature", type=float, default=0.7)
    args = ap.parse_args()
    client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key=load_api_key(), timeout=1800)
    model = client.models.list().data[0].id

    def one(i):
        prompt, want = CASES[i % len(CASES)]
        think = (i // len(CASES)) % 2 == 1
        r = client.chat.completions.create(
            model=model, messages=[{"role": "user", "content": prompt}], tools=TOOLS, tool_choice="auto",
            temperature=args.temperature, max_tokens=4096 if think else 512,
            extra_body={"chat_template_kwargs": {"enable_thinking": think}})
        calls = r.choices[0].message.tool_calls or []
        if not calls:
            return think, "no_call"
        fn = calls[0].function
        if fn.name != want:
            return think, "wrong_function"
        try:
            got = json.loads(fn.arguments or "{}")
        except json.JSONDecodeError:
            return think, "bad_json"
        return think, "ok" if all(k in got for k in REQUIRED[want]) else "missing_args"

    with cf.ThreadPoolExecutor(args.workers) as ex:
        rs = list(ex.map(one, range(args.n)))
    for think in (False, True):
        c = collections.Counter(o for t, o in rs if t == think)
        n = sum(c.values())
        print(f"{model} thinking={think}: {c['ok']}/{n} correct calls  {dict(c)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
