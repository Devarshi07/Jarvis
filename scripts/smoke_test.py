#!/usr/bin/env python3
"""End-to-end smoke test for the local vLLM server.

Checks: model listing, fast (non-thinking) answer, thinking mode, streaming
decode speed, tool calling, image understanding, and JSON-schema output.

Usage: envs/vllm/bin/python scripts/smoke_test.py [--base-url URL] [--no-image]
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import pathlib
import sys
import time

from openai import OpenAI

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load_api_key() -> str:
    if os.environ.get("VLLM_API_KEY"):
        return os.environ["VLLM_API_KEY"]
    for line in (ROOT / ".env").read_text().splitlines():
        if line.startswith("VLLM_API_KEY="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("VLLM_API_KEY not found in environment or .env")


def reasoning_of(msg) -> str:
    extra = getattr(msg, "model_extra", None) or {}
    return (
        getattr(msg, "reasoning_content", None)
        or getattr(msg, "reasoning", None)
        or extra.get("reasoning_content")
        or extra.get("reasoning")
        or ""
    )


def make_test_image() -> str:
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (640, 360), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 72)
    except OSError:
        font = ImageFont.load_default(size=72)
    draw.text((40, 60), "7 + 5 = ?", fill="black", font=font)
    draw.ellipse((440, 180, 600, 340), fill="red", outline="black", width=4)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class Runner:
    def __init__(self, client: OpenAI, model: str):
        self.client, self.model = client, model
        self.results: list[tuple[str, bool, str]] = []

    def record(self, name: str, ok: bool, detail: str) -> None:
        self.results.append((name, ok, detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    def chat(self, messages, thinking: bool, **kw):
        return self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            extra_body={"chat_template_kwargs": {"enable_thinking": thinking}},
            **kw,
        )

    def test_fast_answer(self):
        r = self.chat(
            [{"role": "user", "content": "What is the capital of Australia? Answer in one word."}],
            thinking=False, temperature=0.0, max_tokens=20,
        )
        text = (r.choices[0].message.content or "").strip()
        self.record("fast answer", "canberra" in text.lower(), repr(text[:80]))

    def test_thinking(self):
        # One sample at T 0.6 is a coin flip against Qwen3.5-9B's own ~4% loop rate (1/24 on
        # think_check even with FP8 KV), so a loop gets one retry: a real regression loops twice.
        # The loop *rate* is gated separately (rollout.py --extra-gate "scripts/think_check.py ...").
        notes = []
        for attempt in range(2):
            r = self.chat(
                [{"role": "user", "content": "A train travels 120 km in 1.5 hours. What is its average speed in km/h? Give just the number at the end."}],
                thinking=True, temperature=0.6, top_p=0.95, max_tokens=8192,
            )
            msg = r.choices[0].message
            reasoning, content = reasoning_of(msg), (msg.content or "")
            ok = bool(reasoning) and "80" in content
            notes.append(f"reasoning={len(reasoning)} chars, finish={r.choices[0].finish_reason}, "
                         f"answer={content.strip()[-60:]!r}")
            if ok or r.choices[0].finish_reason != "length":
                break
        self.record("thinking mode", ok, " | retry: ".join(notes))

    def test_stream_speed(self):
        t0 = time.perf_counter()
        first = None
        n_chunks = 0
        usage = None
        stream = self.chat(
            [{"role": "user", "content": "Write a vivid 400-word short story about a lighthouse keeper who finds a message in a bottle."}],
            thinking=False, temperature=0.7, top_p=0.8, max_tokens=600, stream=True,
            stream_options={"include_usage": True},
        )
        for chunk in stream:
            if chunk.usage:
                usage = chunk.usage
            if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
                n_chunks += 1
                if first is None:
                    first = time.perf_counter()
        t1 = time.perf_counter()
        toks = usage.completion_tokens if usage else n_chunks
        decode_s = max(t1 - (first or t0), 1e-6)
        tps = (toks - 1) / decode_s
        self.record(
            "streaming speed", toks > 100,
            f"{toks} tokens, TTFT {((first or t1) - t0) * 1000:.0f} ms, decode {tps:.1f} tok/s",
        )
        return tps

    def test_tool_call(self):
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the current weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                    "required": ["city"],
                },
            },
        }]
        r = self.chat(
            [{"role": "user", "content": "What's the weather like in Paris right now? Use celsius."}],
            thinking=False, temperature=0.0, max_tokens=256, tools=tools, tool_choice="auto",
        )
        calls = r.choices[0].message.tool_calls or []
        ok, detail = False, "no tool call"
        if calls:
            fn = calls[0].function
            try:
                args = json.loads(fn.arguments)
            except json.JSONDecodeError:
                args = {}
            ok = fn.name == "get_weather" and "paris" in str(args.get("city", "")).lower()
            detail = f"{fn.name}({fn.arguments})"
        self.record("tool call", ok, detail)

    def test_image(self):
        r = self.chat(
            [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": make_test_image()}},
                {"type": "text", "text": "What arithmetic problem is written in this image, what is its answer, and what color is the circle? Be brief."},
            ]}],
            thinking=False, temperature=0.0, max_tokens=120,
        )
        text = (r.choices[0].message.content or "").lower()
        ok = "12" in text and "red" in text
        self.record("image understanding", ok, repr(text[:120]))

    def test_json_schema(self):
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}, "year": {"type": "integer"}},
            "required": ["name", "year"],
            "additionalProperties": False,
        }
        r = self.chat(
            [{"role": "user", "content": "Give the name and first-flight year of the Wright brothers' first powered airplane as JSON."}],
            thinking=False, temperature=0.0, max_tokens=100,
            response_format={"type": "json_schema", "json_schema": {"name": "plane", "schema": schema}},
        )
        text = r.choices[0].message.content or ""
        try:
            obj = json.loads(text)
            ok = obj.get("year") == 1903
        except json.JSONDecodeError:
            ok = False
        self.record("JSON schema output", ok, repr(text[:100]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--no-image", action="store_true", help="skip the image test (text-only models)")
    args = ap.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=load_api_key(), timeout=600)
    models = [m.id for m in client.models.list().data]
    print(f"served models: {models}")
    run = Runner(client, models[0])
    tests = [run.test_fast_answer, run.test_thinking, run.test_stream_speed, run.test_tool_call, run.test_json_schema]
    if not args.no_image:
        tests.append(run.test_image)
    for t in tests:
        try:
            t()
        except Exception as e:  # keep going so one failure doesn't hide the others
            run.record(t.__name__.removeprefix("test_").replace("_", " "), False, f"{type(e).__name__}: {e}")
    passed = sum(ok for _, ok, _ in run.results)
    print(f"\n{passed}/{len(run.results)} checks passed")
    return 0 if passed == len(run.results) else 1


if __name__ == "__main__":
    sys.exit(main())
