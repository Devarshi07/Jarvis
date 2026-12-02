"""Offline tests (no GPU, no guard model, no network) for three gateway fixes from 2026-11-29:

1. sanitize keeps the model's thinking (`reasoning`) on assistant messages of the current turn only, so the
   Qwen3.5 template can show the model its own earlier tool-call rounds;
2. a reply that ends inside the thinking block (reasoning, no content, no tool call) is sent on as the answer,
   in both the streaming and the non-streaming path, and marked "repaired" in the audit log;
3. the document injection scan uses as few 6000-char windows as cover the text (max 3).

Run:  envs/gateway/bin/python gateway/tests/test_thinking_and_scan.py
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("GATEWAY_API_KEY", "test-key")
os.environ.setdefault("VLLM_API_KEY", "x")
os.environ.setdefault("GATEWAY_AUDIT_DIR", "/tmp/gateway-test-audit")

import httpx  # noqa: E402

import gateway.app as G  # noqa: E402
from gateway import ocr  # noqa: E402
from gateway.sanitize import sanitize  # noqa: E402

FAILS = 0


def ok(cond: bool, what: str) -> None:
    global FAILS
    print(("PASS " if cond else "FAIL ") + what)
    FAILS += not cond


# ------------------------------------------------------------------ 1. sanitize keeps current-turn reasoning
def test_sanitize() -> None:
    body = {"model": "m", "messages": [
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer", "reasoning": "OLD THINKING"},
        {"role": "user", "content": "find resumes"},
        {"role": "assistant", "content": None, "reasoning": "I should search.",
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search_web", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "results"},
        {"role": "assistant", "content": "", "reasoning_content": "Now fetch one.",
         "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "fetch_url", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c2", "content": "page"},
        {"role": "assistant", "content": "x", "reasoning": {"not": "a string"}},
    ]}
    clean, stats = sanitize(body, G.LIM, G.POLICY.get("reasoning", {}), G.POLICY.get("sampling", {}))
    msgs = clean["messages"]
    by_content = {json.dumps(m.get("content")): m for m in msgs}
    ok("reasoning" not in by_content['"old answer"'], "thinking of an earlier turn is dropped")
    current = [m for m in msgs if m["role"] == "assistant" and m.get("tool_calls")]
    ok([m.get("reasoning") for m in current] == ["I should search.", "Now fetch one."],
       "current-turn thinking kept (reasoning and reasoning_content)")
    ok("reasoning" not in by_content['"x"'], "non-string reasoning ignored")
    ok("reasoning_content" not in json.dumps(msgs), "only the `reasoning` field is forwarded")
    long = {"model": "m", "messages": [{"role": "user", "content": "q"},
                                        {"role": "assistant", "content": "", "reasoning": "y" * 50_000}]}
    clean2, _ = sanitize(long, G.LIM, {}, {})
    ok(len(clean2["messages"][-1]["reasoning"]) == 32_000, "thinking is capped at 32,000 chars")


# ------------------------------------------------------------------ 2. thinking-only replies are repaired
def test_predicate() -> None:
    f = G.ended_in_thinking
    ok(f("stop", "", None, "the answer"), "stop + thinking only -> repair")
    ok(not f("stop", "visible", None, "t"), "visible content -> no repair")
    ok(not f("stop", "", [{"id": 1}], "t"), "tool call -> no repair")
    ok(not f("length", "", None, "t"), "cut off by max_tokens -> no repair")
    ok(not f("stop", "", None, "  \n"), "empty thinking -> no repair")


class FakeStream:
    def __init__(self, lines: list[str]):
        self.lines, self.status_code = lines, 200

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def aiter_lines(self):
        for ln in self.lines:
            yield ln


class FakeClient:
    def __init__(self, lines=None, response=None):
        self.lines, self.response, self.sent = lines or [], response, None

    def stream(self, method, path, json=None):
        self.sent = json
        return FakeStream(self.lines)

    async def post(self, path, json=None):
        self.sent = json
        return httpx.Response(200, json=self.response)


def sse(delta: dict | None, finish=None, usage=None) -> str:
    obj = {"id": "c", "model": "m", "choices": [] if delta is None else [{"index": 0, "delta": delta,
                                                                          "finish_reason": finish}]}
    if usage:
        obj["usage"] = usage
    return "data: " + json.dumps(obj)


def setup_state(client: FakeClient) -> None:
    G.state["primary"] = G.Upstream("primary", "http://fake")
    G.state["standby"] = G.Upstream("standby", "http://fake2")
    G.state["primary"].client = client
    G.state["primary"].healthy = True
    G.state["mode"] = "normal"
    G.state["guard"] = None          # moderation disabled in this test
    G.audit_events = []


async def run_stream(lines: list[str]) -> tuple[str, list[dict]]:
    setup_state(FakeClient(lines))
    events = []
    orig = G.audit
    G.audit = events.append
    try:
        out = []
        async for chunk in G.stream({"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                                    {"user": "t"}, lambda: None, 0.0):
            out.append(chunk)
        return "".join(out), events
    finally:
        G.audit = orig


def contents(raw: str) -> str:
    text = ""
    for block in raw.split("\n\n"):
        if block.startswith("data: ") and block[6:].strip() != "[DONE]":
            for ch in json.loads(block[6:]).get("choices", []):
                text += (ch.get("delta") or {}).get("content") or ""
    return text


def test_stream() -> None:
    bad = [sse({"role": "assistant", "reasoning": "Perfect! Here are "}), sse({"reasoning": "the links."}),
           sse({}, "stop"), sse(None, usage={"completion_tokens": 9}), "data: [DONE]"]
    raw, ev = asyncio.run(run_stream(bad))
    ok(contents(raw) == "Perfect! Here are the links.", "stream: thinking-only reply is sent as the answer")
    ok(raw.rstrip().endswith("data: [DONE]"), "stream: still ends with [DONE]")
    ok(ev and ev[-1].get("repaired") is True, "stream: audit marks the reply as repaired")

    good = [sse({"reasoning": "think"}), sse({"content": "Answer."}), sse({}, "stop"), "data: [DONE]"]
    raw, ev = asyncio.run(run_stream(good))
    ok(contents(raw) == "Answer.", "stream: normal reply untouched")
    ok(not ev[-1].get("repaired"), "stream: normal reply not marked")

    tool = [sse({"reasoning": "search"}),
            sse({"tool_calls": [{"index": 0, "id": "t", "function": {"name": "s", "arguments": "{}"}}]}),
            sse({}, "tool_calls"), "data: [DONE]"]
    raw, ev = asyncio.run(run_stream(tool))
    ok(contents(raw) == "" and not ev[-1].get("repaired"), "stream: tool-call round untouched")


def test_nonstream() -> None:
    async def go(message: dict, finish: str = "stop") -> dict:
        client = FakeClient(response={"id": "c", "choices": [{"index": 0, "message": message,
                                                               "finish_reason": finish}], "usage": {}})
        setup_state(client)
        orig = G.audit
        G.audit = lambda e: None
        try:
            transport = httpx.ASGITransport(app=G.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://gw") as c:
                r = await c.post("/v1/chat/completions", headers={"Authorization": "Bearer test-key"},
                                 json={"model": "m", "messages": [{"role": "user", "content": "hi"}]})
            return r.json()["choices"][0]["message"]
        finally:
            G.audit = orig

    m = asyncio.run(go({"role": "assistant", "content": None, "reasoning": "The answer is 4."}))
    ok(m.get("content") == "The answer is 4.", "non-stream: thinking-only reply gets content")
    m = asyncio.run(go({"role": "assistant", "content": "4", "reasoning": "think"}))
    ok(m.get("content") == "4", "non-stream: normal reply untouched")


# ------------------------------------------------------------------ 3. injection scan windows
class CountingGuard:
    def __init__(self):
        self.calls: list[int] = []

    async def check(self, messages):
        self.calls.append(len(messages[0]["content"]))
        return G.Verdict("Safe")


def test_scan() -> None:
    for length, calls in [(1500, 1), (5153, 1), (6000, 1), (7000, 2), (13_000, 3), (60_000, 3)]:
        g = CountingGuard()
        asyncio.run(ocr.injection_scan("a" * length, g))
        ok(len(g.calls) == calls and max(g.calls) <= 6000,
           f"scan of {length} chars: {len(g.calls)} guard call(s) of <= 6000 chars (want {calls})")
    g = CountingGuard()
    asyncio.run(ocr.injection_scan("x" * 13_000, g))
    ok(sum(g.calls) >= 13_000, "a 13,000-char document is fully covered")


if __name__ == "__main__":
    test_sanitize()
    test_predicate()
    test_stream()
    test_nonstream()
    test_scan()
    print(f"\n{'ALL PASSED' if not FAILS else f'{FAILS} FAILED'}")
    sys.exit(1 if FAILS else 0)
