"""CPU stand-in model: Qwen3.5-0.8B behind a minimal OpenAI-compatible API (127.0.0.1:8010).

Runs only while the GPU model is down (upgrade, rollback, crash). The guardrail gateway sends chats here
when vLLM is draining or unhealthy, so users keep getting answers, from a much smaller model, instead of
errors. Text only: the gateway strips images and tools before forwarding.

It exits by itself once the gateway has been back on vLLM (healthy, not draining) for STANDBY_IDLE_EXIT seconds and nothing is in flight,
so it never holds the ~2 GB of RAM longer than needed.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import (AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList,
                          TextIteratorStreamer)

ROOT = Path(os.environ.get("LLM_ROOT", Path.home() / "llm-inference"))
MODEL_DIR = ROOT / os.environ.get("STANDBY_MODEL", "models/qwen3.5-0.8b-bf16")
SERVED_NAME = os.environ.get("STANDBY_SERVED_NAME", "standby-qwen3.5-0.8b")
API_KEY = os.environ["VLLM_API_KEY"]
GATEWAY_URL = os.environ.get("GATEWAY_URL", "http://127.0.0.1:8001")
MAX_PROMPT_TOKENS = int(os.environ.get("STANDBY_MAX_PROMPT_TOKENS", "6144"))   # CPU prefill is the slow part
MAX_NEW_TOKENS = int(os.environ.get("STANDBY_MAX_NEW_TOKENS", "1536"))
IDLE_EXIT = int(os.environ.get("STANDBY_IDLE_EXIT", "180"))                     # 0 = never exit on its own

torch.set_num_threads(int(os.environ.get("STANDBY_THREADS", "6")))
state: dict = {"inflight": 0}
gen_lock = threading.Lock()   # one generation at a time: the CPU is the bottleneck either way


def load():
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.bfloat16).eval()
    ids = tok.apply_chat_template([{"role": "user", "content": "hi"}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True, enable_thinking=False)
    with torch.inference_mode():
        model.generate(**ids, max_new_tokens=4, do_sample=False)    # warm-up: first call is ~3x slower
    return tok, model


async def idle_watch():
    """Exit once the gateway is serving from the GPU model again (healthy, not draining) and we're idle."""
    healthy_since = None
    async with httpx.AsyncClient(timeout=3) as c:
        while IDLE_EXIT:
            await asyncio.sleep(10)
            try:
                h = (await c.get(f"{GATEWAY_URL}/health")).json()
                ok = h.get("vllm") is True and h.get("mode") == "auto"
            except (httpx.HTTPError, ValueError):
                ok = False
            healthy_since = (healthy_since or time.time()) if ok else None
            if healthy_since and time.time() - healthy_since >= IDLE_EXIT and state["inflight"] == 0:
                print(f"vLLM healthy for {IDLE_EXIT}s and idle: stand-in exiting", flush=True)
                os._exit(0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    t = time.time()
    state["tok"], state["model"] = await asyncio.to_thread(load)
    print(f"stand-in ready: {MODEL_DIR.name} in {time.time() - t:.1f}s", flush=True)
    task = asyncio.create_task(idle_watch())
    yield
    task.cancel()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def authorize(request: Request) -> None:
    if request.headers.get("authorization", "") != f"Bearer {API_KEY}":
        raise HTTPException(401, "unauthorized")


def as_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def build_prompt(messages: list[dict]) -> torch.Tensor:
    tok = state["tok"]
    msgs = [{"role": m["role"] if m.get("role") in ("system", "user", "assistant") else "user",
             "content": as_text(m.get("content"))} for m in messages]
    system = [m for m in msgs if m["role"] == "system"][:1]
    rest = [m for m in msgs if m["role"] != "system"]
    while True:   # keep the system prompt and the newest turns that fit
        ids = tok.apply_chat_template(system + rest, add_generation_prompt=True, return_tensors="pt",
                                      return_dict=True, enable_thinking=False)["input_ids"]
        if ids.shape[1] <= MAX_PROMPT_TOKENS or len(rest) <= 1:
            return ids[:, -MAX_PROMPT_TOKENS:]
        rest = rest[1:]


class Cancel(StoppingCriteria):
    def __init__(self, ev: threading.Event):
        self.ev = ev

    def __call__(self, input_ids, scores, **kw):
        return self.ev.is_set()


def generate(ids: torch.Tensor, body: dict, streamer, cancel: threading.Event) -> None:
    temp = float(body.get("temperature") or 0.7)
    kw = dict(max_new_tokens=min(int(body.get("max_tokens") or body.get("max_completion_tokens") or MAX_NEW_TOKENS),
                                 MAX_NEW_TOKENS),
              do_sample=temp > 0, streamer=streamer, stopping_criteria=StoppingCriteriaList([Cancel(cancel)]),
              repetition_penalty=1.05)
    if temp > 0:
        kw.update(temperature=temp, top_p=float(body.get("top_p") or 0.8), top_k=int(body.get("top_k") or 20))
    with gen_lock, torch.inference_mode():
        state["model"].generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kw)


def chunk(cid: str, delta: dict, finish=None, usage=None) -> str:
    obj = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": SERVED_NAME,
           "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage:
        obj["usage"] = usage
    return "data: " + json.dumps(obj) + "\n\n"


@app.get("/health")
async def health():
    return {"ok": "model" in state, "inflight": state["inflight"]}


@app.get("/v1/models")
async def models(request: Request):
    authorize(request)
    return {"object": "list", "data": [{"id": SERVED_NAME, "object": "model", "owned_by": "standby"}]}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    authorize(request)
    body = await request.json()
    ids = await asyncio.to_thread(build_prompt, body.get("messages") or [])
    n_prompt = int(ids.shape[1])
    streamer = TextIteratorStreamer(state["tok"], skip_prompt=True, skip_special_tokens=True, timeout=600)
    cancel = threading.Event()
    state["inflight"] += 1
    worker = threading.Thread(target=generate, args=(ids, body, streamer, cancel), daemon=True)
    worker.start()
    cid = f"chatcmpl-standby-{uuid.uuid4().hex[:12]}"

    async def pieces():
        it = iter(streamer)
        while True:
            piece = await asyncio.to_thread(next, it, None)
            if piece is None:
                return
            if piece:
                yield piece

    def usage(text: str) -> dict:
        n = len(state["tok"](text)["input_ids"])
        return {"prompt_tokens": n_prompt, "completion_tokens": n, "total_tokens": n_prompt + n}

    if not body.get("stream"):
        try:
            text = "".join([p async for p in pieces()])
        finally:
            cancel.set()
            state["inflight"] -= 1
        return JSONResponse({"id": cid, "object": "chat.completion", "created": int(time.time()), "model": SERVED_NAME,
                             "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                          "finish_reason": "stop"}], "usage": usage(text)})

    async def sse():
        text = ""
        try:
            yield chunk(cid, {"role": "assistant", "content": ""})
            async for p in pieces():
                text += p
                yield chunk(cid, {"content": p})
            yield chunk(cid, {}, "stop")
            yield "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "model": SERVED_NAME,
                                         "choices": [], "usage": usage(text)}) + "\n\n"
            yield "data: [DONE]\n\n"
        finally:
            cancel.set()   # client went away or finished: stop generating
            state["inflight"] -= 1

    return StreamingResponse(sse(), media_type="text/event-stream")
