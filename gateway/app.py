"""Guardrail gateway: Open WebUI -> (this, 127.0.0.1:8001) -> vLLM (127.0.0.1:8000).

Per request: auth -> rate limit -> sanitize (allowlist, caps, safe images, safety system prompt)
-> input moderation (Qwen3Guard on CPU) -> vLLM -> output moderation while streaming -> audit.
Also serves PUT /process, Open WebUI's external document loader (text extraction + OCR).
Only these routes exist; everything else is 404.

Zero-disruption upgrades: chats go to the GPU model ("primary", vLLM :8000) when it is healthy and not
draining. While it drains for an upgrade, restarts or crashes, new chats go to the CPU stand-in ("standby",
:8010, a small model, text only) and in-flight answers on the primary finish undisturbed. If neither is up,
requests wait (up to policy [upgrade] hold_seconds) instead of failing. scripts/rollout.py drives the
mode through /admin/* (separate admin key, localhost only).
"""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import time
import tomllib
import uuid
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .guard import Guard, Verdict
from .ocr import UnsupportedDocument, extract
from .sanitize import RequestRejected, guard_view, is_memory_review, sanitize

ROOT = Path(os.environ.get("LLM_ROOT", Path.home() / "llm-inference"))
POLICY = tomllib.loads((ROOT / "gateway/policy.toml").read_text())
LIM, RL, MOD, OCR, AUD = (POLICY[k] for k in ("limits", "rate_limit", "moderation", "ocr", "audit"))
GATEWAY_KEY = os.environ["GATEWAY_API_KEY"].encode()
VLLM_KEY = os.environ["VLLM_API_KEY"]
VLLM_URL = os.environ.get("VLLM_URL", "http://127.0.0.1:8000")
STANDBY_URL = os.environ.get("STANDBY_URL", "http://127.0.0.1:8010")
ADMIN_KEY = os.environ.get("GATEWAY_ADMIN_KEY", "").encode()
UPG = POLICY.get("upgrade", {})
HOLD_S = float(UPG.get("hold_seconds", 240))
STANDBY_NOTE = UPG.get("standby_notice", "")
MODE_FILE = Path(os.environ.get("GATEWAY_MODE_FILE", ROOT / "logs" / "gateway_mode.json"))

state: dict = {}


# ---------------------------------------------------------------- upstreams: primary (GPU) and standby (CPU)
class Upstream:
    def __init__(self, name: str, url: str):
        self.name, self.url = name, url
        self.client = httpx.AsyncClient(base_url=url, timeout=httpx.Timeout(None, connect=10),
                                        headers={"Authorization": f"Bearer {VLLM_KEY}"})
        self.healthy = False
        self.changed = time.time()        # when `healthy` last flipped
        self.inflight = 0
        self.last_request = 0.0
        self.reset_stats()

    def reset_stats(self) -> None:
        self.stats = {"since": time.time(), "requests": 0, "errors": 0, "ttft": deque(maxlen=500),
                      "tps": deque(maxlen=500), "last_error": None}

    def record(self, ok: bool, ttft: float | None = None, tokens: int | None = None, secs: float | None = None,
               err: str | None = None) -> None:
        st = self.stats
        st["requests"] += 1
        if not ok:
            st["errors"] += 1
            st["last_error"] = (err or "")[:300]
        if ttft is not None:
            st["ttft"].append(ttft)
        if tokens and secs and ttft is not None and secs - ttft > 0.2 and tokens >= 16:
            st["tps"].append(tokens / (secs - ttft))

    def summary(self) -> dict:
        def med(xs):
            xs = sorted(xs)
            return round(xs[len(xs) // 2], 3) if xs else None
        st = self.stats
        return {"url": self.url, "healthy": self.healthy, "for_s": round(time.time() - self.changed),
                "inflight": self.inflight, "last_request_s_ago": round(time.time() - self.last_request)
                if self.last_request else None, "since_s": round(time.time() - st["since"]),
                "requests": st["requests"], "errors": st["errors"], "ttft_p50": med(st["ttft"]),
                "tps_p50": med(st["tps"]), "last_error": st["last_error"]}


def load_mode() -> str:
    try:
        return json.loads(MODE_FILE.read_text()).get("mode", "auto")
    except (OSError, ValueError):
        return "auto"


def save_mode(mode: str) -> None:
    MODE_FILE.write_text(json.dumps({"mode": mode, "ts": time.time()}))


async def health_loop() -> None:
    while True:
        for up in (state["primary"], state["standby"]):
            try:
                ok = (await up.client.get("/health", timeout=3)).status_code == 200
            except httpx.HTTPError:
                ok = False
            if ok != up.healthy:
                up.healthy, up.changed = ok, time.time()
                audit({"event": "upstream", "upstream": up.name, "healthy": ok})
        await asyncio.sleep(1)


def choose(vision: bool = False) -> Upstream | None:
    p, s = state["primary"], state["standby"]
    if p.healthy and state["mode"] != "drain":
        return p
    if s.healthy and not vision:
        return s
    return None


async def wait_upstream(vision: bool = False, deadline: float | None = None) -> Upstream | None:
    deadline = deadline or time.time() + HOLD_S
    while (up := choose(vision)) is None and time.time() < deadline:
        await asyncio.sleep(0.5)
    return up


def for_standby(clean: dict) -> dict:
    """The stand-in is a small text-only model: drop images and tools, keep the conversation."""
    msgs = []
    for m in clean["messages"]:
        c = m.get("content")
        if isinstance(c, list):
            text = "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            if any(isinstance(p, dict) and p.get("type") == "image_url" for p in c):
                text += "\n[an image was attached, but the backup model cannot see images]"
            c = text
        if m.get("role") == "tool":
            msgs.append({"role": "user", "content": f"[tool result]\n{c or ''}"})
        elif m.get("role") == "assistant" and not c and m.get("tool_calls"):
            continue
        else:
            msgs.append({"role": m.get("role"), "content": c or ""})
    out = {k: v for k, v in clean.items() if k not in ("tools", "tool_choice", "parallel_tool_calls",
                                                         "response_format", "chat_template_kwargs",
                                                         "thinking_token_budget")}  # vLLM-only field
    out["messages"] = msgs
    return out


def has_images(clean: dict) -> bool:
    return any(isinstance(m.get("content"), list) and any(isinstance(p, dict) and p.get("type") == "image_url"
                                                          for p in m["content"]) for m in clean["messages"])


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["primary"] = Upstream("primary", VLLM_URL)
    state["standby"] = Upstream("standby", STANDBY_URL)
    state["vllm"] = state["primary"].client
    state["mode"] = load_mode()
    state["models_cache"] = None
    state["guard"] = Guard(str(ROOT / MOD["guard_model"]), MOD["guard_threads"]) if MOD["enabled"] else None
    (ROOT / AUD["dir"]).mkdir(parents=True, exist_ok=True)
    task = asyncio.create_task(health_loop())
    yield
    task.cancel()
    for up in (state["primary"], state["standby"]):
        await up.client.aclose()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


# ---------------------------------------------------------------- auth, identity, rate limits
def authorize(request: Request) -> None:
    auth = request.headers.get("authorization", "")
    token = auth[7:].encode() if auth.lower().startswith("bearer ") else b""
    if not hmac.compare_digest(token, GATEWAY_KEY):
        raise HTTPException(401, "unauthorized")


def identity(request: Request) -> tuple[str, str]:
    uid = request.headers.get("x-openwebui-user-id", "unknown")
    return uid, request.headers.get("x-openwebui-user-role", "unknown")


class RateLimiter:
    def __init__(self):
        self.active: dict[str, int] = defaultdict(int)
        self.hits: dict[str, deque] = defaultdict(deque)

    def acquire(self, uid: str, concurrent: bool = True) -> str | None:
        """concurrent=False: counts toward the 5-min/day limits but takes no concurrency slot (release not needed)."""
        now = time.time()
        q = self.hits[uid]
        while q and now - q[0] > 86_400:
            q.popleft()
        recent = sum(1 for t in q if now - t < 300)
        if concurrent and self.active[uid] >= RL["concurrent_per_user"]:
            return "too many requests at once; wait for your current reply to finish"
        if recent >= RL["requests_per_5min"]:
            return "rate limit reached; try again in a few minutes"
        if len(q) >= RL["requests_per_day"]:
            return "daily request limit reached"
        q.append(now)
        if concurrent:
            self.active[uid] += 1
        return None

    def release(self, uid: str) -> None:
        self.active[uid] = max(0, self.active[uid] - 1)


limiter = RateLimiter()


def audit(event: dict) -> None:
    """Metadata only: never message content. User id is hashed so logs aren't directly identifying."""
    event["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    if "user" in event:
        event["user"] = hashlib.sha256(event["user"].encode()).hexdigest()[:12]
    path = ROOT / AUD["dir"] / f"{time.strftime('%Y-%m-%d')}.jsonl"
    with path.open("a") as f:
        f.write(json.dumps(event) + "\n")


# ---------------------------------------------------------------- OpenAI-shaped responses
def ended_in_thinking(finish, content, tool_calls, thought: str) -> bool:
    """Qwen3.5 sometimes ends its turn without closing </think> (mostly after tool calls in long chats), so the
    whole reply lands in `reasoning` and the user sees an empty answer. True when a finished reply has thinking
    but no visible text and no tool call: the caller then sends the thinking text as the answer."""
    return finish == "stop" and not content and not tool_calls and bool(thought.strip())


def _chunk(cid: str, model: str, delta: dict, finish: str | None = None) -> str:
    return "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": int(time.time()),
                                  "model": model, "choices": [{"index": 0, "delta": delta,
                                                               "finish_reason": finish}]}) + "\n\n"


def refusal(body: dict, text: str):
    cid, model = f"chatcmpl-guard-{uuid.uuid4().hex[:12]}", body.get("model", "")
    if body.get("stream"):
        async def gen():
            yield _chunk(cid, model, {"role": "assistant", "content": text})
            yield _chunk(cid, model, {}, "content_filter")
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    return JSONResponse({"id": cid, "object": "chat.completion", "created": int(time.time()), "model": model,
                         "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                      "finish_reason": "content_filter"}],
                         "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})


def blocked_msg(cats: list[str], where: str) -> str:
    return (f"⚠️ This {where} was blocked by the safety filter ({', '.join(cats)}). "
            "If you think this is a mistake, rephrase your request or contact the admin.")


async def moderate(messages: list[dict], blocklist: list[str]) -> tuple[Verdict, list[str]]:
    guard: Guard | None = state["guard"]
    if guard is None:
        return Verdict("Disabled"), []
    v = await guard.check(messages)
    if v.label == "Error":
        return v, (["moderation unavailable"] if MOD["fail_closed"] else [])
    return v, v.blocked_by(blocklist)


# ---------------------------------------------------------------- routes
@app.get("/health")
async def health():
    p, s = state["primary"], state["standby"]
    return {"gateway": True, "vllm": p.healthy, "standby": s.healthy, "mode": state["mode"],
            "serving": getattr(choose(), "name", "none"),
            "guard": state.get("guard") is not None}


@app.get("/v1/models")
async def models(request: Request):
    """Always answer with the primary's model list (cached), so the model never vanishes from the UI
    while vLLM restarts: Open WebUI drops models whose connection errors and allows only 10 s here."""
    authorize(request)
    p = state["primary"]
    if p.healthy:
        try:
            r = await p.client.get("/v1/models", timeout=5)
            if r.status_code == 200:
                state["models_cache"] = r.json()
                return JSONResponse(state["models_cache"])
        except httpx.HTTPError:
            pass
    if state["models_cache"] is None:
        state["models_cache"] = {"object": "list", "data": [{"id": UPG.get("served_model_name", "qwen3.5-9b"),
                                                             "object": "model", "owned_by": "vllm"}]}
    return JSONResponse(state["models_cache"])


# ---------------------------------------------------------------- admin (rollouts): localhost + admin key
def authorize_admin(request: Request) -> None:
    auth = request.headers.get("authorization", "")
    token = auth[7:].encode() if auth.lower().startswith("bearer ") else b""
    if not ADMIN_KEY or not hmac.compare_digest(token, ADMIN_KEY):
        raise HTTPException(401, "unauthorized")


@app.get("/admin/status")
async def admin_status(request: Request):
    authorize_admin(request)
    return {"mode": state["mode"], "serving": getattr(choose(), "name", None),
            "primary": state["primary"].summary(), "standby": state["standby"].summary()}


@app.post("/admin/mode")
async def admin_mode(request: Request):
    """auto: primary when healthy, else standby. drain: new chats go to standby; in-flight ones finish."""
    authorize_admin(request)
    mode = (await request.json()).get("mode")
    if mode not in ("auto", "drain"):
        raise HTTPException(400, "mode must be auto or drain")
    state["mode"] = mode
    save_mode(mode)
    audit({"event": "mode", "mode": mode})
    return {"mode": mode}


@app.post("/admin/reset-stats")
async def admin_reset(request: Request):
    authorize_admin(request)
    for up in (state["primary"], state["standby"]):
        up.reset_stats()
    return {"ok": True}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    authorize(request)
    uid, role = identity(request)
    t0 = time.perf_counter()
    raw = await request.body()
    if len(raw) > LIM["max_request_bytes"]:
        raise HTTPException(413, "request too large")
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        raise HTTPException(400, "invalid JSON")
    # Open WebUI's background memory review runs after a reply, alongside title generation and possibly the
    # user's next message; with concurrent_per_user = 2 it made the next new chat fail with 429 (2026-11-30 E2E).
    # It takes no concurrency slot (still counts toward the 5-min/day limits). Not for API-key traffic.
    background = (not request.headers.get("x-api-key-id") and isinstance(body, dict)
                  and is_memory_review(body.get("messages")))
    if (why := limiter.acquire(uid, concurrent=not background)) is not None:
        audit({"event": "rate_limited", "user": uid, "role": role})
        raise HTTPException(429, why)
    released = background   # no slot taken, nothing to release

    def release():
        nonlocal released
        if not released:
            released = True
            limiter.release(uid)

    try:
        try:
            clean, stats = await asyncio.to_thread(sanitize, body, LIM, POLICY.get("reasoning", {}),
                                                   POLICY.get("sampling", {}))
        except RequestRejected as e:
            audit({"event": "rejected", "user": uid, "role": role, "reason": str(e)})
            raise HTTPException(400, str(e))

        verdict, hit = await moderate(guard_view(clean["messages"]), MOD["block_input"])
        base = {"user": uid, "role": role, **stats, "in_label": verdict.label, "in_cats": verdict.categories,
                "in_guard_s": round(verdict.seconds, 2)}
        # named API keys (llm-apikeys, :8002) say which key was used; store a short hash, never the id itself
        if kid := request.headers.get("x-api-key-id"):
            base["api_key"] = hashlib.sha256(kid.encode()).hexdigest()[:10]
        if hit:
            audit({"event": "blocked_input", **base, "blocked": hit})
            release()
            return refusal(body, blocked_msg(hit, "request"))

        # The 0.8B stand-in writes junk memories ("what is 2*7?", 2026-11-30 E2E during a GPU window): while it
        # serves, answer Open WebUI's memory review with "no changes"; the next turn on the 9B reviews again.
        if stats.get("task") == "memory_review" and getattr(choose(), "name", None) != "primary":
            audit({"event": "memory_review_skipped", **base})
            release()
            return refusal(body, '{"operations": []}')

        if not clean.get("stream"):
            up = await wait_upstream(has_images(clean))
            if up is None:
                release()
                raise HTTPException(503, "the model is restarting; please try again in a minute")
            payload = clean if up.name == "primary" else for_standby(clean)
            base["upstream"] = up.name
            up.inflight += 1
            up.last_request = time.time()
            try:
                try:
                    r = await up.client.post("/v1/chat/completions", json=payload)
                    data = r.json()
                except (httpx.HTTPError, ValueError) as e:
                    up.record(False, err=f"{type(e).__name__}: {e}")
                    raise HTTPException(502, "model error; please retry")
                up.record(r.status_code == 200, ttft=None, err=None if r.status_code == 200 else str(data)[:300])
                if r.status_code == 200:
                    msg = data["choices"][0]["message"]
                    thought = msg.get("reasoning_content") or msg.get("reasoning") or ""
                    answer = thought + (msg.get("content") or "")
                    ov, ohit = await moderate(guard_view(clean["messages"]) + [{"role": "assistant", "content": answer}],
                                              MOD["block_output"])
                    if ohit:
                        msg["content"] = blocked_msg(ohit, "response")
                        msg.pop("tool_calls", None)
                        msg.pop("reasoning_content", None)
                        msg.pop("reasoning", None)
                        data["choices"][0]["finish_reason"] = "content_filter"
                    elif ended_in_thinking(data["choices"][0].get("finish_reason"), msg.get("content"),
                                           msg.get("tool_calls"), thought):
                        msg["content"] = thought.strip()
                        base["repaired"] = True
                    audit({"event": "chat", **base, "out_label": ov.label, "out_cats": ov.categories,
                           "blocked": ohit, "tokens": data.get("usage", {}).get("completion_tokens"),
                           "secs": round(time.perf_counter() - t0, 2)})
                return JSONResponse(data, status_code=r.status_code)
            finally:
                up.inflight -= 1
                release()

        clean.setdefault("stream_options", {})["include_usage"] = True
        return StreamingResponse(stream(clean, base, release, t0), media_type="text/event-stream")
    except BaseException:
        release()
        raise


async def stream(clean: dict, base: dict, release, t0: float):
    """Relay vLLM's SSE stream while re-moderating the growing answer in the background."""
    prompt_view = guard_view(clean["messages"])
    answer, checked_at, pending, hit, usage = "", 0, None, [], None
    thought, content_chars, tool_seen, finish = "", 0, False, None   # for ended_in_thinking()
    cid, model = "chatcmpl-guard", clean.get("model", "")
    up, ttft, t_up = None, None, 0.0

    async def check(text: str):
        return await moderate(prompt_view + [{"role": "assistant", "content": text}], MOD["block_output"])

    try:
        # hold (with SSE keep-alive comments) until the GPU model or the stand-in can take the request
        deadline = time.time() + HOLD_S
        while (up := choose(has_images(clean))) is None and time.time() < deadline:
            yield ": waiting for the model\n\n"
            await wait_upstream(has_images(clean), min(deadline, time.time() + 5))
        if up is None:
            yield _chunk(cid, model, {"role": "assistant", "content": "⚠️ The model is restarting. Please send your "
                                      "message again in a minute."}, "stop")
            yield "data: [DONE]\n\n"
            return
        payload = clean if up.name == "primary" else {**for_standby(clean), "stream_options": {"include_usage": True}}
        base["upstream"] = up.name
        up.inflight += 1
        up.last_request = time.time()
        t_up = time.perf_counter()
        if up.name == "standby" and STANDBY_NOTE:
            yield _chunk(cid, model, {"role": "assistant", "content": STANDBY_NOTE + "\n\n"})
        async with up.client.stream("POST", "/v1/chat/completions", json=payload) as r:
            if r.status_code != 200:
                err = (await r.aread()).decode(errors="replace")[:500]
                up.record(False, err=f"HTTP {r.status_code}: {err}")
                up = None   # recorded already
                yield _chunk(cid, model, {"role": "assistant", "content": f"⚠️ Model error: {err}"}, "stop")
                yield "data: [DONE]\n\n"
                return
            async for line in r.aiter_lines():
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload.strip() == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                cid, model = obj.get("id", cid), obj.get("model", model)
                usage = obj.get("usage") or usage
                for ch in obj.get("choices", []):
                    d = ch.get("delta") or {}
                    r_piece, c_piece = d.get("reasoning_content") or d.get("reasoning") or "", d.get("content") or ""
                    piece = r_piece + c_piece
                    if ttft is None and (piece or d.get("tool_calls")):
                        ttft = time.perf_counter() - t_up
                    answer += piece
                    thought += r_piece
                    content_chars += len(c_piece)
                    tool_seen = tool_seen or bool(d.get("tool_calls"))
                    finish = ch.get("finish_reason") or finish
                # a background check finished: stop the stream if it flagged the answer
                if pending is not None and pending.done():
                    _, hit = pending.result()
                    pending = None
                    if hit:
                        break
                if pending is None and len(answer) - checked_at >= MOD["output_check_every_chars"] and state["guard"]:
                    checked_at = len(answer)
                    pending = asyncio.create_task(check(answer[-6000:]))
                yield line + "\n\n"
        t_done = time.perf_counter()   # upstream finished: speed stats exclude the final moderation pass
        # final verdict on the full answer (waits ~1 s; the text has already streamed)
        if not hit:
            if pending is not None:
                _, hit = await pending
            if not hit:
                ov, hit = await check(answer[-6000:])
        if hit:
            yield _chunk(cid, model, {"content": "\n\n" + blocked_msg(hit, "response")}, "content_filter")
        elif ended_in_thinking(finish, content_chars, tool_seen, thought):
            base["repaired"] = True
            yield _chunk(cid, model, {"content": thought.strip()}, "stop")
        # Free the user's concurrency slot before [DONE]: Open WebUI starts the next request (a new chat's title
        # + answer) the moment it sees [DONE], and the finally below runs only after it closes the stream, so
        # a quick new chat got 429 (2026-11-30 E2E). Idempotent; upstream in-flight is still counted in finally.
        release()
        yield "data: [DONE]\n\n"
        if up is not None:
            up.record(True, ttft, (usage or {}).get("completion_tokens"), t_done - t_up)
            up = None
        audit({"event": "chat", **base, "stream": True, "blocked": hit,
               "tokens": (usage or {}).get("completion_tokens"), "secs": round(time.perf_counter() - t0, 2)})
    except httpx.HTTPError as e:   # upstream died mid-answer (crash): tell the user instead of hanging
        if up is not None:
            up.record(False, err=f"{type(e).__name__}: {e}")
            up = None
        yield _chunk(cid, model, {"content": "\n\n⚠️ The model restarted while answering. Please regenerate."}, "stop")
        yield "data: [DONE]\n\n"
    finally:
        if base.get("upstream"):
            state[base["upstream"]].inflight -= 1
        if pending is not None and not pending.done():
            pending.cancel()
        release()


@app.put("/process")
async def process_document(request: Request):
    """Open WebUI external document loader: returns {page_content, metadata}."""
    authorize(request)
    uid, role = identity(request)
    data = await request.body()
    if len(data) > OCR["max_file_bytes"]:
        raise HTTPException(413, "file too large (25 MB limit)")
    from urllib.parse import unquote
    filename = unquote(request.headers.get("x-filename", "document"))
    if (why := limiter.acquire(uid)) is not None:
        raise HTTPException(429, why)
    t0 = time.perf_counter()
    up = None
    try:
        # OCR needs the vision model: during an upgrade, wait for the GPU model instead of failing
        up = await wait_upstream(vision=True)
        if up is None:
            raise HTTPException(503, "the model is restarting; please upload again in a minute")
        up.inflight += 1
        up.last_request = time.time()
        model = (await up.client.get("/v1/models")).json()["data"][0]["id"]
        result = await extract(data, request.headers.get("content-type", ""), filename, up.client, model,
                               OCR, state["guard"], MOD["document_injection_scan"])
    except UnsupportedDocument as e:
        audit({"event": "document_rejected", "user": uid, "role": role, "reason": str(e)})
        raise HTTPException(415, str(e))
    finally:
        if up is not None:
            up.inflight -= 1
        limiter.release(uid)
    md = result["metadata"]
    audit({"event": "document", "user": uid, "role": role, "bytes": len(data), "pages": md["pages"],
           "ocr_pages": md["ocr_pages"], "injection_warning": md["injection_warning"],
           "secs": round(time.perf_counter() - t0, 2)})
    return result
