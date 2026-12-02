"""Mock upstreams for the API key service parity test. Never talks to vLLM or the real gateway.

  127.0.0.1:19001  mock guardrail gateway: /v1/models, /v1/chat/completions (JSON or SSE with delayed chunks)
  127.0.0.1:19080  mock Open WebUI: /api/v1/auths/ (token -> user, see USERS)

Every request either mock receives is recorded; GET /_mock/requests returns the records and clears them.
The chat mock's behaviour is picked by the request's "model":
  mock-stream (or "stream": true)  SSE, `mock_chunks` chunks `mock_delay` s apart
  mock-error   400 JSON error        mock-text  text/plain without charset     mock-noct  no content-type
  mock-500     500 JSON              mock-drop  SSE that aborts mid-stream
GET /v1/models honours ?-less modes set with POST /_mock/models_mode {"mode": "..."}: ok | text | noct | 502.

Run: envs/gateway/bin/python mock_upstreams.py WEBUI_DB_COPY
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import sys
import time

import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

RECORDS: list[dict] = []
MODELS_MODE = {"mode": "ok"}
USERS: dict[str, object] = {}


async def record(request: Request, service: str) -> bytes:
    body = await request.body()
    RECORDS.append({"service": service, "method": request.method, "path": request.url.path,
                    "query": request.url.query, "headers": [[k.decode("latin-1"), v.decode("latin-1")]
                                                              for k, v in request.scope["headers"]],
                    "body": body.decode("utf-8", "replace") if len(body) <= 4096
                    else {"len": len(body), "sha256": hashlib.sha256(body).hexdigest()}, "t": time.time()})
    return body


async def get_records(request: Request):
    out = list(RECORDS)
    RECORDS.clear()
    return JSONResponse(out)


async def models_mode(request: Request):
    MODELS_MODE["mode"] = (await request.json())["mode"]
    return JSONResponse({"ok": True})


async def models(request: Request):
    await record(request, "gateway")
    data = {"object": "list", "data": [{"id": "qwen3.5-9b", "object": "model", "owned_by": "mock", "note": "café …"}]}
    mode = MODELS_MODE["mode"]
    if mode == "text":
        return Response(b"plain models", media_type="text/plain")
    if mode == "noct":
        r = Response(b"no content type")
        del r.headers["content-type"]
        return r
    if mode == "502":
        return JSONResponse({"error": "bad gateway"}, status_code=502, headers={"X-Upstream-Extra": "dropped"})
    return JSONResponse(data, headers={"X-Upstream-Extra": "dropped"})


def sse(obj) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


async def chat(request: Request):
    body = await record(request, "gateway")
    try:
        req = json.loads(body)
    except ValueError:
        return JSONResponse({"error": {"message": "mock: bad json"}}, status_code=400)
    model = req.get("model", "")
    n, delay = int(req.get("mock_chunks", 5)), float(req.get("mock_delay", 0.3))
    if model == "mock-error":
        return JSONResponse({"error": {"message": "mock refused", "code": "x"}}, status_code=400)
    if model == "mock-500":
        return JSONResponse({"error": "boom"}, status_code=500)
    if model == "mock-text":
        r = Response(b"plain answer")
        r.headers["content-type"] = "text/plain"
        return r
    if model == "mock-noct":
        r = Response(b"answer without content type")
        del r.headers["content-type"]
        return r
    if req.get("stream") or model in ("mock-stream", "mock-drop"):
        async def gen():
            completed = False
            try:
                for i in range(n):
                    yield sse({"i": i, "t": time.time(), "choices": [{"delta": {"content": f"tok{i} é"}}]})
                    if model == "mock-drop" and i == 1:
                        raise RuntimeError("mock: drop the connection")
                    await asyncio.sleep(delay)
                yield b"data: [DONE]\n\n"
                completed = True
            finally:   # records whether the client (the key service) hung up early
                RECORDS.append({"service": "gateway-stream-end", "completed": completed})
        return StreamingResponse(gen(), media_type="text/event-stream", headers={"X-Upstream-Extra": "dropped"})
    return JSONResponse({"id": "chatcmpl-mock", "object": "chat.completion",
                         "choices": [{"index": 0, "message": {"role": "assistant", "content": "hello é"}}],
                         "echo_len": len(body)})


async def webui_auth(request: Request):
    await record(request, "webui")
    auth = request.headers.get("authorization", "")
    token = auth[7:] if auth.startswith("Bearer ") else ""
    user = USERS.get(token)
    if token == "tok-500":
        return JSONResponse({"detail": "boom"}, status_code=500)
    if token == "tok-badjson":
        return Response(b"<html>not json", media_type="text/html")
    if isinstance(user, bytes):     # hand-written JSON (NaN, lone surrogates, ...)
        return Response(user, media_type="application/json")
    if user is None:
        return JSONResponse({"detail": "Not authenticated"}, status_code=401)
    return JSONResponse(user)


def load_users(webui_db: str) -> None:
    con = sqlite3.connect(f"file:{webui_db}?mode=ro", uri=True)
    rows = con.execute('SELECT id, name, email, role FROM "user" ORDER BY created_at').fetchall()
    by_role: dict[str, dict] = {}
    for uid, name, email, role in rows:
        by_role.setdefault(role, {"id": uid, "name": name, "email": email, "role": role})
    admin, user = by_role["admin"], by_role["user"]
    USERS["tok-admin"] = admin
    USERS["tok-user"] = user
    USERS["tok-pending"] = dict(by_role.get("pending") or {"id": "pending-user-id", "name": "P", "email": "p@x"}, role="pending")
    USERS["tok-weird"] = dict(user, name='<b>"Bob" & \'Al\'</b> __BASE__ café \U0001F600')
    USERS["tok-noname"] = {k: v for k, v in user.items() if k != "name"}
    USERS["tok-numname"] = dict(user, name=123)
    USERS["tok-list"] = [user]
    USERS["tok-norole"] = {k: v for k, v in user.items() if k != "role"}
    USERS["tok-listrole"] = dict(user, role=["user"])
    USERS["tok-emptyid"] = dict(user, id="")
    uid = json.dumps(user["id"])
    USERS["tok-nan"] = ('{"id": %s, "name": NaN, "email": "n@x", "role": "user"}' % uid).encode()
    USERS["tok-surr"] = ('{"id": %s, "name": "a\\ud800b", "email": "s@x", "role": "user"}' % uid).encode()
    USERS["tok-utf16"] = json.dumps(dict(user, name="sixteen \u00e9")).encode("utf-16")


async def main() -> None:
    load_users(sys.argv[1])
    gw = Starlette(routes=[Route("/v1/models", models), Route("/v1/chat/completions", chat, methods=["POST"]),
                           Route("/_mock/requests", get_records), Route("/_mock/models_mode", models_mode, methods=["POST"])])
    wu = Starlette(routes=[Route("/api/v1/auths/", webui_auth), Route("/_mock/requests", get_records)])
    servers = [uvicorn.Server(uvicorn.Config(gw, host="127.0.0.1", port=19001, log_level="warning")),
               uvicorn.Server(uvicorn.Config(wu, host="127.0.0.1", port=19080, log_level="warning"))]
    await asyncio.gather(*(s.serve() for s in servers))


if __name__ == "__main__":
    asyncio.run(main())
