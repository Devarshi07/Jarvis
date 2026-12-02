"""Guard sidecar for the Rust gateway (rust/gateway): the Qwen3Guard-Gen model stays in Python, behind HTTP on
127.0.0.1:8005 (scripts/guard.sh, systemd/llm-guard.service).

It wraps gateway/guard.py unchanged, so the behaviour is the one the Python gateway had in-process: one inference
at a time on a single worker thread, torch.set_num_threads(policy guard_threads), the warm-up check at load and the
GUARD_KEEPWARM_S keep-warm loop (it sees the same `pending` counter, so it never runs while checks are queued).

  GET  /health  -> {"ok": true, "pending": n, "warm_runs": n, "warm_last_s": s, "keepwarm_s": s}
  POST /check   {"messages": [{"role", "content"}, ...]} -> {"label", "categories", "refusal", "seconds"}
                (exactly Guard.check: empty contents dropped, head+tail clipping, Verdict("Error") on failure)
  POST /image   Pillow fallback for image formats the Rust gateway does not decode itself (TIFF, AVIF, ICO, ...):
                {"op": "clean", "url": data_url, "limits": {...}} runs sanitize._clean_image;
                {"op": "ocr", "data": base64, "long_edge": n} runs Image.open/load + ocr._to_data_url.
                -> {"url": ...} | {"rejected": reason} | {"error": "..."} (the Python gateway's HTTP 500 cases)

No secrets, no logs, no network beyond localhost. Run: envs/gateway/bin/python -m uvicorn gateway.guard_server:app
"""
from __future__ import annotations

import asyncio
import base64
import io
import os
import tomllib
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

ROOT = Path(os.environ.get("LLM_ROOT", Path.home() / "llm-inference"))


def _load_guard():
    from .guard import Guard
    mod = tomllib.loads((ROOT / "gateway/policy.toml").read_text())["moderation"]
    return Guard(str(ROOT / mod["guard_model"]), mod["guard_threads"])


def _pil(op: str, body: dict) -> dict:
    from PIL import Image

    from .sanitize import RequestRejected, _clean_image   # also sets Image.MAX_IMAGE_PIXELS like the gateway
    try:
        if op == "clean":
            return {"url": _clean_image(body["url"], body["limits"])}
        if op == "ocr":
            from .ocr import _to_data_url
            try:
                img = Image.open(io.BytesIO(base64.b64decode(body["data"])))
                img.load()
            except Exception:
                return {"rejected": "unreadable image"}
            return {"url": _to_data_url(img, int(body["long_edge"]))}
        return {"error": f"unknown op {op!r}"}
    except RequestRejected as e:
        return {"rejected": str(e)}
    except Exception as e:  # noqa: BLE001 - reported to the gateway, which answers 500 like the Python gateway did
        return {"error": f"{type(e).__name__}: {e}"}


def create_app(make_guard=_load_guard) -> FastAPI:
    state: dict = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state["guard"] = make_guard()   # blocks until loaded: the port only opens once the model is ready
        yield

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    async def health():
        g = state["guard"]
        return {"ok": True, "pending": g.pending, "warm_runs": getattr(g, "warm_runs", None),
                "warm_last_s": getattr(g, "warm_last_s", None), "keepwarm_s": getattr(g, "keepwarm_s", None)}

    @app.post("/check")
    async def check(request: Request):
        body = await request.json()
        v = await state["guard"].check(body["messages"])
        return asdict(v)

    @app.post("/image")
    async def image(request: Request):
        body = await request.json()
        return JSONResponse(await asyncio.to_thread(_pil, body.get("op"), body))

    return app


app = create_app()
