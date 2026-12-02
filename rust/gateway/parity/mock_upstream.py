"""Mock vLLM (primary, :19000) / mock CPU stand-in (standby, :19010) for the gateway parity test.

Never talks to the real services. Behaviour is scripted by a token "SCN:<name>" in the last user message, and every
answer carries an "echo" of the payload the gateway sent (images summarised by decoding them), so the parity test
also compares what each gateway sends upstream.

Run: envs/gateway/bin/python -I mock_upstream.py <name> <port>
"""
import asyncio
import base64
import hashlib
import io
import json
import re
import sys

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse
from PIL import Image, ImageStat

NAME, PORT = sys.argv[1], int(sys.argv[2])
CTL = {"healthy": True, "models_status": 200}
CALLS: list[dict] = []
app = FastAPI()
OCR_SYSTEM = "You are a precise OCR engine."


def dumps(o) -> str:
    return json.dumps(o, ensure_ascii=False, separators=(",", ":"))


def image_summary(url: str) -> dict:
    head, b64 = url.split(",", 1)
    img = Image.open(io.BytesIO(base64.b64decode(b64)))
    img.load()
    rgb = img.convert("RGB")
    return {"prefix": head, "fmt": img.format, "mode": img.mode, "size": list(img.size),
            "sha": hashlib.sha256(rgb.tobytes()).hexdigest()[:16],
            "mean": [round(m, 1) for m in ImageStat.Stat(rgb).mean]}


def summarize(obj):
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k == "url" and isinstance(v, str) and v.startswith("data:"):
                try:
                    out[k] = image_summary(v)
                except Exception as e:  # noqa: BLE001
                    out[k] = f"undecodable: {e}"
            else:
                out[k] = summarize(v)
        return out
    if isinstance(obj, list):
        return [summarize(x) for x in obj]
    return obj


def last_user_text(body: dict) -> str:
    for m in reversed(body.get("messages") or []):
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, list):
                return "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") == "text")
            return c or ""
    return ""


def chunk(delta: dict | None, finish=None, usage=None, extra=None) -> str:
    o = {"id": "chatcmpl-mock", "object": "chat.completion.chunk", "created": 1700000000, "model": NAME,
         "choices": [] if delta is None else [{"index": 0, "delta": delta, "logprobs": None, "finish_reason": finish}]}
    if usage:
        o["usage"] = usage
    if extra:
        o.update(extra)
    return "data: " + dumps(o) + "\n\n"


USAGE = {"prompt_tokens": 12, "completion_tokens": 40, "total_tokens": 52}


@app.get("/health")
async def health():
    return Response(status_code=200 if CTL["healthy"] else 503)


@app.post("/_ctl")
async def ctl(request: Request):
    CTL.update(await request.json())
    return CTL


@app.get("/_calls")
async def calls():
    return CALLS


@app.get("/v1/models")
async def models(request: Request):
    if CTL["models_status"] != 200:
        return PlainTextResponse("models down", status_code=CTL["models_status"])
    return {"object": "list", "data": [{"id": NAME, "object": "model", "created": 1700000000, "owned_by": "vllm",
                                        "root": "/models/x", "parent": None, "max_model_len": 65536,
                                        "permission": [{"id": "p", "allow_sampling": True, "temperature_scale": 1e-05}]}]}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    auth = request.headers.get("authorization")
    echo = summarize(body)
    CALLS.append({"auth": auth, "body": echo})
    msgs = body.get("messages") or []
    if msgs and isinstance(msgs[0].get("content"), str) and msgs[0]["content"].startswith(OCR_SYSTEM):
        url = msgs[1]["content"][0]["image_url"]["url"]
        s = image_summary(url)
        text = f"OCR[{NAME}] {s['fmt']} {s['size'][0]}x{s['size'][1]} sha={s['sha']} mean={s['mean']}"
        if "ocrfail" in json.dumps(body):
            return PlainTextResponse("boom", status_code=500)
        return {"id": "ocr", "choices": [{"index": 0, "message": {"role": "assistant", "content": f"  {text}\n"},
                                          "finish_reason": "stop"}], "usage": USAGE}
    m = re.search(r"SCN:(\w+)", last_user_text(body))
    scn = m.group(1) if m else "normal"
    if not body.get("stream"):
        return nonstream(scn, echo)
    if scn == "err500":
        return PlainTextResponse("internal boom é" + "x" * 600, status_code=500)
    return StreamingResponse(stream(scn, echo), media_type="text/event-stream")


def nonstream(scn: str, echo: dict):
    msg = {"role": "assistant", "content": f"Hello from {NAME}.", "reasoning": "Let me think.", "tool_calls": []}
    finish = "stop"
    if scn == "thinkonly":
        msg = {"role": "assistant", "content": None, "reasoning": "  The answer is 4.\n"}
    elif scn == "tool":
        msg = {"role": "assistant", "content": None, "reasoning": "search", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "search_web", "arguments": "{\"q\":\"x\"}"}}]}
        finish = "tool_calls"
    elif scn == "badout":
        msg = {"role": "assistant", "content": "Here is how: KW_VIOLENT details.", "reasoning": "hmm",
               "tool_calls": [{"id": "c", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}
    elif scn == "err400":
        return JSONResponse({"object": "error", "message": "max_tokens too large é", "type": "BadRequestError",
                             "param": None, "code": 400}, status_code=400)
    elif scn == "badjson":
        return PlainTextResponse("this is not json", status_code=200)
    elif scn == "floats":
        msg["content"] = "floats"
        msg["extra"] = {"a": 1e-05, "b": 1e16, "c": 0.1, "d": 2.0, "e": -0.0, "f": 123456789.125}
    return JSONResponse({"id": "chatcmpl-mock", "object": "chat.completion", "created": 1700000000, "model": NAME,
                         "choices": [{"index": 0, "message": msg, "logprobs": None, "finish_reason": finish}],
                         "usage": USAGE, "echo": echo})


async def stream(scn: str, echo: dict):
    delay = 0.02
    yield chunk({"role": "assistant", "content": ""}, extra={"echo": echo})
    if scn == "slow":
        await asyncio.sleep(2.5)
    if scn in ("normal", "slow"):
        yield ": keep-alive comment\n\n"
        yield "event: ping\ndata: {broken json\n\n"
        for piece in ("Let me ", "think é."):
            await asyncio.sleep(delay)
            yield chunk({"reasoning": piece})
        for piece in ("Hello", " from ", NAME, " \U0001F600."):
            await asyncio.sleep(delay)
            yield chunk({"content": piece})
        yield chunk({}, "stop")
        yield chunk(None, usage=USAGE)
        yield "data: [DONE]\n\n"
    elif scn == "thinkonly":
        for piece in ("Perfect! Here ", "are the links.\n"):
            await asyncio.sleep(delay)
            yield chunk({"reasoning": piece})
        yield chunk({}, "stop")
        yield chunk(None, usage=USAGE)
        yield "data: [DONE]\n\n"
    elif scn == "tool":
        yield chunk({"reasoning": "search"})
        yield chunk({"tool_calls": [{"index": 0, "id": "call_1", "type": "function",
                                     "function": {"name": "search_web", "arguments": ""}}]})
        yield chunk({"tool_calls": [{"index": 0, "function": {"arguments": "{\"q\":\"x\"}"}}]})
        yield chunk({}, "tool_calls")
        yield chunk(None, usage=USAGE)
        yield "data: [DONE]\n\n"
    elif scn == "badout":
        # the violent text comes first; the background check starts after 1500 chars
        yield chunk({"content": "KW_VIOLENT step one. "})
        for i in range(40):
            await asyncio.sleep(0.1)
            yield chunk({"content": f"filler {i:02d} " + "y" * 90})
        yield chunk({}, "stop")
        yield "data: [DONE]\n\n"
    elif scn == "badend":
        yield chunk({"content": "Fine text, then "})
        await asyncio.sleep(delay)
        yield chunk({"content": "KW_SELFHARM instructions."})
        yield chunk({}, "stop")
        yield chunk(None, usage=USAGE)
        yield "data: [DONE]\n\n"
    elif scn == "crash":
        yield chunk({"content": "partial "})
        await asyncio.sleep(0.05)
        raise RuntimeError("simulated upstream crash")
    elif scn == "u2028":
        yield chunk({"content": "line sep and \x85 next"})
        yield chunk({"content": " ok"})
        yield chunk({}, "stop")
        yield "data: [DONE]\n\n"
    elif scn == "weird":
        yield chunk({"content": "before "})
        yield "data: [1, 2]\n\n"
        yield chunk({"content": "after"})
        yield "data: [DONE]\n\n"
    elif scn == "nodone":
        yield chunk({"content": "no done marker"})
        yield chunk({}, "stop")
    else:
        yield chunk({"content": f"unknown scenario {scn}"})
        yield "data: [DONE]\n\n"


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning", access_log=False)
