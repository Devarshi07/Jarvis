"""Parity test: Python services/api_keys (uvicorn) vs the Rust port (rust/target/release/llm-apikeys).

    envs/gateway/bin/python rust/apikeys/parity/parity_test.py --work DIR

Never touches production: the databases are copied into DIR with SQLite's backup API (webui.db is live), the
upstreams are mocks (mock_upstreams.py: a fake gateway on :19001 and a fake Open WebUI on :19080), and
nothing is ever sent to vLLM (:8000) or the real gateway (:8001).

Both apps run side by side on identical copies:
  Python  127.0.0.1:28002  (and :28102 with dead upstreams, for the 500/503 paths)
  Rust    127.0.0.1:18002  (and :18102)
Every case runs against Python first, then Rust, and diffs: status, response headers (minus Date), body,
the requests the mock gateway / mock Open WebUI received (method, path, body, headers), the lines appended
to logs/apikeys.jsonl, and for SSE the chunk arrival times (chunks must arrive incrementally). Random
parts (new key ids and secrets, timestamps) are normalised. Then the CLI is diffed the same way, and keys
are created by each implementation and used with the other. Exit status 0 = all equal.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SERVICE = ROOT / "services" / "api_keys"
PYTHON = ROOT / "envs" / "gateway" / "bin" / "python"
RUST = ROOT / "rust" / "target" / "release" / "llm-apikeys"
GW_PORT, WEBUI_PORT = 19001, 19080
DEAD_GW, DEAD_WEBUI = 19002, 19082              # nothing listens there
PUBLIC_URL = "https://parity.example.ts.net/"     # trailing slash: both must strip it
GW_KEY = "parity-gateway-key"
assert {GW_PORT, DEAD_GW} & {8000, 8001} == set()   # never the real gateway or vLLM

# headers httpx and reqwest legitimately differ in when calling upstreams (see the report)
UPSTREAM_HEADER_IGNORE = {"host", "user-agent", "accept-encoding", "connection"}


# ------------------------------------------------------------------------------------------ setup
def backup(src: Path, dst: Path) -> None:
    s = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
    d = sqlite3.connect(dst)
    s.backup(d)
    d.close()
    s.close()


def port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def wait_http(url: str, timeout: float = 20) -> None:
    end = time.time() + timeout
    while time.time() < end:
        try:
            httpx.get(url, timeout=1)
            return
        except httpx.HTTPError:
            time.sleep(0.1)
    raise SystemExit(f"{url} did not come up")


class Side:
    def __init__(self, name: str, port: int, dead_port: int, root: Path, db: Path):
        self.name, self.port, self.dead_port, self.root, self.db = name, port, dead_port, root, db
        self.log = root / "logs" / "apikeys.jsonl"
        self.new_ids: list[str] = []
        self.ctx: dict = {}
        self.procs: list[subprocess.Popen] = []

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def env(self, gw: int, webui: int) -> dict:
        e = {k: v for k, v in os.environ.items() if k not in ("FORWARDED_ALLOW_IPS",)}
        e.update(PYTHONDONTWRITEBYTECODE="1", LLM_ROOT=str(self.root), APIKEYS_DB=str(self.db), WEBUI_DB=str(WORK / "webui.db"),
                 GATEWAY_URL=f"http://127.0.0.1:{gw}", OPENWEBUI_URL=f"http://127.0.0.1:{webui}", GATEWAY_API_KEY=GW_KEY,
                 PUBLIC_URL=PUBLIC_URL, RUST_LOG="warn")
        return e

    def start(self) -> None:
        for port, gw, webui in ((self.port, GW_PORT, WEBUI_PORT), (self.dead_port, DEAD_GW, DEAD_WEBUI)):
            env = self.env(gw, webui)
            out = open(WORK / f"{self.name}-{port}.out", "w")
            if self.name == "python":
                cmd = [str(PYTHON), "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(port), "--proxy-headers",
                       "--no-server-header", "--no-access-log", "--timeout-graceful-shutdown", "120"]
                self.procs.append(subprocess.Popen(cmd, cwd=SERVICE, env=env, stdout=out, stderr=subprocess.STDOUT))
            else:
                env["BIND_ADDR"] = f"127.0.0.1:{port}"
                self.procs.append(subprocess.Popen([str(RUST)], cwd=WORK, env=env, stdout=out, stderr=subprocess.STDOUT))
        for port in (self.port, self.dead_port):
            wait_http(f"http://127.0.0.1:{port}/keys/health")

    def stop(self) -> None:
        for p in self.procs:
            p.terminate()
        for p in self.procs:
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()

    def rss(self) -> dict:
        out = {}
        for p in self.procs[:1]:
            status = Path(f"/proc/{p.pid}/status").read_text()
            for k in ("VmRSS", "VmHWM"):
                out[k] = int(re.search(rf"{k}:\s+(\d+) kB", status).group(1))
        return out


# ------------------------------------------------------------------------------------------ requests
def http(side: Side, method: str, path: str, headers: dict | None = None, body: bytes | None = None, ip: str | None = "auto",
         port: int | None = None, json_body=None) -> dict:
    h = dict(headers or {})
    if ip == "auto":
        ip = side.ctx.get("ip")
    if ip:
        h.setdefault("X-Forwarded-For", ip)
    if json_body is not None:
        body = json.dumps(json_body).encode()
    with httpx.Client(timeout=30, follow_redirects=False) as c:
        r = c.request(method, f"http://127.0.0.1:{port or side.port}{path}", headers=h, content=body)
        return resp_dict(r)


def resp_dict(r: httpx.Response) -> dict:
    hs = sorted((k.lower(), v) for k, v in r.headers.multi_items() if k.lower() != "date")
    hs = [(k, ", ".join(sorted(v.split(", "))) if k == "allow" else v) for k, v in hs]
    return {"status": r.status_code, "headers": hs, "body": r.content.decode("utf-8", "replace")}


def raw(side: Side, data: bytes, port: int | None = None, timeout: float = 10) -> dict:
    """A hand-written HTTP request (for paths and headers httpx would normalise). Returns the raw response."""
    s = socket.create_connection(("127.0.0.1", port or side.port), timeout=timeout)
    s.sendall(data)
    chunks = []
    try:
        while True:
            b = s.recv(65536)
            if not b:
                break
            chunks.append(b)
    except (socket.timeout, ConnectionResetError):
        chunks.append(b"<timeout or reset>")
    s.close()
    text = b"".join(chunks).decode("latin-1")
    head, _, body = text.partition("\r\n\r\n")
    lines = head.split("\r\n")
    hs = sorted(tuple(x.split(": ", 1)) for x in lines[1:] if not x.lower().startswith("date:"))
    return {"status_line": lines[0], "headers": hs, "body": body}


def stream(side: Side, key: str, payload: dict, ip: str, close_after: int | None = None) -> dict:
    """POST a streaming chat; records each network read's arrival time."""
    t0 = time.time()
    reads = []
    with httpx.Client(timeout=30) as c:
        with c.stream("POST", f"{side.base}/v1/chat/completions", json=payload,
                      headers={"Authorization": f"Bearer {key}", "X-Forwarded-For": ip}) as r:
            head = resp_dict(httpx.Response(r.status_code, headers=r.headers))
            try:
                for b in r.iter_raw():
                    reads.append((time.time() - t0, b))
                    if close_after is not None and len(reads) >= close_after:
                        break
            except httpx.HTTPError as e:
                reads.append((time.time() - t0, f"<{type(e).__name__}>".encode()))
    body = b"".join(b for _, b in reads).decode("utf-8", "replace")
    events = [t for t, b in reads if b"data:" in b]
    return {"status": head["status"], "headers": head["headers"], "body": body, "reads_with_data": len(events),
            "first": events[0] if events else None, "last": events[-1] if events else None}


# ------------------------------------------------------------------------------------------ normalisation
NOW = time.time()


def _ts_token(n: int):
    for days in (0, 7, 30, 90, 365):
        if abs(n - NOW - days * 86400) < 600:
            return f"<now+{days}d>"
    return None


def norm_text(s: str, side: Side) -> str:
    for port in (side.port, side.dead_port):
        s = s.replace(f"127.0.0.1:{port}", "127.0.0.1:PORT")
    s = re.sub(r"(llm_[0-9a-f]{8}_)[A-Za-z0-9_-]{43}", r"\1<SECRET>", s)
    for i, kid in enumerate(side.new_ids):
        s = s.replace(kid, f"<NEW{i}>")
    s = re.sub(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{4}", "<TS>", s)
    s = re.sub(r"(?<![0-9.])1[0-9]{9}(?![0-9.])", lambda m: _ts_token(int(m.group(0))) or m.group(0), s)
    for days in (0, 7, 30, 90, 365):              # CLI dates (minute resolution)
        for off in range(-10, 11):
            t = time.strftime("%Y-%m-%d %H:%M", time.localtime(NOW + days * 86400 + off * 60))
            s = s.replace(t, f"<now+{days}d>")
    s = re.sub(r'"t": [0-9.]+', '"t": <t>', s)     # mock SSE timestamps
    return s


def norm(obj, side: Side):
    if isinstance(obj, str):
        return norm_text(obj, side)
    if isinstance(obj, bool) or obj is None or isinstance(obj, float):
        return obj
    if isinstance(obj, int):
        return _ts_token(obj) or obj
    if isinstance(obj, (list, tuple)):
        return [norm(x, side) for x in obj]
    return {k: norm(v, side) for k, v in obj.items()}


def parse_lists(obj):
    """Key lists are ORDER BY created_at DESC: keys created in the same second on one side may straddle a
    second boundary on the other. Check each side's order against its own timestamps here (before they are
    normalised), then sort_lists() compares the lists as sets."""
    if isinstance(obj, list):
        return [parse_lists(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    out = {k: parse_lists(v) for k, v in obj.items()}
    if isinstance(out.get("body"), str) and out["body"].startswith('{"user":'):
        d = json.loads(out["body"])
        ok = True
        by_time = lambda k: -k["created_at"]                                   # noqa: E731
        by_user = lambda k: (k["user_id"], -k["created_at"])                   # noqa: E731 (list_keys(None))
        for name in ("keys", "others"):
            if name in d:
                ok &= any([key(k) for k in d[name]] == sorted(key(k) for k in d[name])
                          for key in ((by_time, by_user) if name == "keys" else (by_user,)))
        out["body"], out["order_ok"] = d, ok
    return out


def sort_lists(obj):
    if isinstance(obj, list):
        return [sort_lists(x) for x in obj]
    if not isinstance(obj, dict):
        return obj
    out = {k: sort_lists(v) for k, v in obj.items()}
    for name in ("keys", "others"):
        if isinstance(out.get(name), list):
            out[name] = sorted(out[name], key=lambda k: json.dumps(k, sort_keys=True, ensure_ascii=False))
    if isinstance(out.get("stdout"), str) and out["stdout"].startswith("ID  "):
        lines = out["stdout"].split("\n")
        out["stdout"] = "\n".join(lines[:1] + sorted(lines[1:]))
    return out


def learn_ids(obj, side: Side) -> None:
    s = json.dumps(obj, ensure_ascii=False)
    for kid in re.findall(r'llm_([0-9a-f]{8})_[A-Za-z0-9_-]{43}', s) + re.findall(r"Created key ([0-9a-f]{8})", s):
        if kid not in side.new_ids and kid not in SEED_IDS:
            side.new_ids.append(kid)


def mock_records() -> list:
    out = []
    for port in (GW_PORT, WEBUI_PORT):
        for rec in httpx.get(f"http://127.0.0.1:{port}/_mock/requests", timeout=5).json():
            if rec["service"] == "gateway-stream-end" and port == WEBUI_PORT:
                continue
            rec.pop("t", None)
            if "headers" in rec:
                rec["headers"] = sorted([k, v] for k, v in rec["headers"] if k not in UPSTREAM_HEADER_IGNORE)
            out.append(rec)
    return out


def read_new_log(side: Side, offset: int) -> list:
    if not side.log.exists():
        return []
    data = side.log.read_bytes()[offset:].decode()
    return [line for line in data.split("\n") if line]


# ------------------------------------------------------------------------------------------ cases
CASES: list = []


def case(name: str, timing: bool = False):
    def deco(fn):
        CASES.append((name, fn, timing))
        return fn
    return deco


def H(cookie: str | None = None, xrw: str | None = "keys", origin: str | None = None, extra: dict | None = None) -> dict:
    h = {}
    if cookie is not None:
        h["Cookie"] = cookie
    if xrw is not None:
        h["X-Requested-With"] = xrw
    if origin is not None:
        h["Origin"] = origin
    h.update(extra or {})
    return h


def bearer(k: str) -> dict:
    return {"Authorization": f"Bearer {k}"}


# --- routing and static
@case("health")
def _(s): return http(s, "GET", "/keys/health")
@case("health HEAD -> 405")
def _(s): return raw(s, b"HEAD /keys/health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
@case("POST /keys -> 405")
def _(s): return http(s, "POST", "/keys")
@case("GET /keys/api/create -> 405")
def _(s): return http(s, "GET", "/keys/api/create")
@case("OPTIONS /v1/anything -> 405 allow")
def _(s): return http(s, "OPTIONS", "/v1/anything")
@case("unknown path 404")
def _(s): return http(s, "GET", "/nope")
@case("redirect /keys/ (host header)")
def _(s): return http(s, "GET", "/keys/?theme=dark", headers={"Host": "pop-os.example:443", "X-Forwarded-Proto": "https"})
@case("redirect /v1 -> /v1/")
def _(s): return http(s, "GET", "/v1")
@case("redirect /keys/health// without Host (HTTP/1.1)")
def _(s): return raw(s, b"GET /keys/health// HTTP/1.1\r\nConnection: close\r\n\r\n")
@case("redirect over HTTP/1.0 (status and Location only)")
def _(s):
    r = raw(s, b"GET /keys/health// HTTP/1.0\r\n\r\n")
    return {"status": r["status_line"].split(" ", 1)[1], "location": dict(r["headers"]).get("location")}
@case("redirect with bad host header")
def _(s): return raw(s, b"GET /keys/health/ HTTP/1.1\r\nHost: bad host!\r\nConnection: close\r\n\r\n")
@case("percent-decoded route /keys/%68ealth")
def _(s): return raw(s, b"GET /keys/%68ealth HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
@case("trailing newline route /keys%0A")
def _(s): return raw(s, b"GET /keys%0A HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
@case("v1 catch-all with decoded path")
def _(s): return raw(s, b"GET /v1/emb%C3%A9d%2Fx%FF HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
@case("v1 path with newline -> 404")
def _(s): return raw(s, b"GET /v1/a%0Ab HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
@case("POST /v1/models -> 404 not available")
def _(s): return http(s, "POST", "/v1/models", headers=bearer(KEYS["active"]))
@case("DELETE /v1/embeddings -> 404")
def _(s): return http(s, "DELETE", "/v1/embeddings")
@case("loader.js")
def _(s):
    r = http(s, "GET", "/static/loader.js")
    r["same_as_file"] = r["body"] == (SERVICE / "static" / "loader.js").read_text()
    return r


# --- API auth
for nm, hdrs in [("no key", {}), ("basic auth", {"Authorization": "Basic abc"}),
                 ("bad llm key", None), ("sk key", {"Authorization": "Bearer sk-123"}), ("short llm_", {"Authorization": "Bearer llm_ab"})]:
    def mk(hdrs=hdrs):
        def f(s):
            h = hdrs if hdrs is not None else bearer("llm_deadbeef_" + "A" * 43)
            return http(s, "GET", "/v1/models", headers=h)
        return f
    case(f"auth fails: {nm}")(mk())

case("auth fails: empty bearer (raw)")(lambda s: raw(s, b"GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer   \r\n"
                                                      b"X-Api-Key: ignored\r\nConnection: close\r\n\r\n"))
case("auth fails: latin-1 bytes in key (raw)")(lambda s: raw(s, b"GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer llm_\xe9\xa0bc\xa0\r\n"
                                                             b"Connection: close\r\n\r\n"))
for nm in ("revoked", "expired", "pending", "orphan"):
    case(f"auth fails: {nm} key")(lambda s, nm=nm: http(s, "GET", "/v1/models", headers=bearer(KEYS[nm])))
case("auth fails: wrong secret for real id")(lambda s: http(s, "GET", "/v1/models", headers=bearer(KEYS["active"][:-1] + ("A" if KEYS["active"][-1] != "A" else "B"))))
case("auth fails: chat without key")(lambda s: http(s, "POST", "/v1/chat/completions", json_body={"model": "x"}))
case("models ok (bearer)")(lambda s: http(s, "GET", "/v1/models", headers=bearer(KEYS["active"])))
case("models ok (x-api-key)")(lambda s: http(s, "GET", "/v1/models", headers={"X-Api-Key": KEYS["active"]}))
case("models ok (BEARER, spaces, raw)")(lambda s: raw(s, b"GET /v1/models HTTP/1.1\r\nHost: x\r\nAuthorization: BEARER  \t "
                                                      + KEYS["active"].encode() + b" \t \r\nConnection: close\r\n\r\n"))
case("basic auth + valid x-api-key")(lambda s: http(s, "GET", "/v1/models", headers={"Authorization": "Basic x", "X-Api-Key": KEYS["active"]}))
case("models ok (admin key)")(lambda s: http(s, "GET", "/v1/models", headers=bearer(KEYS["admin"])))


def set_models_mode(mode):
    httpx.post(f"http://127.0.0.1:{GW_PORT}/_mock/models_mode", json={"mode": mode})


for mode in ("text", "noct", "502"):
    def mk(mode=mode):
        def f(s):
            set_models_mode(mode)
            try:
                return http(s, "GET", "/v1/models", headers=bearer(KEYS["active"]))
            finally:
                set_models_mode("ok")
        return f
    case(f"models upstream mode {mode}")(mk())

case("chat non-stream")(lambda s: http(s, "POST", "/v1/chat/completions", headers=bearer(KEYS["active"]),
                                        json_body={"model": "qwen3.5-9b", "messages": [{"role": "user", "content": "héllo"}]}))
case("chat passes invalid JSON through")(lambda s: http(s, "POST", "/v1/chat/completions", headers=bearer(KEYS["active"]), body=b"{not json\xff"))
for m in ("mock-error", "mock-500", "mock-text", "mock-noct"):
    case(f"chat upstream {m}")(lambda s, m=m: http(s, "POST", "/v1/chat/completions", headers=bearer(KEYS["active"]), json_body={"model": m}))


@case("chat stream (incremental)", timing=True)
def _(s):
    return stream(s, KEYS["active"], {"model": "mock-stream", "stream": True, "mock_chunks": 6, "mock_delay": 0.3}, s.ctx["ip"])


@case("chat stream with upstream drop")
def _(s):
    r = stream(s, KEYS["active"], {"model": "mock-drop", "stream": True, "mock_chunks": 5, "mock_delay": 0.1}, s.ctx["ip"])
    r.pop("first"); r.pop("last")
    time.sleep(0.5)
    return r


@case("client disconnect closes upstream")
def _(s):
    r = stream(s, KEYS["active"], {"model": "mock-stream", "stream": True, "mock_chunks": 8, "mock_delay": 0.4}, s.ctx["ip"], close_after=1)
    time.sleep(2.0)
    return {"status": r["status"], "headers": r["headers"]}


@case("chat 413 by content-length")
def _(s):
    k = KEYS["active"].encode()
    return raw(s, b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer " + k +
               b"\r\nX-Forwarded-For: " + s.ctx["ip"].encode() + b"\r\nContent-Length: 40000001\r\nConnection: close\r\n\r\n{}")


@case("chat 413 by streamed (chunked) body")
def _(s):
    def gen():
        for _ in range(41):
            yield b"x" * 1_000_000
    try:
        with httpx.Client(timeout=60) as c:
            r = c.post(f"{s.base}/v1/chat/completions", content=gen(), headers={**bearer(KEYS["active"]), "X-Forwarded-For": s.ctx["ip"]})
            return resp_dict(r)
    except httpx.HTTPError as e:
        return {"error": type(e).__name__}


@case("chat 40,000,000-byte body is accepted")
def _(s):
    body = b'{"model":"mock-small","pad":"' + b"y" * (40_000_000 - 31) + b'"}'
    r = http(s, "POST", "/v1/chat/completions", headers=bearer(KEYS["active"]), body=body)
    return {"len": len(body), **r}


@case("client ip: XFF chain picks first untrusted from the right")
def _(s): return http(s, "GET", "/v1/models", headers={"X-Forwarded-For": "1.1.1.1, 2.2.2.2, 127.0.0.1"}, ip=None)
@case("client ip: two XFF headers")
def _(s): return raw(s, b"GET /v1/models HTTP/1.1\r\nHost: x\r\nX-Forwarded-For: 5.5.5.5\r\nX-Forwarded-For: 6.6.6.6:1234\r\nConnection: close\r\n\r\n")
@case("client ip: IPv6 with port")
def _(s): return http(s, "GET", "/v1/models", headers={"X-Forwarded-For": "[2001:db8::7]:443"}, ip=None)


@case("rate limit: 30 bad keys then 429, valid key from same ip also 429, other ip fine")
def _(s):
    out = [http(s, "GET", "/v1/models", headers=bearer("llm_bad"), ip="203.0.113.9")["status"] for _ in range(30)]
    out.append(http(s, "GET", "/v1/models", headers=bearer("llm_bad"), ip="203.0.113.9"))
    out.append(http(s, "GET", "/v1/models", headers=bearer(KEYS["active"]), ip="203.0.113.9"))
    out.append(http(s, "POST", "/v1/chat/completions", headers=bearer(KEYS["active"]), ip="203.0.113.9", json_body={}))
    out.append(http(s, "GET", "/v1/models", headers=bearer(KEYS["active"]), ip="203.0.113.10")["status"])
    out.append(http(s, "GET", "/v1/nope", ip="203.0.113.9"))      # unauthenticated routes are not limited
    return out


# --- dead upstreams (separate instances)
case("dead gateway: chat -> 503")(lambda s: http(s, "POST", "/v1/chat/completions", headers=bearer(KEYS["active"]), json_body={}, port=s.dead_port))
case("dead gateway: models -> 500")(lambda s: http(s, "GET", "/v1/models", headers=bearer(KEYS["active"]), port=s.dead_port))
case("dead webui: /keys -> 500")(lambda s: http(s, "GET", "/keys", headers=H("token=tok-user"), port=s.dead_port))
case("dead webui: no cookie still 401 page")(lambda s: http(s, "GET", "/keys", port=s.dead_port))

# --- /keys page
for nm, cookie, q in [("no cookie", None, ""), ("no cookie embedded dark", None, "?theme=dark&embed=1"), ("bad theme", None, "?theme=blue&embed=2"),
                      ("sk token", "token=sk-abc", ""), ("llm token", "token=llm_x", ""), ("unknown token", "token=nope", "?theme=light"),
                      ("pending", "token=tok-pending", "?embed=1"), ("user", "token=tok-user", "?theme=%64ark&theme=light"),
                      ("admin view", "a=1; token=tok-admin; b=2", "?view=admin"), ("weird name", "token=tok-weird", ""),
                      ("no name", "token=tok-noname", ""), ("numeric name", "token=tok-numname", ""), ("list user", "token=tok-list", ""),
                      ("bad json", "token=tok-badjson", ""), ("webui 500", "token=tok-500", ""), ("no role", "token=tok-norole", ""),
                      ("list role", "token=tok-listrole", ""), ("NaN name", "token=tok-nan", ""), ("surrogate name", "token=tok-surr", ""),
                      ("utf-16 json", "token=tok-utf16", ""), ("quoted cookie", 'token="tok-\\165ser"', ""),
                      ("non-ascii cookie", "token=tok-é", "")]:
    def mk(cookie=cookie, q=q):
        def f(s):
            if cookie is not None and not cookie.isascii():
                return raw(s, b"GET /keys HTTP/1.1\r\nHost: x\r\nCookie: " + cookie.encode("latin-1") + b"\r\nConnection: close\r\n\r\n")
            return http(s, "GET", "/keys" + q, headers=H(cookie, xrw=None))
        return f
    case(f"/keys page: {nm}")(mk())

# --- /keys/api
U, A = "token=tok-user", "token=tok-admin"
case("list: not signed in")(lambda s: http(s, "GET", "/keys/api/list", headers=H(None)))
case("list: pending")(lambda s: http(s, "GET", "/keys/api/list", headers=H("token=tok-pending")))
case("list: missing X-Requested-With")(lambda s: http(s, "GET", "/keys/api/list", headers=H(U, xrw=None)))
case("list: wrong X-Requested-With")(lambda s: http(s, "GET", "/keys/api/list", headers=H(U, xrw="XMLHttpRequest")))
case("list: bad origin")(lambda s: http(s, "GET", "/keys/api/list", headers=H(U, origin="https://evil.example")))
case("list: origin null")(lambda s: http(s, "GET", "/keys/api/list", headers=H(U, origin="null")))
case("list: public origin with slashes")(lambda s: http(s, "GET", "/keys/api/list", headers=H(U, origin="https://parity.example.ts.net//")))
case("list: localhost origin")(lambda s: http(s, "GET", "/keys/api/list", headers=H(U, origin="http://localhost:8002")))
case("list: user")(lambda s: http(s, "GET", "/keys/api/list", headers=H(U)))
case("list: admin sees everyone")(lambda s: http(s, "GET", "/keys/api/list", headers=H(A)))
case("list: weird name")(lambda s: http(s, "GET", "/keys/api/list", headers=H("token=tok-weird")))
case("list: no name")(lambda s: http(s, "GET", "/keys/api/list", headers=H("token=tok-noname")))
case("list: numeric name")(lambda s: http(s, "GET", "/keys/api/list", headers=H("token=tok-numname")))
case("list: NaN name -> 500")(lambda s: http(s, "GET", "/keys/api/list", headers=H("token=tok-nan")))
case("list: surrogate name -> 500")(lambda s: http(s, "GET", "/keys/api/list", headers=H("token=tok-surr")))
case("list: empty user id lists all keys")(lambda s: http(s, "GET", "/keys/api/list", headers=H("token=tok-emptyid")))
case("list: list role -> 500")(lambda s: http(s, "GET", "/keys/api/list", headers=H("token=tok-listrole")))


def create(s, body=None, cookie=U, raw_body=None, **kw):
    h = H(cookie, **kw)
    h["Content-Type"] = "application/json"
    return http(s, "POST", "/keys/api/create", headers=h, body=raw_body, json_body=body)


case("create: not signed in")(lambda s: create(s, {"name": "x"}, cookie=None))
case("create: same-origin checked before body")(lambda s: create(s, raw_body=b"not json", xrw=None))
case("create: bad origin")(lambda s: create(s, {"name": "x"}, origin="http://127.0.0.1:8003"))
case("create: ok")(lambda s: create(s, {"name": "  parity laptop ", "expiry": "30"}))
case("create: duplicate (case-insensitive)")(lambda s: create(s, {"name": "PARITY LAPTOP"}))
case("create: duplicate of a revoked name is fine")(lambda s: create(s, {"name": "parity revoked", "expiry": "never"}))
case("create: bad name")(lambda s: create(s, {"name": "bad,name"}))
case("create: empty name")(lambda s: create(s, {"expiry": "7"}))
case("create: 41-char name")(lambda s: create(s, {"name": "x" * 41}))
case("create: unicode name")(lambda s: create(s, {"name": "café ünïcødé ²"}))
case("create: combining mark refused")(lambda s: create(s, {"name": "é"}))
case("create: bad expiry")(lambda s: create(s, {"name": "exp", "expiry": "14"}))
case("create: int expiry 7 -> '7'")(lambda s: create(s, {"name": "int expiry", "expiry": 7}))
case("create: null name -> 'None'")(lambda s: create(s, {"name": None, "expiry": "7"}))
case("create: float name")(lambda s: create(s, raw_body=b'{"name": 1e16, "expiry": "7"}'))
case("create: bool name")(lambda s: create(s, {"name": True, "expiry": "7"}))
case("create: list name")(lambda s: create(s, {"name": ["a"]}))
case("create: surrogate name")(lambda s: create(s, raw_body=b'{"name": "a\\ud800"}'))
case("create: utf-16 body")(lambda s: create(s, raw_body=json.dumps({"name": "utf16 key", "expiry": "7"}).encode("utf-16")))
case("create: body not JSON -> 500")(lambda s: create(s, raw_body=b"{nope"))
case("create: body is a list -> 500")(lambda s: create(s, raw_body=b"[1]"))
case("create: empty body -> 500")(lambda s: create(s, raw_body=b""))
case("create: pending user")(lambda s: create(s, {"name": "x"}, cookie="token=tok-pending"))
case("create: weird-name user ok")(lambda s: create(s, {"name": "weird's key"}, cookie="token=tok-weird"))
case("create: until the limit")(lambda s: [create(s, {"name": f"bulk {i}", "expiry": "7"}) for i in range(8)])


def new_key_id(s, i):
    return s.new_ids[i] if i < len(s.new_ids) else "00000000"


def revoke(s, kid, cookie=U, **kw):
    h = H(cookie, **kw)
    return http(s, "POST", "/keys/api/revoke", headers=h, json_body={"id": kid} if kid is not None else {})


case("revoke: own new key")(lambda s: revoke(s, new_key_id(s, 0)))
case("revoke: again -> 404")(lambda s: revoke(s, new_key_id(s, 0)))
case("revoke: missing id -> 404")(lambda s: revoke(s, None))
case("revoke: user can't revoke admin's key")(lambda s: revoke(s, KEY_IDS["admin2"]))
case("revoke: admin revokes user's key")(lambda s: revoke(s, KEY_IDS["user2"], cookie=A))
case("revoke: surrogate id -> 500")(lambda s: http(s, "POST", "/keys/api/revoke", headers=H(U), body=b'{"id": "\\udc00"}'))
case("revoke: numeric id")(lambda s: http(s, "POST", "/keys/api/revoke", headers=H(U), body=b'{"id": 12345678}'))
case("revoke: not signed in")(lambda s: revoke(s, "x", cookie=None))
case("revoke: missing header")(lambda s: revoke(s, "x", xrw=None))
case("revoke: revoked key no longer authenticates")(lambda s: http(s, "GET", "/v1/models", headers=bearer(KEYS["user2"])))
case("list: user after changes")(lambda s: http(s, "GET", "/keys/api/list", headers=H(U)))
case("list: admin after changes")(lambda s: http(s, "GET", "/keys/api/list", headers=H(A)))


# ------------------------------------------------------------------------------------------ CLI
CLI_CASES = [
    [], ["-h"], ["list", "-h"], ["create", "-h"], ["revoke", "-h"], ["revoke-user", "-h"], ["bogus"], ["create", "a"],
    ["create", "a", "b", "--expiry", "5"], ["list", "--user"], ["list", "x"], ["--x", "list"], ["create", "a", "b", "--expiry"],
    ["create", "a", "b", "--e=7", "--foo"], ["revoke"], ["list", "--al", "--u=nobody@example.com"], ["--", "list"],
    ["list", "--", "--all"], ["revoke", "--", "--x"], ["list", "--user", "--", "x"], ["list", "--all=1"], ["-hx"], ["list", "-hx"],
    ["revoke", "-5"], ["revoke", "-a b"], ["revoke", "-ab"], ["list", "--help=x"], ["revoke", "--", "a", "b"], ["-x", "list"],
    ["revoke-user", ""], ["revoke-user", "nobody'x@example.com"], ["list"], ["list", "--all"], ["list", "--user", "@USER@"],
    ["list", "--user", "@USER_UPPER@", "--all"], ["create", "@USER@", "cli key", "--expiry", "never"], ["create", "@USER@", "CLI KEY"],
    ["create", "@USER@", "bad/name,"], ["create", "nobody@example.com", "x"], ["create", "@USER@", "cli week", "--expiry=7"],
    ["revoke", "@NEW0@"], ["revoke", "llm_@NEW1@_whatever"], ["revoke", "@NEW0@"], ["revoke-user", "@ADMIN@"], ["list", "--all"],
]


def run_cli(side: Side, args: list, db: Path) -> dict:
    env = {**os.environ, "APIKEYS_DB": str(db), "WEBUI_DB": str(WORK / "webui.db"), "PYTHONDONTWRITEBYTECODE": "1", "COLUMNS": "80"}
    subst = {"@USER@": USER["email"], "@USER_UPPER@": USER["email"].upper(), "@ADMIN@": ADMIN["email"]}
    out = []
    for a in args:
        for k, v in subst.items():
            a = a.replace(k, v)
        for i, kid in enumerate(side.new_ids):
            a = a.replace(f"@NEW{i}@", kid)
        out.append(a)
    cmd = [str(PYTHON), "cli.py", *out] if side.name == "python" else [str(RUST), "cli", *out]
    p = subprocess.run(cmd, cwd=SERVICE, env=env, capture_output=True, timeout=30)
    return {"rc": p.returncode, "stdout": p.stdout.decode(), "stderr": p.stderr.decode()}


# ------------------------------------------------------------------------------------------ main
def main() -> None:
    global WORK, KEYS, KEY_IDS, SEED_IDS, USER, ADMIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="scratch directory for DB copies, logs and process output")
    ap.add_argument("-v", action="store_true", help="print every result")
    a = ap.parse_args()
    WORK = Path(a.work).resolve()
    WORK.mkdir(parents=True, exist_ok=True)
    for p in WORK.glob("*"):
        if p.is_file() or p.is_symlink():
            p.unlink()
    for port in (GW_PORT, WEBUI_PORT, DEAD_GW, DEAD_WEBUI, 28002, 18002, 28102, 18102):
        if not port_free(port):
            raise SystemExit(f"port {port} is busy")
    if not RUST.exists():
        raise SystemExit(f"build first: {RUST}")

    # copies of the live databases (read-only backup API), plus a pending user
    backup(ROOT / "webui-data" / "webui.db", WORK / "webui.db")
    backup(ROOT / "webui-data" / "apikeys.db", WORK / "seed.db")
    con = sqlite3.connect(WORK / "webui.db")
    users = [dict(zip(("id", "name", "email", "role"), r)) for r in con.execute('SELECT id, name, email, role FROM "user" ORDER BY created_at')]
    ADMIN = next(u for u in users if u["role"] == "admin")
    USER = next(u for u in users if u["role"] == "user")
    pend = next(u for u in users if u["role"] == "user" and u["id"] != USER["id"])
    con.execute("UPDATE \"user\" SET role='pending' WHERE id=?", (pend["id"],))
    con.commit()
    con.close()

    # seed keys with the Python store, so both sides start from identical data
    os.environ["APIKEYS_DB"], os.environ["WEBUI_DB"] = str(WORK / "seed.db"), str(WORK / "webui.db")
    sys.path.insert(0, str(SERVICE))
    sys.dont_write_bytecode = True
    import store
    store.DB_PATH, store.WEBUI_DB = WORK / "seed.db", WORK / "webui.db"
    store.init()
    KEYS = {}
    for nm, uid, expiry in [("active", USER["id"], "90"), ("revoked", USER["id"], "30"), ("expired", USER["id"], "7"),
                            ("pending", pend["id"], "90"), ("orphan", "deleted-user-0000", "never"), ("admin", ADMIN["id"], "365"),
                            ("admin2", ADMIN["id"], "7"), ("user2", USER["id"], "7")]:
        KEYS[nm] = store.create(uid, f"parity {nm}", expiry)[0]
    KEY_IDS = {k: v[4:12] for k, v in KEYS.items()}
    store.revoke(KEY_IDS["revoked"], "parity")
    with sqlite3.connect(WORK / "seed.db") as c:
        c.execute("UPDATE keys SET expires_at=? WHERE id=?", (int(time.time()) - 10, KEY_IDS["expired"]))
    SEED_IDS = {r[0] for r in sqlite3.connect(WORK / "seed.db").execute("SELECT id FROM keys")}

    sides = []
    for name, port, dead in (("python", 28002, 28102), ("rust", 18002, 18102)):
        root = WORK / f"{name}-root"
        (root / "logs").mkdir(parents=True, exist_ok=True)
        (root / "logs" / "apikeys.jsonl").unlink(missing_ok=True)
        link = root / "services"
        if not link.exists():
            link.symlink_to(ROOT / "services")       # Rust serves services/api_keys/static/loader.js under $LLM_ROOT
        db = WORK / f"{name}.db"
        db.write_bytes((WORK / "seed.db").read_bytes())
        os.chmod(db, 0o600)
        sides.append(Side(name, port, dead, root, db))
    py, rs = sides

    mock_out = open(WORK / "mock.out", "w")
    mock = subprocess.Popen([str(PYTHON), str(HERE / "mock_upstreams.py"), str(WORK / "webui.db")], cwd=WORK, stdout=mock_out,
                            stderr=subprocess.STDOUT)
    fails = 0
    try:
        wait_http(f"http://127.0.0.1:{GW_PORT}/_mock/requests")
        wait_http(f"http://127.0.0.1:{WEBUI_PORT}/_mock/requests")
        for s in sides:
            s.start()
        mock_records()
        rss_idle = {s.name: s.rss() for s in sides}

        # ---------------------------------------------------------------- HTTP cases
        for n, (name, fn, timing) in enumerate(CASES):
            results = []
            for s in sides:
                s.ctx["ip"] = f"192.0.2.{n % 250 + 1}"
                off = s.log.stat().st_size if s.log.exists() else 0
                res = fn(s)
                time.sleep(0.05)
                learn_ids(res, s)
                rec = mock_records()
                logs = read_new_log(s, off)
                results.append({"result": res, "upstream": rec, "log": logs})
            a_, b_ = (sort_lists(norm(parse_lists(r), s)) for r, s in zip(results, sides))
            extra = ""
            if timing:
                for s, r in zip(sides, results):
                    res = r["result"]
                    span = (res["last"] or 0) - (res["first"] or 0)
                    ok = res["reads_with_data"] >= 6 and span >= 0.3 * 5 * 0.8
                    extra += f" [{s.name}: {res['reads_with_data']} reads, first {res['first']:.2f}s last {res['last']:.2f}s {'incremental' if ok else 'BUFFERED'}]"
                    if not ok:
                        fails += 1
                for r in (a_, b_):
                    for k in ("first", "last"):
                        r["result"].pop(k)
            if '"order_ok": false' in json.dumps([a_, b_]):
                fails += 1
                print(f"FAIL  {name}: key list not ordered by created_at DESC")
            elif a_ == b_:
                print(f"PASS  {name}{extra}")
                if a.v:
                    print("      ", json.dumps(a_, ensure_ascii=False)[:2000])
            else:
                fails += 1
                print(f"FAIL  {name}{extra}")
                print("   python:", json.dumps(a_, ensure_ascii=False)[:4000])
                print("   rust:  ", json.dumps(b_, ensure_ascii=False)[:4000])

        # ---------------------------------------------------------------- key compatibility across implementations
        # Python store creates a key in Rust's database -> Rust authenticates it; Rust CLI creates one in Python's -> Python does.
        store.DB_PATH = rs.db
        py_made, _ = store.create(USER["id"], "made by python", "7")
        r1 = http(rs, "GET", "/v1/models", headers=bearer(py_made), ip="198.51.100.1")
        env = {**os.environ, "APIKEYS_DB": str(py.db), "WEBUI_DB": str(WORK / "webui.db")}
        out = subprocess.run([str(RUST), "cli", "create", USER["email"], "made by rust", "--expiry", "7"], env=env, capture_output=True, text=True)
        rs_made = out.stdout.strip().splitlines()[-1]
        r2 = http(py, "GET", "/v1/models", headers=bearer(rs_made), ip="198.51.100.1")
        hash_ok = sqlite3.connect(py.db).execute("SELECT hash FROM keys WHERE id=?", (rs_made[4:12],)).fetchone()[0] == store._hash(rs_made)
        mode_ok = all(oct(p.stat().st_mode & 0o777) == "0o600" for p in (py.db, rs.db))
        compat = r1["status"] == 200 and r2["status"] == 200 and hash_ok and mode_ok
        fails += not compat
        print(f"{'PASS' if compat else 'FAIL'}  cross-implementation keys: python-made key on rust {r1['status']}, rust-made key on python "
              f"{r2['status']}, rust hash == sha256 {hash_ok}, db mode 0600 {mode_ok}")
        mock_records()

        rss_busy = {s.name: s.rss() for s in sides}
        # ---------------------------------------------------------------- CLI
        for s in sides:
            s.new_ids.clear()
            db = WORK / f"cli-{s.name}.db"
            db.write_bytes((WORK / "seed.db").read_bytes())
            s.ctx["cli_db"] = db
        for args in CLI_CASES:
            res = []
            for s in sides:
                r = run_cli(s, args, s.ctx["cli_db"])
                learn_ids(r, s)
                res.append(sort_lists(norm(r, s)))
            if res[0] == res[1]:
                print(f"PASS  cli {args}")
            else:
                fails += 1
                print(f"FAIL  cli {args}\n   python: {json.dumps(res[0], ensure_ascii=False)}\n   rust:   {json.dumps(res[1], ensure_ascii=False)}")

        print()
        for s in sides:
            print(f"RSS {s.name:6}: idle {rss_idle[s.name]['VmRSS'] / 1024:.1f} MiB, after tests {rss_busy[s.name]['VmRSS'] / 1024:.1f} MiB, "
                  f"peak {rss_busy[s.name]['VmHWM'] / 1024:.1f} MiB")
    finally:
        for s in sides:
            s.stop()
        mock.terminate()
        mock.wait(10)
    total = len(CASES) + 1 + len(CLI_CASES)
    print(f"\n{total - fails}/{total} passed" if not fails else f"\n{fails} FAILED of {total}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
