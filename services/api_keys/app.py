"""Named API keys for the private LLM (127.0.0.1:8002). Tailscale Funnel routes /v1 and /keys here.

  /v1/models, /v1/chat/completions   OpenAI-compatible API. Checks an llm_… key, then forwards to the guardrail
                                     gateway (127.0.0.1:8001) as the key's owner, so the gateway's sanitizing,
                                     moderation, per-user rate limits and audit log all apply unchanged.
  /keys                              page where signed-in Open WebUI users create, name and revoke their keys
                                     (admins also see and revoke everyone's)
  /keys/api/*                        JSON behind that page (Open WebUI session cookie + same-origin header)

Keys are stored hashed in webui-data/apikeys.db (see store.py). Admin CLI: scripts/keys.sh.
"""
from __future__ import annotations

import asyncio
import html
import json
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

import store

GATEWAY = os.environ.get("GATEWAY_URL", "http://127.0.0.1:8001")
GATEWAY_KEY = os.environ["GATEWAY_API_KEY"]
WEBUI = os.environ.get("OPENWEBUI_URL", "http://127.0.0.1:8080")
PUBLIC_URL = os.environ.get("PUBLIC_URL", "https://your-host.ts.net").rstrip("/")
MAX_BODY = 40_000_000                                   # same as the gateway's max_request_bytes
LOG = Path(os.environ.get("LLM_ROOT", Path.home() / "llm-inference")) / "logs" / "apikeys.jsonl"
ROLE_TTL = 15                                           # seconds a user's Open WebUI role is cached

gw: httpx.AsyncClient
webui: httpx.AsyncClient
_roles: dict[str, tuple[str | None, float]] = {}
_fails: dict[str, deque] = defaultdict(deque)          # client ip -> timestamps of failed key checks


@asynccontextmanager
async def lifespan(app: FastAPI):
    global gw, webui
    store.init()
    gw = httpx.AsyncClient(base_url=GATEWAY, timeout=httpx.Timeout(10, read=900, write=60, pool=30))
    webui = httpx.AsyncClient(base_url=WEBUI, timeout=10)
    yield
    await gw.aclose()
    await webui.aclose()


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def log(event: dict) -> None:
    event["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    try:
        with LOG.open("a") as f:
            f.write(json.dumps(event) + "\n")
    except OSError:
        pass


def client_ip(request: Request) -> str:
    # uvicorn --proxy-headers already resolved X-Forwarded-For from the trusted local proxy (Funnel);
    # reading the raw header instead would let a client fake its address and dodge the failure limit.
    return request.client.host if request.client else "?"


def oai_error(status: int, message: str, code: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "invalid_request_error", "code": code}},
                        status_code=status, headers={"WWW-Authenticate": "Bearer"} if status == 401 else None)


# ---------------------------------------------------------------- API (key auth -> gateway)
def _too_many_failures(ip: str) -> bool:
    q, now = _fails[ip], time.monotonic()
    while q and q[0] < now - 300:
        q.popleft()
    return len(q) >= 30


async def owner_role(user_id: str) -> str | None:
    hit = _roles.get(user_id)
    if hit and hit[1] > time.monotonic():
        return hit[0]
    user = await asyncio.to_thread(store.webui_user, user_id)
    role = user["role"] if user else None
    _roles[user_id] = (role, time.monotonic() + ROLE_TTL)
    return role


async def authenticate(request: Request) -> dict | JSONResponse:
    ip = client_ip(request)
    if _too_many_failures(ip):
        return oai_error(429, "too many invalid API keys from this address; try again in a few minutes", "rate_limited")
    auth = request.headers.get("authorization", "")
    key = auth[7:].strip() if auth[:7].lower() == "bearer " else request.headers.get("x-api-key", "").strip()
    row = await asyncio.to_thread(store.verify, key) if key else None
    role = await owner_role(row["user_id"]) if row else None
    if not row or role not in store.ACTIVE_ROLES:
        _fails[ip].append(time.monotonic())
        log({"event": "auth_failed", "ip": ip, "key_id": row["id"] if row else (key[4:12] if key.startswith("llm_") else None),
             "reason": "no key" if not key else "invalid, expired or revoked" if not row else f"owner role {role}"})
        return oai_error(401, "invalid, expired or revoked API key" if key else
                         "missing API key: send 'Authorization: Bearer llm_…'", "invalid_api_key")
    row["role"] = role
    asyncio.get_running_loop().run_in_executor(None, store.touch, row["id"])   # last used / use count
    return row


def gateway_headers(row: dict) -> dict:
    return {"Authorization": f"Bearer {GATEWAY_KEY}",
            "X-OpenWebUI-User-Id": row["user_id"],          # the gateway's rate limits and audit key on this
            "X-OpenWebUI-User-Role": row["role"],
            "X-Api-Key-Id": row["id"]}


@app.get("/v1/models")
async def models(request: Request):
    row = await authenticate(request)
    if isinstance(row, JSONResponse):
        return row
    r = await gw.get("/v1/models", headers=gateway_headers(row))
    return Response(r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))


@app.post("/v1/chat/completions")
async def chat(request: Request):
    row = await authenticate(request)
    if isinstance(row, JSONResponse):
        return row
    if int(request.headers.get("content-length") or 0) > MAX_BODY:
        return oai_error(413, "request too large", "request_too_large")
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY:
            return oai_error(413, "request too large", "request_too_large")
    headers = gateway_headers(row) | {"Content-Type": "application/json"}
    try:
        upstream = await gw.send(gw.build_request("POST", "/v1/chat/completions", content=bytes(body), headers=headers),
                                 stream=True)
    except httpx.HTTPError:
        return oai_error(503, "the model is unavailable right now; try again shortly", "upstream_unavailable")

    async def relay():
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()      # client disconnect -> close upstream -> gateway stops generating

    return StreamingResponse(relay(), status_code=upstream.status_code,
                             media_type=upstream.headers.get("content-type", "application/json"),
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.api_route("/v1/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
async def not_supported(path: str):
    return oai_error(404, f"/v1/{path} is not available; supported: /v1/models, /v1/chat/completions", "not_found")


# ---------------------------------------------------------------- /keys page (Open WebUI session)
async def session_user(request: Request) -> dict:
    """The signed-in Open WebUI user, from its own session cookie. API keys are never accepted here."""
    token = request.cookies.get("token", "")
    if not token or token.startswith(("sk-", "llm_")):
        raise HTTPException(401, "not signed in")
    r = await webui.get("/api/v1/auths/", headers={"Authorization": f"Bearer {token}"})
    if r.status_code != 200:
        raise HTTPException(401, "not signed in")
    user = r.json()
    if user.get("role") not in store.ACTIVE_ROLES:
        raise HTTPException(403, "your account is not approved yet")
    return user


def same_origin(request: Request) -> None:
    """Blocks cross-site requests: a custom header can't be sent cross-origin without a CORS preflight we never allow."""
    if request.headers.get("x-requested-with") != "keys":
        raise HTTPException(400, "missing header")
    origin = request.headers.get("origin")
    if origin and origin.rstrip("/") not in (PUBLIC_URL, "http://127.0.0.1:8002", "http://localhost:8002"):
        raise HTTPException(403, "bad origin")


def no_store(data) -> JSONResponse:
    return JSONResponse(data, headers={"Cache-Control": "no-store"})


@app.get("/keys/api/list")
async def api_list(request: Request):
    user = await session_user(request)
    same_origin(request)
    mine = await asyncio.to_thread(store.list_keys, user["id"])
    out = {"user": {"name": user.get("name"), "role": user["role"]}, "keys": mine, "max": store.MAX_KEYS_PER_USER}
    if user["role"] == "admin":
        everyone = [k for k in await asyncio.to_thread(store.list_keys) if k["user_id"] != user["id"]]
        names = {}
        for k in everyone:
            if k["user_id"] not in names:
                u = await asyncio.to_thread(store.webui_user, k["user_id"])
                names[k["user_id"]] = (u["name"] + " <" + u["email"] + ">") if u else "(deleted user)"
            k["owner"] = names[k["user_id"]]
        out["others"] = everyone
    return no_store(out)


@app.post("/keys/api/create")
async def api_create(request: Request):
    user = await session_user(request)
    same_origin(request)
    data = await request.json()
    try:
        key, row = await asyncio.to_thread(store.create, user["id"], str(data.get("name", "")), str(data.get("expiry", "90")))
    except store.KeyError_ as e:
        raise HTTPException(400, str(e))
    log({"event": "created", "key_id": row["id"], "user": user["id"], "name": row["name"], "expires_at": row["expires_at"],
         "ip": client_ip(request)})
    return no_store({"key": key, "row": row})


@app.post("/keys/api/revoke")
async def api_revoke(request: Request):
    user = await session_user(request)
    same_origin(request)
    kid = str((await request.json()).get("id", ""))
    owner = None if user["role"] == "admin" else user["id"]      # admins may revoke any key
    if not await asyncio.to_thread(store.revoke, kid, f"user:{user['id']}", owner):
        raise HTTPException(404, "no such active key")
    log({"event": "revoked", "key_id": kid, "by": user["id"], "ip": client_ip(request)})
    return no_store({"ok": True})


LOADER_JS = (Path(__file__).parent / "static" / "loader.js").read_text()


@app.get("/static/loader.js")
async def loader_js():
    """Open WebUI's customization hook (index.html loads it on every page): adds "API keys" to the user menu."""
    return Response(LOADER_JS, media_type="text/javascript; charset=utf-8",
                    headers={"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"})


@app.get("/keys/health")
async def health():
    return {"ok": True}


@app.get("/keys")
async def keys_page(request: Request):
    try:
        user = await session_user(request)
    except HTTPException as e:
        msg = ("Your account is waiting for approval." if e.status_code == 403
               else f'Sign in to <a href="{PUBLIC_URL}/auth?redirect=%2Fkeys" target="_top">the chat</a> first, then come back here.')
        return page("API keys", f"<h1>API keys</h1><p class='sub'>{msg}</p>", e.status_code, request)
    return page("API keys", PAGE_BODY.replace("__NAME__", html.escape(user.get("name") or ""))
                .replace("__BASE__", html.escape(PUBLIC_URL)), request=request)


def page(title: str, body: str, status: int = 200, request: Request | None = None) -> HTMLResponse:
    q = request.query_params if request else {}
    theme = q.get("theme") if q.get("theme") in ("dark", "light") else ""     # from Open WebUI when embedded
    embed = "embed" if q.get("embed") == "1" else ""
    return HTMLResponse(f"""<!doctype html><html lang="en" data-theme="{theme}" class="{embed}"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title>
<meta name="referrer" content="no-referrer">
<style>
 :root {{ --bg:#0f1115; --card:#171a21; --fg:#e8eaf0; --muted:#9aa3b2; --accent:#7c9cff; --bad:#ff7a7a; --ok:#6bd49a; --warn:#e6b450; --line:#262b36; }}
 @media (prefers-color-scheme: light) {{ :root:not([data-theme="dark"]) {{ --bg:#f6f7fb; --card:#fff; --fg:#151821; --muted:#5b6475; --accent:#3a5bd9; --bad:#c62828; --ok:#1b8a4b; --warn:#9a6700; --line:#e3e6ee; }} }}
 :root[data-theme="light"] {{ --bg:#f6f7fb; --card:#fff; --fg:#151821; --muted:#5b6475; --accent:#3a5bd9; --bad:#c62828; --ok:#1b8a4b; --warn:#9a6700; --line:#e3e6ee; }}
 .embed main {{ padding:20px 16px 8px }} .embed h1 {{ padding-right:40px }}
 * {{ box-sizing:border-box }} body {{ margin:0; font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); }}
 main {{ max-width:900px; margin:0 auto; padding:32px 16px; }} h1 {{ font-size:22px; margin:0 0 4px }} h2 {{ font-size:16px; margin:0 0 12px }}
 p.sub {{ color:var(--muted); margin:0 0 24px }}
 .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px; margin-bottom:18px; }}
 label {{ display:block; color:var(--muted); font-size:13px; margin-bottom:4px }}
 input, select {{ width:100%; padding:9px 10px; border-radius:8px; border:1px solid var(--line); background:var(--bg); color:var(--fg); font:inherit }}
 .row {{ display:grid; grid-template-columns:2fr 1fr auto; gap:12px; align-items:end }}
 @media (max-width:560px) {{ .row {{ grid-template-columns:1fr }} }}
 button {{ padding:9px 14px; border-radius:8px; border:0; background:var(--accent); color:#fff; font:inherit; font-weight:600; cursor:pointer }}
 button.ghost {{ background:transparent; color:var(--bad); border:1px solid var(--line); padding:5px 10px; font-weight:500 }}
 table {{ width:100%; border-collapse:collapse; font-size:14px }} th, td {{ text-align:left; padding:8px 6px; border-bottom:1px solid var(--line); vertical-align:top }}
 th {{ color:var(--muted); font-weight:500 }} code, pre {{ font-size:12.5px; word-break:break-all }}
 pre {{ white-space:pre-wrap; background:var(--bg); border:1px solid var(--line); border-radius:8px; padding:10px; margin:8px 0 0 }}
 .active {{ color:var(--ok) }} .expired, .revoked {{ color:var(--muted) }} .soon {{ color:var(--warn) }} .muted {{ color:var(--muted) }} .bad {{ color:var(--bad) }}
 a {{ color:var(--accent) }} .scroll {{ overflow-x:auto }} .hidden {{ display:none }}
 .new {{ border:1px solid var(--ok); }} .new code {{ display:block; padding:10px; background:var(--bg); border:1px solid var(--line); border-radius:8px; margin:8px 0 }}
</style></head><body><main>{body}</main></body></html>""", status_code=status,
        headers={"Cache-Control": "no-store", "X-Frame-Options": "SAMEORIGIN",
                 "Content-Security-Policy": "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                                            "connect-src 'self'; frame-ancestors 'self'; base-uri 'none'; form-action 'none'"})


PAGE_BODY = r"""
<h1>API keys</h1>
<p class="sub">Signed in as <b>__NAME__</b>. Keys let your own scripts and apps use the model through an
OpenAI-compatible API. Treat a key like a password: anyone who has it can use your account's quota.</p>

<div class="card">
  <h2>Create a key</h2>
  <div class="row">
    <div><label for="name">Name (what it's for)</label><input id="name" maxlength="40" placeholder="e.g. laptop, home-server, notebook"></div>
    <div><label for="expiry">Expires</label><select id="expiry">
      <option value="7">in 7 days</option><option value="30">in 30 days</option><option value="90" selected>in 90 days</option>
      <option value="365">in 1 year</option><option value="never">never</option></select></div>
    <div><button id="create">Create key</button></div>
  </div>
  <p id="err" class="bad hidden"></p>
</div>

<div id="newcard" class="card new hidden">
  <h2>Your new key: <span id="newname"></span></h2>
  <p class="muted" style="margin:0">Copy it now. It is shown <b>only once</b> and can't be recovered; if you lose it, revoke it and create another.</p>
  <code id="newkey"></code>
  <button id="copy">Copy key</button>
</div>

<div class="card">
  <h2>Your keys <span id="count" class="muted"></span></h2>
  <div class="scroll"><table><thead><tr><th>Name</th><th>Key</th><th>Created</th><th>Expires</th><th>Last used</th><th>Status</th><th></th></tr></thead>
  <tbody id="mine"></tbody></table></div>
</div>

<div id="otherscard" class="card hidden">
  <h2>All users' keys (admin)</h2>
  <div class="scroll"><table><thead><tr><th>Owner</th><th>Name</th><th>Key</th><th>Created</th><th>Expires</th><th>Last used</th><th>Status</th><th></th></tr></thead>
  <tbody id="others"></tbody></table></div>
</div>

<div class="card">
  <h2>Using a key</h2>
  <pre>curl __BASE__/v1/chat/completions \
  -H "Authorization: Bearer $LLM_API_KEY" -H "Content-Type: application/json" \
  -d '{"model": "qwen3.5-9b", "messages": [{"role": "user", "content": "Hello"}]}'</pre>
  <pre>from openai import OpenAI
client = OpenAI(base_url="__BASE__/v1", api_key=os.environ["LLM_API_KEY"])
r = client.chat.completions.create(model="qwen3.5-9b", messages=[{"role": "user", "content": "Hello"}])</pre>
  <p class="muted" style="margin:10px 0 0">Only <code>/v1/models</code> and <code>/v1/chat/completions</code> are available.
  Effort: add <code>"reasoning_effort": "none"</code> (fast, no thinking), <code>"low"</code>, <code>"medium"</code> or
  <code>"high"</code> (default; thinks as long as needed).
  Unsupported options (<code>n</code> &gt; 1, <code>logprobs</code>, <code>logit_bias</code>, …) are silently ignored.
  The same content rules and rate limits apply as in the chat.</p>
</div>

<script>
const H = {"X-Requested-With": "keys", "Content-Type": "application/json"};
const $ = id => document.getElementById(id);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const day = t => t ? new Date(t * 1000).toLocaleDateString(undefined, {year:"numeric", month:"short", day:"numeric"}) : "";
const ago = t => { if (!t) return "never"; const s = Date.now()/1000 - t;
  return s < 60 ? "just now" : s < 3600 ? Math.floor(s/60) + " min ago" : s < 86400 ? Math.floor(s/3600) + " h ago" : day(t); };
function expires(k) {
  if (!k.expires_at) return "never";
  const d = (k.expires_at - Date.now()/1000) / 86400;
  return k.status === "active" && d < 7 ? `<span class="soon">${day(k.expires_at)}</span>` : day(k.expires_at);
}
function rows(list, withOwner) {
  if (!list.length) return `<tr><td colspan="${withOwner ? 8 : 7}" class="muted">No keys yet.</td></tr>`;
  return list.map(k => `<tr>${withOwner ? `<td>${esc(k.owner)}</td>` : ""}<td>${esc(k.name)}</td><td><code>${esc(k.prefix)}</code></td>
    <td>${day(k.created_at)}</td><td>${expires(k)}</td><td>${ago(k.last_used)}${k.uses ? ` <span class="muted">(${k.uses})</span>` : ""}</td>
    <td class="${k.status}">${k.status}</td>
    <td>${k.status === "active" ? `<button class="ghost" data-id="${esc(k.id)}" data-name="${esc(k.name)}">Revoke</button>` : ""}</td></tr>`).join("");
}
async function call(path, body) {
  const r = await fetch("/keys/api/" + path, body ? {method: "POST", headers: H, body: JSON.stringify(body), credentials: "same-origin"}
                                                   : {headers: H, credentials: "same-origin"});
  const d = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(d.detail || ("HTTP " + r.status));
  return d;
}
async function load() {
  const d = await call("list");
  const live = d.keys.filter(k => k.status === "active").length;
  $("count").textContent = `(${live} of ${d.max} active)`;
  $("mine").innerHTML = rows(d.keys, false);
  if (d.others) { $("otherscard").classList.remove("hidden"); $("others").innerHTML = rows(d.others, true); }
}
document.addEventListener("click", async e => {
  const b = e.target.closest("button.ghost"); if (!b) return;
  if (!confirm(`Revoke "${b.dataset.name}"? Apps using it stop working immediately. This can't be undone.`)) return;
  try { await call("revoke", {id: b.dataset.id}); load(); } catch (err) { alert(err.message); }
});
$("create").onclick = async () => {
  $("err").classList.add("hidden");
  try {
    const d = await call("create", {name: $("name").value, expiry: $("expiry").value});
    $("newkey").textContent = d.key; $("newname").textContent = d.row.name; $("copy").textContent = "Copy key";
    $("newcard").classList.remove("hidden"); $("name").value = ""; load();
  } catch (err) { $("err").textContent = err.message; $("err").classList.remove("hidden"); }
};
$("name").addEventListener("keydown", e => { if (e.key === "Enter") $("create").click(); });
$("copy").onclick = () => navigator.clipboard.writeText($("newkey").textContent).then(() => $("copy").textContent = "Copied");
if (new URLSearchParams(location.search).get("view") === "admin") {     // opened from the Admin Panel tab
  const first = document.querySelector(".card");
  first.parentNode.insertBefore($("otherscard"), first);
}
load().catch(err => { $("mine").innerHTML = `<tr><td colspan="7" class="bad">${esc(err.message)}</td></tr>`; });
</script>"""
