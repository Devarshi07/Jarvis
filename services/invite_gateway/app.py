"""Invite-only sign-up for Open WebUI.

Tailscale Funnel routes only these paths here (everything else, including chat streaming and
websockets, goes straight to Open WebUI on 127.0.0.1:8080):

  /join/<code>             invite link: validates the code, sets a short-lived signed cookie
                           that unlocks sign-up in this browser, redirects to the sign-up page
  /invites ...             admin page + JSON API to create / list / revoke invite links
                           (only for a logged-in Open WebUI admin)
  /api/config              proxied; `enable_signup` is shown as true only to invited browsers,
                           so the "Sign up" option is hidden from everyone else
  /api/v1/auths/signup     proxied only with a valid invite cookie; each success consumes one
                           use of the invite and is recorded (who joined with which link)

Open WebUI itself keeps sign-up enabled with default role "user": the gateway is the gate, so
an invite link is the approval. Invites live in webui-data/invites.db (backed up daily).
"""
from __future__ import annotations

import html
import json
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

ROOT = Path(os.environ.get("LLM_ROOT", Path.home() / "llm-inference"))
DB_PATH = ROOT / "webui-data" / "invites.db"
WEBUI = os.environ.get("OPENWEBUI_URL", "http://127.0.0.1:8080")
PUBLIC_URL = os.environ.get("PUBLIC_URL", "https://your-host.ts.net").rstrip("/")
COOKIE = "llm_invite"
COOKIE_MAX_AGE = 3600  # an opened invite link unlocks sign-up for one hour in that browser
SIGNER = URLSafeTimedSerializer(os.environ["WEBUI_SECRET_KEY"], salt="llm-invite-v1")
HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding", "te", "upgrade", "host",
               "content-length", "content-encoding", "proxy-authorization", "proxy-authenticate"}

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
client = httpx.AsyncClient(base_url=WEBUI, timeout=60)


# ---------------------------------------------------------------- storage
@contextmanager
def db():
    con = sqlite3.connect(DB_PATH, timeout=10, isolation_level=None)
    con.row_factory = sqlite3.Row
    try:
        yield con
    finally:
        con.close()


def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with db() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS invites (
            code TEXT PRIMARY KEY, note TEXT, created_by TEXT, created_at INTEGER,
            expires_at INTEGER, max_uses INTEGER, uses INTEGER DEFAULT 0, revoked INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS redemptions (
            code TEXT, email TEXT, name TEXT, used_at INTEGER);
        """)


init_db()


def invite_status(row: sqlite3.Row | None) -> str:
    if row is None:
        return "unknown"
    if row["revoked"]:
        return "revoked"
    if row["expires_at"] and row["expires_at"] < time.time():
        return "expired"
    if row["uses"] >= row["max_uses"]:
        return "used up"
    return "active"


def get_invite(code: str) -> sqlite3.Row | None:
    with db() as con:
        return con.execute("SELECT * FROM invites WHERE code = ?", (code,)).fetchone()


def cookie_code(request: Request) -> str | None:
    """The invite code carried by this browser's signed cookie, if still valid."""
    raw = request.cookies.get(COOKIE)
    if not raw:
        return None
    try:
        code = SIGNER.loads(raw, max_age=COOKIE_MAX_AGE)
    except (BadSignature, SignatureExpired):
        return None
    return code if invite_status(get_invite(code)) == "active" else None


# ---------------------------------------------------------------- helpers
def page(title: str, body: str, status: int = 200) -> HTMLResponse:
    return HTMLResponse(f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title>
<style>
 :root {{ --bg:#0f1115; --card:#171a21; --fg:#e8eaf0; --muted:#9aa3b2; --accent:#7c9cff; --bad:#ff7a7a; --ok:#6bd49a; --line:#262b36; }}
 @media (prefers-color-scheme: light) {{ :root {{ --bg:#f6f7fb; --card:#fff; --fg:#151821; --muted:#5b6475; --accent:#3a5bd9; --bad:#c62828; --ok:#1b8a4b; --line:#e3e6ee; }} }}
 * {{ box-sizing:border-box }} body {{ margin:0; font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--fg); }}
 main {{ max-width:880px; margin:0 auto; padding:32px 16px; }} h1 {{ font-size:22px; margin:0 0 4px }} p.sub {{ color:var(--muted); margin:0 0 24px }}
 .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:18px; margin-bottom:18px; }}
 label {{ display:block; color:var(--muted); font-size:13px; margin-bottom:4px }} input {{ width:100%; padding:9px 10px; border-radius:8px; border:1px solid var(--line); background:var(--bg); color:var(--fg); font:inherit }}
 .row {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; align-items:end }}
 button {{ padding:9px 14px; border-radius:8px; border:0; background:var(--accent); color:#fff; font:inherit; font-weight:600; cursor:pointer }}
 button.ghost {{ background:transparent; color:var(--bad); border:1px solid var(--line); padding:5px 10px; font-weight:500 }}
 table {{ width:100%; border-collapse:collapse; font-size:14px }} th, td {{ text-align:left; padding:8px 6px; border-bottom:1px solid var(--line); vertical-align:top }}
 th {{ color:var(--muted); font-weight:500 }} code {{ font-size:12.5px; word-break:break-all }} .pill {{ font-size:12px; padding:2px 8px; border-radius:99px; border:1px solid var(--line) }}
 .active {{ color:var(--ok) }} .muted {{ color:var(--muted) }} .bad {{ color:var(--bad) }} a {{ color:var(--accent) }}
 .new {{ display:flex; gap:8px; align-items:center; margin-top:12px }} .new code {{ flex:1; padding:9px; background:var(--bg); border:1px solid var(--line); border-radius:8px }}
 .scroll {{ overflow-x:auto }}
</style></head><body><main>{body}</main></body></html>""", status_code=status)


async def admin_user(request: Request) -> dict:
    token = request.cookies.get("token") or request.headers.get("authorization", "").removeprefix("Bearer ").strip()
    if not token:
        raise HTTPException(401)
    r = await client.get("/api/v1/auths/", headers={"Authorization": f"Bearer {token}"})
    if r.status_code != 200 or r.json().get("role") != "admin":
        raise HTTPException(403)
    user = r.json()
    user["_token"] = token
    return user


async def ensure_webui_signup(token: str) -> str:
    """Keep Open WebUI's own gate open (the gateway is the real gate) and make invitees
    full users on sign-up. Returns a short status string for the admin page."""
    hdr = {"Authorization": f"Bearer {token}"}
    r = await client.get("/api/v1/auths/admin/config", headers=hdr)
    if r.status_code != 200:
        return f"could not read Open WebUI config ({r.status_code})"
    cfg = r.json()
    if cfg.get("ENABLE_SIGNUP") is True and cfg.get("DEFAULT_USER_ROLE") == "user":
        return "ok"
    cfg.update(ENABLE_SIGNUP=True, DEFAULT_USER_ROLE="user")
    w = await client.post("/api/v1/auths/admin/config", headers=hdr, json=cfg)
    return "enabled invite sign-ups in Open WebUI" if w.status_code == 200 else f"could not update Open WebUI config ({w.status_code})"


def forward_headers(request: Request) -> dict:
    return {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}


def passthrough(r: httpx.Response, body: bytes | None = None) -> Response:
    resp = Response(content=r.content if body is None else body, status_code=r.status_code,
                    media_type=r.headers.get("content-type"))
    for k, v in r.headers.multi_items():
        if k.lower() not in HOP_HEADERS and k.lower() != "content-type":
            resp.headers.append(k, v)
    return resp


# ---------------------------------------------------------------- invite links
@app.get("/join/{code}")
async def join(code: str):
    row = get_invite(code)
    status = invite_status(row)
    if status != "active":
        msg = {"unknown": "This invite link isn't valid.", "revoked": "This invite link was revoked.",
               "expired": "This invite link has expired.", "used up": "This invite link has already been used."}[status]
        return page("Invite not valid", f"""<h1>{msg}</h1>
<p class="sub">Ask the person who invited you for a new link.</p>
<p><a href="/auth">Already have an account? Sign in</a></p>""", 410)
    resp = RedirectResponse("/auth", status_code=303)
    resp.set_cookie(COOKIE, SIGNER.dumps(code), max_age=COOKIE_MAX_AGE, httponly=True,
                    secure=True, samesite="lax", path="/")
    return resp


@app.get("/api/config")
async def config(request: Request):
    r = await client.get("/api/config", headers=forward_headers(request))
    if r.status_code != 200 or "json" not in r.headers.get("content-type", ""):
        return passthrough(r)
    data = r.json()
    if isinstance(data.get("features"), dict):
        data["features"]["enable_signup"] = cookie_code(request) is not None
    return passthrough(r, json.dumps(data).encode())


@app.post("/api/v1/auths/signup")
async def signup(request: Request):
    code = cookie_code(request)
    if code is None:
        return JSONResponse({"detail": "Sign-up is invite-only. Open your invite link first."}, status_code=403)
    # Reserve one use atomically before creating the account (two people racing for a
    # single-use link can't both get in); give it back if Open WebUI rejects the sign-up.
    with db() as con:
        cur = con.execute("UPDATE invites SET uses = uses + 1 WHERE code = ? AND revoked = 0 AND uses < max_uses "
                          "AND (expires_at IS NULL OR expires_at >= ?)", (code, int(time.time())))
        if cur.rowcount != 1:
            return JSONResponse({"detail": "This invite link is no longer valid."}, status_code=403)
    body = await request.body()
    r = await client.post("/api/v1/auths/signup", content=body, headers=forward_headers(request))
    with db() as con:
        if r.status_code // 100 == 2:
            try:
                form = json.loads(body)
            except ValueError:
                form = {}
            con.execute("INSERT INTO redemptions VALUES (?, ?, ?, ?)",
                        (code, str(form.get("email", ""))[:200], str(form.get("name", ""))[:200], int(time.time())))
        else:
            con.execute("UPDATE invites SET uses = uses - 1 WHERE code = ? AND uses > 0", (code,))
    resp = passthrough(r)
    if r.status_code // 100 == 2:
        resp.delete_cookie(COOKIE, path="/")
    return resp


# ---------------------------------------------------------------- admin
@app.get("/invites")
async def invites_page(request: Request):
    try:
        user = await admin_user(request)
    except HTTPException as e:
        return page("Invites", """<h1>Admins only</h1><p class="sub">Sign in to the chat as the admin, then open this page again.</p>
<p><a href="/auth?redirect=/invites">Sign in</a></p>""", e.status_code)
    note = await ensure_webui_signup(user["_token"])
    warn = "" if note == "ok" else f'<p class="sub">{html.escape(note)}</p>'
    return page("Invites", f"""
<h1>Invite links</h1>
<p class="sub">Only people who open one of these links can create an account. Signed in as {html.escape(user.get("name", "admin"))}. <a href="/">Back to chat</a></p>{warn}
<div class="card">
  <div class="row">
    <div><label for="note">Who is it for? (optional)</label><input id="note" placeholder="e.g. Alex from class" maxlength="80"></div>
    <div><label for="uses">Number of sign-ups</label><input id="uses" type="number" min="1" max="100" value="1"></div>
    <div><label for="days">Expires after (days)</label><input id="days" type="number" min="1" max="365" value="7"></div>
    <div><button id="create">Create invite link</button></div>
  </div>
  <div id="created"></div>
</div>
<div class="card scroll"><table><thead><tr><th>For</th><th>Status</th><th>Used</th><th>Expires</th><th>Joined</th><th></th></tr></thead>
<tbody id="rows"><tr><td colspan="6" class="muted">Loading…</td></tr></tbody></table></div>
<script>
const H = {{"Content-Type": "application/json", "X-Requested-With": "invites"}};
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}})[c]);
const day = t => t ? new Date(t * 1000).toLocaleDateString() : "never";
async function load() {{
  const r = await fetch("/invites/api/list", {{headers: H}}); const d = await r.json();
  document.getElementById("rows").innerHTML = d.invites.length ? d.invites.map(i => `<tr>
    <td>${{esc(i.note) || '<span class="muted">—</span>'}}<br><code>${{esc(i.url)}}</code></td>
    <td><span class="pill ${{i.status === "active" ? "active" : "muted"}}">${{esc(i.status)}}</span></td>
    <td>${{i.uses}} / ${{i.max_uses}}</td><td>${{day(i.expires_at)}}</td>
    <td>${{i.joined.map(j => esc(j.name || j.email)).join("<br>") || '<span class="muted">—</span>'}}</td>
    <td>${{i.status === "active" ? `<button class="ghost" data-code="${{esc(i.code)}}">Revoke</button>` : ""}}</td></tr>`).join("")
    : '<tr><td colspan="6" class="muted">No invites yet.</td></tr>';
  document.querySelectorAll("button[data-code]").forEach(b => b.onclick = async () => {{
    if (!confirm("Revoke this invite link? People who haven't used it yet won't be able to sign up.")) return;
    await fetch("/invites/api/revoke", {{method: "POST", headers: H, body: JSON.stringify({{code: b.dataset.code}})}}); load(); }});
}}
document.getElementById("create").onclick = async () => {{
  const body = {{note: document.getElementById("note").value, max_uses: +document.getElementById("uses").value,
                days: +document.getElementById("days").value}};
  const r = await fetch("/invites/api/create", {{method: "POST", headers: H, body: JSON.stringify(body)}});
  const d = await r.json(); if (!r.ok) {{ alert(d.detail || "Could not create invite"); return; }}
  document.getElementById("created").innerHTML = `<div class="new"><code id="link">${{esc(d.url)}}</code><button id="copy">Copy</button></div>`;
  document.getElementById("copy").onclick = () => navigator.clipboard.writeText(d.url).then(() => document.getElementById("copy").textContent = "Copied");
  document.getElementById("note").value = ""; load();
}};
load();
</script>""")


def require_xhr(request: Request) -> None:
    if request.headers.get("x-requested-with") != "invites":  # blocks cross-site form posts
        raise HTTPException(400, "missing header")


@app.get("/invites/api/list")
async def api_list(request: Request):
    await admin_user(request)
    require_xhr(request)
    with db() as con:
        invites = [dict(r) for r in con.execute("SELECT * FROM invites ORDER BY created_at DESC LIMIT 500")]
        joined: dict[str, list] = {}
        for r in con.execute("SELECT code, email, name, used_at FROM redemptions ORDER BY used_at"):
            joined.setdefault(r["code"], []).append({"email": r["email"], "name": r["name"], "used_at": r["used_at"]})
    for i in invites:
        i["status"] = invite_status(i)  # works on dicts too (same keys)
        i["url"] = f"{PUBLIC_URL}/join/{i['code']}"
        i["joined"] = joined.get(i["code"], [])
    return {"invites": invites}


@app.post("/invites/api/create")
async def api_create(request: Request):
    user = await admin_user(request)
    require_xhr(request)
    body = await request.json()
    max_uses = int(body.get("max_uses") or 1)
    days = int(body.get("days") or 7)
    if not (1 <= max_uses <= 100 and 1 <= days <= 365):
        raise HTTPException(400, "uses must be 1-100 and days 1-365")
    code = secrets.token_urlsafe(16)
    now = int(time.time())
    with db() as con:
        con.execute("INSERT INTO invites (code, note, created_by, created_at, expires_at, max_uses) VALUES (?, ?, ?, ?, ?, ?)",
                    (code, str(body.get("note", ""))[:80], user.get("email", ""), now, now + days * 86400, max_uses))
    return {"code": code, "url": f"{PUBLIC_URL}/join/{code}"}


@app.post("/invites/api/revoke")
async def api_revoke(request: Request):
    await admin_user(request)
    require_xhr(request)
    code = str((await request.json()).get("code", ""))
    with db() as con:
        con.execute("UPDATE invites SET revoked = 1 WHERE code = ?", (code,))
    return {"ok": True}


@app.get("/invites/health")
async def health():
    return {"ok": True}
