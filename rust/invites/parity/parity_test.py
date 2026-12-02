#!/usr/bin/env python3
"""Parity test: Python invite gateway (services/invite_gateway/app.py) vs the Rust port (llm-invites).

Run with envs/gateway/bin/python (needs httpx):

    envs/gateway/bin/python rust/invites/parity/parity_test.py [--workdir DIR] [--keep]

It never touches production: it copies webui-data/invites.db (read-only open) into two scratch
roots, adds test invites, starts a mock Open WebUI (mock_webui.py), the Python app (uvicorn
--proxy-headers, like scripts/invites.sh) on 127.0.0.1:28090 and the Rust binary on
127.0.0.1:18090, sends the same request set to both and diffs status, headers, bodies, the
requests each one sent upstream, and the final database contents. It also proves cookie/token
compatibility both ways (Python-issued cookies accepted by Rust and vice versa, verified with the
real itsdangerous). Exit status 0 = no unexpected differences.
"""
from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WEBUI_PY = ROOT / "envs" / "webui" / "bin" / "python"
RUST_BIN = ROOT / "rust" / "target" / "release" / "llm-invites"
APP_PY = ROOT / "services" / "invite_gateway" / "app.py"
PROD_DB = ROOT / "webui-data" / "invites.db"
SECRET = "parity-secret-ключ"
PUBLIC = "https://parity.example.ts.net"
JAR_TOKEN = "token=jwt-new-user"  # cookie the mock sets on sign-up (see the httpx-cookie-jar deviation)

T0 = int(time.time())
RESULTS: list[tuple[str, bool, list[str]]] = []
EXPECTED: list[tuple[str, str]] = []


def port_free(p: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", p)) != 0


def pick_port(*cands: int) -> int:
    for p in cands:
        if port_free(p):
            return p
    raise SystemExit(f"no free port among {cands}")


def sign(value, ts: int, secret: str = SECRET) -> str:
    return subprocess.check_output([str(WEBUI_PY), str(HERE / "sign_helper.py"), "sign", secret, json.dumps(value), str(ts)],
                                   text=True).strip()


def verify(token: str) -> dict:
    return json.loads(subprocess.check_output([str(WEBUI_PY), str(HERE / "sign_helper.py"), "verify", SECRET, token], text=True))


# ------------------------------------------------------------------ setup

def seed_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dst = sqlite3.connect(path)
    if PROD_DB.exists():
        src = sqlite3.connect(f"file:{PROD_DB}?mode=ro", uri=True)
        src.backup(dst)
        src.close()
    dst.executescript("""
        CREATE TABLE IF NOT EXISTS invites (
            code TEXT PRIMARY KEY, note TEXT, created_by TEXT, created_at INTEGER,
            expires_at INTEGER, max_uses INTEGER, uses INTEGER DEFAULT 0, revoked INTEGER DEFAULT 0);
        CREATE TABLE IF NOT EXISTS redemptions (code TEXT, email TEXT, name TEXT, used_at INTEGER);""")
    now = T0
    rows = [
        ("p-active", "Active <one> & 'two'", now + 86400, 5, 0, 0),
        ("p-revoked", "revoked", now + 86400, 5, 0, 1),
        ("p-expired", "expired", now - 10, 5, 0, 0),
        ("p-usedup", "used up", now + 86400, 1, 1, 0),
        ("p-signup1", "single use", now + 86400, 1, 0, 0),
        ("p-multi", "multi", now + 86400, 50, 0, 0),
        ("p-revtarget", "to revoke", now + 86400, 3, 0, 0),
        ("p-noexpiry", None, None, 2, 0, 0),
        ("p-unicode-é", "ünï ✓ <b>", now + 86400, 2, 0, 0),
        ("p space", "space", now + 86400, 2, 0, 0),
        ("p-" + "z" * 60, "long code", now + 86400, 2, 0, 0),
    ]
    for code, note, exp, mx, uses, rev in rows:
        dst.execute("INSERT INTO invites VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (code, note, "seed@example.com", now - 100, exp, mx, uses, rev))
    dst.execute("INSERT INTO redemptions VALUES (?, ?, ?, ?)", ("p-usedup", "old@example.com", "Old <User>", now - 50))
    dst.commit()
    dst.close()


class Procs:
    def __init__(self):
        self.p: dict[str, subprocess.Popen] = {}

    def start(self, name, cmd, cwd, env, log: Path):
        self.p[name] = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=open(log, "wb"), stderr=subprocess.STDOUT)

    def stop(self):
        for p in self.p.values():
            if p.poll() is None:
                p.terminate()
        for p in self.p.values():
            try:
                p.wait(10)
            except subprocess.TimeoutExpired:
                p.kill()


def wait_up(url: str, proc: subprocess.Popen, log: Path):
    for _ in range(150):
        if proc.poll() is not None:
            raise SystemExit(f"{url} died:\n{log.read_text()[-3000:]}")
        try:
            httpx.get(url, timeout=1)
            return
        except httpx.HTTPError:
            time.sleep(0.1)
    raise SystemExit(f"{url} did not come up")


def rss_kb(pid: int) -> tuple[int, int]:
    vals = {}
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        k, _, v = line.partition(":")
        if k in ("VmRSS", "VmHWM"):
            vals[k] = int(v.split()[0])
    return vals["VmRSS"], vals["VmHWM"]


# ------------------------------------------------------------------ comparison

class Side:
    def __init__(self, name: str, port: int):
        self.name, self.port, self.base = name, port, f"http://127.0.0.1:{port}"


def fetch_log(mock: str) -> list[dict]:
    return httpx.get(f"{mock}/__log", timeout=10).json()


def norm_upstream(log: list[dict], case: str, side: str) -> list[dict]:
    out = []
    for rec in log:
        h = dict(rec["headers"])
        h.pop("connection", None)
        ua = h.get("user-agent", [""])[0]
        if ua == "python-httpx/0.28.1" or ua.startswith("llm-invites/"):  # each gateway's own client UA
            h["user-agent"] = ["<gateway's own user-agent>"]
        out.append({**rec, "headers": h})
    return out


def norm_headers(resp: httpx.Response, side: Side, tokens: list[str]) -> list[tuple[str, str]]:
    items = []
    for k, v in resp.headers.multi_items():
        k = k.lower()
        if k == "date" or (k == "server" and v == "uvicorn"):
            continue
        if k == "set-cookie":
            m = re.match(r"llm_invite=([^;]+);", v)
            if m and m.group(1) != '""':
                tokens.append(m.group(1))
                v = v.replace(m.group(1), "<TOKEN>")
            m = re.search(r"expires=([^;]+);", v)
            if m:
                age = abs(time.time() - calendar.timegm(time.strptime(m.group(1), "%a, %d %b %Y %H:%M:%S GMT")))
                v = v.replace(m.group(1), "<NOW>" if age < 15 else f"<NOT NOW: {m.group(1)}>")
        if k == "location":
            v = v.replace(f":{side.port}", ":<PORT>")
        items.append((k, v))
    return sorted(items)


def send(side: Side, method: str, path: str, headers=None, body: bytes | None = None) -> httpx.Response:
    with httpx.Client(timeout=30, trust_env=False) as c:
        req = c.build_request(method, side.base + path, headers=headers, content=body)
        return c.send(req)


def case(name: str, method: str, path: str, headers=None, body=None, norm_body=None, expect=None,
         jar_ok: bool = False):
    """Send one request to both servers and diff everything observable."""
    diffs: list[str] = []
    got = {}
    for side in SIDES:
        fetch_log(MOCK)
        r = send(side, method, path, headers, body)
        log = norm_upstream(fetch_log(MOCK), name, side.name)
        tokens: list[str] = []
        hdrs = norm_headers(r, side, tokens)
        content = r.content
        if norm_body:
            content = norm_body(content)
        got[side.name] = (r.status_code, hdrs, content, log, tokens)
    (ps, ph, pb, pl, pt), (rs, rh, rb, rl, rt) = got["python"], got["rust"]
    if ps != rs:
        diffs.append(f"status python={ps} rust={rs}")
    if expect is not None and ps != expect:
        diffs.append(f"python status {ps} != expected {expect}")
    if ph != rh:
        diffs.append(f"headers:\n    python={ph}\n    rust  ={rh}")
    if pb != rb:
        diffs.append(f"body:\n    python={pb[:600]!r}\n    rust  ={rb[:600]!r}")
    if len(pt) != len(rt):
        diffs.append(f"cookie tokens python={pt} rust={rt}")
    for a, b in zip(pt, rt):
        va, vb = verify(a), verify(b)  # real itsdangerous checks both (Rust-issued included)
        if not (va["ok"] and vb["ok"] and va["value"] == vb["value"]):
            diffs.append(f"cookie tokens don't verify the same: python={va} rust={vb}")
    # upstream requests
    # Deliberate deviation: the Python service's shared httpx.AsyncClient keeps a cookie jar fed by
    # every upstream Set-Cookie (e.g. Open WebUI's session `token` after a sign-up) and adds it to
    # upstream requests that carry no Cookie header of their own. The Rust port keeps no jar.
    client_sent_cookie = any(k.lower() == "cookie" for k, _ in (headers.items() if isinstance(headers, dict) else headers or []))
    for pr, rr in zip(pl, rl):
        pc, rc = pr["headers"].get("cookie"), rr["headers"].get("cookie")
        own = pr["path"].startswith("/api/v1/auths/") and pr["path"] != "/api/v1/auths/signup"
        if pc and rc is None and (own or not client_sent_cookie):
            EXPECTED.append((name, f"python added jar cookie {pc} to {pr['method']} {pr['path']}"))
            pr["headers"].pop("cookie")
    if pl != rl:
        diffs.append(f"upstream requests:\n    python={json.dumps(pl, ensure_ascii=False)[:1500]}\n    rust  ={json.dumps(rl, ensure_ascii=False)[:1500]}")
    RESULTS.append((name, not diffs, diffs))
    print(("ok   " if not diffs else "DIFF ") + f"{name}  [{ps}]")
    for d in diffs:
        print("     " + d)
    return got


def mask_codes(b: bytes) -> bytes:
    try:
        d = json.loads(b)
    except ValueError:
        return b
    if isinstance(d, dict) and "code" in d and "url" in d:
        assert re.fullmatch(r"[A-Za-z0-9_-]{22}", d["code"]), d
        assert d["url"] == f"{PUBLIC}/join/{d['code']}", d
        d["code"], d["url"] = "<CODE>", "<URL>"
    return json.dumps(d).encode()


def mask_created(b: bytes) -> bytes:
    """Invites created during the run get random codes and slightly different times."""
    try:
        d = json.loads(b)
    except ValueError:
        return b
    seed, created = [], []
    for i in d.get("invites", []):
        if i["created_at"] >= T0 and i["created_by"] != "seed@example.com":
            assert i["expires_at"] - i["created_at"] in (86400 * n for n in range(1, 366))
            i.update(code="<CODE>", url="<URL>", created_at="<T>", expires_at=f"<T+{(i['expires_at'] - i['created_at']) // 86400}d>")
            created.append(i)
        else:
            seed.append(i)
    created.sort(key=lambda i: json.dumps(i, sort_keys=True))
    return json.dumps({"invites": seed, "created": created}, ensure_ascii=False).encode()


def dump_db(path: Path) -> dict:
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    inv = [list(r) for r in con.execute("SELECT * FROM invites ORDER BY code")]
    red = [list(r) for r in con.execute("SELECT code, email, name, used_at FROM redemptions ORDER BY rowid")]
    con.close()
    for r in inv:
        if r[3] >= T0 and r[2] != "seed@example.com":
            r[0], r[3], r[4] = "<CODE>", "<T>", r[4] - r[3] if r[4] else r[4]
    inv.sort(key=json.dumps)
    for r in red:
        r[3] = "<T>" if r[3] >= T0 else r[3]
    return {"invites": inv, "redemptions": red}


# ------------------------------------------------------------------ the request set

def run_cases():
    XHR = {"x-requested-with": "invites"}
    adm = lambda tok="admin-token": {"cookie": f"token={tok}"}
    now = int(time.time())
    tok_active = sign("p-active", now)
    tok_multi = sign("p-multi", now)
    tok_signup1 = sign("p-signup1", now)

    # --- routing, 404/405, trailing-slash redirects, proxy headers
    case("health", "GET", "/invites/health", expect=200)
    case("health HEAD -> 405", "HEAD", "/invites/health", expect=405)
    case("health POST -> 405", "POST", "/invites/health", expect=405)
    case("signup GET -> 405", "GET", "/api/v1/auths/signup", expect=405)
    case("config POST -> 405", "POST", "/api/config", expect=405)
    case("join POST -> 405", "POST", "/join/p-active", expect=405)
    case("OPTIONS invites -> 405", "OPTIONS", "/invites", expect=405)
    case("root -> 404", "GET", "/", expect=404)
    case("unknown -> 404", "GET", "/nope", expect=404)
    case("/join/ -> 404", "GET", "/join/", expect=404)
    case("/join// -> 404", "GET", "/join//", expect=404)
    case("/join/a/b -> 404", "GET", "/join/a/b", expect=404)
    case("/invites/ -> 307", "GET", "/invites/", headers={"host": "pop-os.example.ts.net"}, expect=307)
    case("/invites/ via funnel (X-Forwarded-Proto)", "GET", "/invites/?x=1&y=a%20b",
         headers={"host": "pop-os.example.ts.net", "x-forwarded-proto": "https", "x-forwarded-for": "100.64.0.1"}, expect=307)
    case("redirect: last X-Forwarded-Proto wins", "GET", "/invites/health/",
         headers=[("host", "h.example"), ("x-forwarded-proto", "https"), ("x-forwarded-proto", "http")], expect=307)
    case("redirect: bogus X-Forwarded-Proto", "GET", "/invites/health/", headers={"host": "h.example", "x-forwarded-proto": "ftp"}, expect=307)
    case("redirect: invalid Host falls back to server addr", "GET", "/invites/health/", headers={"host": "bad host"}, expect=307)
    case("redirect: invalid port falls back", "GET", "/invites/health/", headers={"host": "h.example:99999"}, expect=307)
    case("redirect: IPv6 host", "GET", "/invites/health/", headers={"host": "[::1]:8090"}, expect=307)
    case("redirect: many trailing slashes", "GET", "/invites/api/list///", headers={"host": "h.example"}, expect=307)
    case("redirect: join code + slash, quoted path", "GET", "/join/a%20b%3F%23%5C%C3%A9/?q=%22x%22", headers={"host": "h.example"}, expect=307)
    case("redirect: POST route without slash", "POST", "/api/v1/auths/signup/", headers={"host": "h.example"}, expect=307)
    case("decoded path %2F matches", "GET", "/invites%2Fhealth", expect=200)
    case("trailing %0A matches ($ quirk)", "GET", "/invites/health%0A", expect=200)
    case("lowercase hex escapes", "GET", "/invites%2fhealth", expect=200)

    # --- /join
    for code in ["p-active", "p-noexpiry", "p-unicode-%C3%A9", "p%20space", "p-" + "z" * 60]:
        case(f"join active {code[:20]}", "GET", f"/join/{code}", expect=303)
    for code in ["p-revoked", "p-expired", "p-usedup", "nope", "a%20b", "%C3%A9%FF", "x%0A"]:
        case(f"join {code}", "GET", f"/join/{code}", expect=410)

    # --- /api/config (cookie decides enable_signup)
    for mode in ["", "gzip", "deflate", "rawdeflate", "br", "zstd", "gzip-br", "unknown-enc", "nofeatures",
                 "features-list", "html", "500", "multi-cookie", "text-nocharset", "nocontenttype", "redirect",
                 "utf8header", "204", "jsonish", "dupkeys", "notjsonct"]:
        case(f"config x-mock={mode or 'default'}", "GET", "/api/config?ignored=1", headers={"x-mock": mode} if mode else None)
    for mode in ["list", "badjson"]:
        case(f"config x-mock={mode} -> 500", "GET", "/api/config", headers={"x-mock": mode}, expect=500)
    case("config with invite cookie", "GET", "/api/config", headers={"cookie": f"llm_invite={tok_active}"})
    case("config with invite cookie (gzip)", "GET", "/api/config", headers={"cookie": f"llm_invite={tok_active}", "x-mock": "gzip"})
    case("config cookie quoted", "GET", "/api/config", headers={"cookie": f'other=1; llm_invite="{tok_active}"'})
    case("config two Cookie headers, last wins (valid)", "GET", "/api/config",
         headers=[("cookie", "llm_invite=garbage"), ("cookie", f"llm_invite={tok_active}")])
    case("config two Cookie headers, last wins (garbage)", "GET", "/api/config",
         headers=[("cookie", f"llm_invite={tok_active}"), ("cookie", "llm_invite=garbage")])
    case("config expired cookie", "GET", "/api/config", headers={"cookie": f"llm_invite={sign('p-active', now - 4000)}"})
    case("config cookie age 3590 (still valid)", "GET", "/api/config", headers={"cookie": f"llm_invite={sign('p-active', now - 3590)}"})
    case("config future cookie", "GET", "/api/config", headers={"cookie": f"llm_invite={sign('p-active', now + 100)}"})
    case("config wrong-secret cookie", "GET", "/api/config", headers={"cookie": f"llm_invite={sign('p-active', now, 'other')}"})
    case("config tampered cookie", "GET", "/api/config", headers={"cookie": f"llm_invite=x{tok_active}"})
    case("config cookie for revoked invite", "GET", "/api/config", headers={"cookie": f"llm_invite={sign('p-revoked', now)}"})
    case("config cookie for unknown code", "GET", "/api/config", headers={"cookie": f"llm_invite={sign('nope', now)}"})
    case("config cookie with int payload", "GET", "/api/config", headers={"cookie": f"llm_invite={sign(5, now)}"})
    case("config cookie with list payload -> 500", "GET", "/api/config", headers={"cookie": f"llm_invite={sign([1], now)}"}, expect=500)
    case("config cookie for long code (compressed token)", "GET", "/api/config",
         headers={"cookie": f"llm_invite={sign('p-' + 'z' * 60, now)}"})
    case("config forwards client headers (dup -> last)", "GET", "/api/config",
         headers=[("x-forwarded-for", "1.2.3.4"), ("x-custom", "a"), ("x-custom", "b"), ("accept-encoding", "identity"),
                  ("user-agent", "Mozilla/5.0 test"), ("te", "trailers"), ("upgrade", "h2c")])
    case("config non-ASCII request header -> 500", "GET", "/api/config", headers=[("x-latin", "caf\xe9".encode("latin-1"))], expect=500)

    # --- admin page
    case("invites page no token", "GET", "/invites", expect=401)
    case("invites page user", "GET", "/invites", headers=adm("user-token"), expect=403)
    case("invites page pending", "GET", "/invites", headers=adm("pending-token"), expect=403)
    case("invites page bad token", "GET", "/invites", headers=adm("expired"), expect=403)
    case("invites page admin (cookie)", "GET", "/invites", headers=adm(), expect=200)
    case("invites page admin (bearer)", "GET", "/invites", headers={"authorization": "Bearer  admin-token"}, expect=200)
    case("invites page empty token cookie -> bearer", "GET", "/invites", headers={"cookie": "token=", "authorization": "Bearer admin-token"}, expect=200)
    case("invites page bearer without prefix", "GET", "/invites", headers={"authorization": "admin-token"}, expect=200)
    case("invites page gzip admin", "GET", "/invites", headers=adm("gzip-admin"), expect=200)
    case("invites page enables signup", "GET", "/invites", headers=adm("admin-cfgoff"), expect=200)
    case("invites page cfg truthy-not-True", "GET", "/invites", headers=adm("admin-cfgtruthy"), expect=200)
    case("invites page cfg read fails", "GET", "/invites", headers=adm("admin-cfgfail"), expect=200)
    case("invites page cfg write fails", "GET", "/invites", headers=adm("admin-postfail"), expect=200)
    case("invites page no name", "GET", "/invites", headers=adm("admin-noname"), expect=200)
    case("invites page int name -> 500", "GET", "/invites", headers=adm("admin-intname"), expect=500)
    case("invites page non-JSON auth -> 500", "GET", "/invites", headers=adm("nonjson"), expect=500)
    case("invites page list auth -> 500", "GET", "/invites", headers=adm("list"), expect=500)

    # --- admin API
    case("list no token", "GET", "/invites/api/list", headers=XHR, expect=401)
    case("list user", "GET", "/invites/api/list", headers={**adm("user-token"), **XHR}, expect=403)
    case("list missing XHR", "GET", "/invites/api/list", headers=adm(), expect=400)
    case("list wrong XHR", "GET", "/invites/api/list", headers={**adm(), "x-requested-with": "XMLHttpRequest"}, expect=400)
    case("list", "GET", "/invites/api/list", headers={**adm(), **XHR}, expect=200)

    J = {**adm(), **XHR, "content-type": "application/json"}
    case("create no token", "POST", "/invites/api/create", headers=XHR, body=b"{}", expect=401)
    case("create user", "POST", "/invites/api/create", headers={**adm("user-token"), **XHR}, body=b"{}", expect=403)
    case("create missing XHR", "POST", "/invites/api/create", headers=adm(), body=b"{}", expect=400)
    for label, body, st in [
        ("defaults", b"{}", 200),
        ("note+uses+days", b'{"note": "parity-created A", "max_uses": 2, "days": 3}', 200),
        ("string uses, float days", b'{"note": "parity-created B", "max_uses": "5", "days": 2.7}', 200),
        ("zero uses -> default", b'{"note": null, "max_uses": 0, "days": 0}', 200),
        ("underscore int", b'{"note": "parity-created C", "max_uses": " 1_0 ", "days": true}', 200),
        ("long note truncated", ('{"note": "' + "N" * 120 + 'é", "max_uses": 100, "days": 365}').encode(), 200),
        ("note list", b'{"note": ["a", 1, null], "max_uses": 1}', 200),
        ("uses 101", b'{"max_uses": 101}', 400),
        ("days 366", b'{"days": 366}', 400),
        ("days -1", b'{"days": -1}', 400),
        ("uses 1e300", b'{"max_uses": 1e300}', 400),
        ("uses huge string", b'{"max_uses": "' + b"9" * 60 + b'"}', 400),
        ("uses 'abc' -> 500", b'{"max_uses": "abc"}', 500),
        ("uses '1.5' -> 500", b'{"max_uses": "1.5"}', 500),
        ("uses list -> 500", b'{"max_uses": [1]}', 500),
        ("body list -> 500", b"[]", 500),
        ("body invalid -> 500", b"nonsense", 500),
        ("body empty -> 500", b"", 500),
    ]:
        case(f"create {label}", "POST", "/invites/api/create", headers=J, body=body, norm_body=mask_codes, expect=st)
    case("create by admin with int email", "POST", "/invites/api/create", headers={**adm("admin-noname"), **XHR},
         body=b'{"note": "parity-created D"}', norm_body=mask_codes, expect=200)
    case("create by admin with list email -> 500", "POST", "/invites/api/create", headers={**adm("admin-listemail"), **XHR},
         body=b'{"note": "parity-created E"}', expect=500)

    case("revoke no token", "POST", "/invites/api/revoke", headers=XHR, body=b'{"code": "p-revtarget"}', expect=401)
    case("revoke missing XHR", "POST", "/invites/api/revoke", headers=adm(), body=b'{"code": "p-revtarget"}', expect=400)
    case("revoke", "POST", "/invites/api/revoke", headers=J, body=b'{"code": "p-revtarget"}', expect=200)
    case("join revoked target", "GET", "/join/p-revtarget", expect=410)
    case("revoke unknown", "POST", "/invites/api/revoke", headers=J, body=b'{"code": "does-not-exist"}', expect=200)
    case("revoke missing code", "POST", "/invites/api/revoke", headers=J, body=b"{}", expect=200)
    case("revoke int code", "POST", "/invites/api/revoke", headers=J, body=b'{"code": 5}', expect=200)
    case("revoke list body -> 500", "POST", "/invites/api/revoke", headers=J, body=b"[1]", expect=500)
    case("list after create/revoke", "GET", "/invites/api/list", headers={**adm(), **XHR}, norm_body=mask_created, expect=200)

    # --- sign-up
    S = {"content-type": "application/json"}
    ck = lambda t: {**S, "cookie": f"llm_invite={t}"}
    form = lambda email, name="New": json.dumps({"name": name, "email": email, "password": "Secr3t!pass", "profile_image_url": "/user.png"}).encode()
    case("signup without invite", "POST", "/api/v1/auths/signup", headers=S, body=form("a@example.com"), expect=403)
    case("signup garbage cookie", "POST", "/api/v1/auths/signup", headers=ck("garbage"), body=form("a@example.com"), expect=403)
    case("signup expired cookie", "POST", "/api/v1/auths/signup", headers=ck(sign("p-multi", now - 4000)), body=form("a@example.com"), expect=403)
    case("signup used-up invite", "POST", "/api/v1/auths/signup", headers=ck(sign("p-usedup", now)), body=form("a@example.com"), expect=403)
    case("signup revoked invite", "POST", "/api/v1/auths/signup", headers=ck(sign("p-revoked", now)), body=form("a@example.com"), expect=403)
    case("signup upstream rejects (email taken)", "POST", "/api/v1/auths/signup", headers=ck(tok_multi), body=form("taken@example.com"), expect=400)
    case("signup upstream 500", "POST", "/api/v1/auths/signup", headers=ck(tok_multi), body=form("boom@example.com"), expect=500)
    case("signup ok, non-JSON body", "POST", "/api/v1/auths/signup", headers=ck(tok_multi), body=b"not json", expect=200, jar_ok=True)
    case("signup ok, empty body", "POST", "/api/v1/auths/signup", headers=ck(tok_multi), body=b"", expect=200, jar_ok=True)
    case("signup ok, odd field types", "POST", "/api/v1/auths/signup", headers=ck(tok_multi),
         body=b'{"email": 123, "name": null, "x": [1]}', expect=200, jar_ok=True)
    case("signup ok, long name truncated", "POST", "/api/v1/auths/signup", headers=ck(tok_multi),
         body=form("long@example.com", "L" * 250 + "é"), expect=200, jar_ok=True)
    case("signup ok, gzip upstream", "POST", "/api/v1/auths/signup", headers={**ck(tok_multi), "x-mock": "gzip"},
         body=form("gz@example.com", "Gz"), expect=200, jar_ok=True)
    case("signup ok, JSON list body -> 500", "POST", "/api/v1/auths/signup", headers=ck(tok_multi), body=b"[1, 2]", expect=500, jar_ok=True)
    case("signup ok, single-use invite", "POST", "/api/v1/auths/signup", headers=ck(tok_signup1), body=form("one@example.com", "One"),
         expect=200, jar_ok=True)
    case("signup again on used-up link", "POST", "/api/v1/auths/signup", headers=ck(tok_signup1), body=form("two@example.com"), expect=403)
    case("join the used-up link", "GET", "/join/p-signup1", expect=410)

    # after a successful sign-up the Python service's shared httpx client holds Open WebUI's
    # `token` cookie and sends it upstream on requests that carry no Cookie header
    case("config without cookies after a sign-up (jar)", "GET", "/api/config", jar_ok=True)
    case("admin bearer check after a sign-up (jar)", "GET", "/invites/api/list",
         headers={"authorization": "Bearer admin-token", **XHR}, norm_body=mask_created, jar_ok=True)
    case("list after sign-ups", "GET", "/invites/api/list", headers={**adm(), **XHR}, norm_body=mask_created, expect=200)


def cross_checks():
    """Cookies issued by one implementation are accepted by the other (and by itsdangerous)."""
    names = []
    for code in ["p-active", "p-" + "z" * 60, "p-unicode-%C3%A9"]:
        issued = {}
        for side in SIDES:
            r = send(side, "GET", f"/join/{code}")
            m = re.match(r"llm_invite=([^;]+);", r.headers.get("set-cookie", ""))
            issued[side.name] = m.group(1) if m else None
        for issuer, other in (("python", SIDES[1]), ("rust", SIDES[0])):
            tok = issued[issuer]
            v = verify(tok) if tok else {"ok": False}
            cfg = send(other, "GET", "/api/config", headers={"cookie": f"llm_invite={tok}"}).json()
            ok = v["ok"] and cfg["features"]["enable_signup"] is True
            label = f"cross: {issuer}-issued cookie for {code[:12]} ({'compressed' if tok and tok.startswith('.') else 'plain'}) accepted by itsdangerous + {other.name}"
            RESULTS.append((label, ok, [] if ok else [f"token={tok} verify={v} enable_signup={cfg['features'].get('enable_signup')}"]))
            print(("ok   " if ok else "DIFF ") + label)
            names.append(label)


def main():
    global SIDES, MOCK
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", type=Path, default=None)
    ap.add_argument("--keep", action="store_true", help="leave the servers running")
    args = ap.parse_args()
    work = args.workdir or Path(tempfile.mkdtemp(prefix="invites-parity-"))
    if work.exists():
        shutil.rmtree(work)
    (work / "py").mkdir(parents=True)
    shutil.copy2(APP_PY, work / "py" / "app.py")
    app_sha = hashlib.sha256(APP_PY.read_bytes()).hexdigest()
    seed_db(work / "pyroot" / "webui-data" / "invites.db")
    seed_db(work / "rsroot" / "webui-data" / "invites.db")

    mock_port = pick_port(19080, 19090, 19180, 19280)
    py_port, rs_port = pick_port(28090, 28091), pick_port(18090, 18091)
    MOCK = f"http://127.0.0.1:{mock_port}"
    base_env = {k: v for k, v in os.environ.items() if not k.startswith(("LISTEN_", "HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "FORWARDED_ALLOW_IPS"))}
    base_env.update(WEBUI_SECRET_KEY=SECRET, OPENWEBUI_URL=MOCK, PUBLIC_URL=PUBLIC + "/")
    procs = Procs()
    try:
        procs.start("mock", [str(WEBUI_PY), str(HERE / "mock_webui.py"), str(mock_port)], HERE, base_env, work / "mock.log")
        procs.start("python", [str(WEBUI_PY), "-m", "uvicorn", "app:app", "--host", "127.0.0.1", "--port", str(py_port),
                               "--proxy-headers", "--no-access-log"], work / "py",
                    {**base_env, "LLM_ROOT": str(work / "pyroot")}, work / "python.log")
        procs.start("rust", [str(RUST_BIN)], work, {**base_env, "LLM_ROOT": str(work / "rsroot"), "BIND_ADDR": f"127.0.0.1:{rs_port}",
                                                    "RUST_LOG": "info"}, work / "rust.log")
        wait_up(f"{MOCK}/__log", procs.p["mock"], work / "mock.log")
        SIDES = [Side("python", py_port), Side("rust", rs_port)]
        wait_up(f"{SIDES[0].base}/invites/health", procs.p["python"], work / "python.log")
        wait_up(f"{SIDES[1].base}/invites/health", procs.p["rust"], work / "rust.log")
        print(f"app.py sha256 {app_sha}\nworkdir {work}\nmock :{mock_port}  python :{py_port}  rust :{rs_port}\n")

        run_cases()
        cross_checks()

        pdb, rdb = dump_db(work / "pyroot" / "webui-data" / "invites.db"), dump_db(work / "rsroot" / "webui-data" / "invites.db")
        ok = pdb == rdb
        RESULTS.append(("final database contents", ok, [] if ok else [f"python={pdb}\nrust={rdb}"]))
        print(("ok   " if ok else "DIFF ") + "final database contents (invites + redemptions)")
        if not ok:
            print(json.dumps(pdb, ensure_ascii=False, indent=1)[:4000], "\n---\n", json.dumps(rdb, ensure_ascii=False, indent=1)[:4000])

        # memory after the full run
        for name in ("python", "rust"):
            rss, hwm = rss_kb(procs.p[name].pid)
            print(f"RSS {name}: {rss / 1024:.1f} MiB (peak {hwm / 1024:.1f} MiB)")
        print(f"\nExpected deviation (Python's httpx cookie jar re-sends upstream Set-Cookies), seen in {len({n for n, _ in EXPECTED})} cases:")
        seen: dict[str, int] = {}
        for _, what in EXPECTED:
            seen[what] = seen.get(what, 0) + 1
        for what, n in seen.items():
            print(f"  - {what}  (x{n})")
        bad = [r for r in RESULTS if not r[1]]
        print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} checks identical, {len(bad)} unexpected differences")
        if args.keep:
            print("--keep: servers left running; kill them yourself:", {k: p.pid for k, p in procs.p.items()})
            procs.p.clear()
        return 1 if bad else 0
    finally:
        procs.stop()


if __name__ == "__main__":
    sys.exit(main())
