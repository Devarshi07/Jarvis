"""End-to-end check of the named API key service (services/api_keys) without printing any key.

    envs/gateway/bin/python scripts/keys_check.py [--email ADMIN_EMAIL] [--base http://127.0.0.1:8002]

Creates throwaway keys for the given user (default: the first admin), exercises the API through the
key service -> gateway -> vLLM path, then revokes/deletes everything it created.
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(os.environ.get("LLM_ROOT", Path.home() / "llm-inference"))
sys.path.insert(0, str(ROOT / "services" / "api_keys"))
import store  # noqa: E402

fails = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global fails
    fails += not ok
    print(f"  {'\033[32mPASS' if ok else '\033[31mFAIL'}\033[0m {name}{'' if ok else '  -> ' + detail}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--email")
    p.add_argument("--base", default="http://127.0.0.1:8002")
    p.add_argument("--model", default="qwen3.5-9b")
    a = p.parse_args()
    if a.email:
        user = store.webui_user_by_email(a.email)
    else:
        con = sqlite3.connect(f"file:{store.WEBUI_DB}?mode=ro", uri=True)
        r = con.execute("SELECT id, email FROM \"user\" WHERE role='admin' ORDER BY created_at LIMIT 1").fetchone()
        user = {"id": r[0], "email": r[1]} if r else None
    if not user:
        sys.exit("user not found")
    c = httpx.Client(base_url=a.base, timeout=300)
    tag = f"keys-check-{int(time.time())}"
    created: list[str] = []
    print(f"Named API key check against {a.base}")

    key, row = store.create(user["id"], tag, "7"); created.append(row["id"])
    H = {"Authorization": f"Bearer {key}"}
    raw = sqlite3.connect(store.DB_PATH).execute("SELECT * FROM keys WHERE id=?", (row["id"],)).fetchone()
    check("key stored only as a hash", key not in json.dumps(raw) and key.split("_")[2] not in json.dumps(raw))
    check("key shows up named in the list", any(k["id"] == row["id"] and k["name"] == tag for k in store.list_keys(user["id"])))
    try:
        store.create(user["id"], tag, "7"); check("duplicate active name refused", False, "was accepted")
    except store.KeyError_:
        check("duplicate active name refused", True)

    for label, hdr in [("missing key", {}), ("malformed key", {"Authorization": "Bearer sk-123"}),
                       ("right id, wrong secret", {"Authorization": f"Bearer llm_{row['id']}_{'A' * 43}"})]:
        r = c.get("/v1/models", headers=hdr)
        check(f"{label} -> 401", r.status_code == 401, f"{r.status_code} {r.text[:120]}")

    r = c.get("/v1/models", headers=H)
    check("GET /v1/models with key", r.status_code == 200 and "data" in r.json(), f"{r.status_code} {r.text[:200]}")
    r = c.get("/v1/models", headers={"x-api-key": key})
    check("x-api-key header also accepted", r.status_code == 200, str(r.status_code))
    r = c.post("/v1/embeddings", headers=H, json={})
    check("other /v1 endpoints -> 404", r.status_code == 404, str(r.status_code))

    body = {"model": a.model, "max_tokens": 64, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "Reply with just the word pong."}]}
    r = c.post("/v1/chat/completions", headers=H, json=body)
    ok = r.status_code == 200 and "pong" in r.text.lower()
    check("chat completion (non-streaming)", ok, f"{r.status_code} {r.text[:200]}")

    t0, first, chunks, text = time.time(), None, 0, ""
    with c.stream("POST", "/v1/chat/completions", headers=H, json=body | {"stream": True}) as s:
        for line in s.iter_lines():
            if line.startswith("data: ") and line != "data: [DONE]":
                chunks += 1
                first = first or time.time() - t0
                try:
                    text += json.loads(line[6:])["choices"][0]["delta"].get("content") or ""
                except (KeyError, IndexError, ValueError):
                    pass
    check(f"streaming (SSE) passes through ({chunks} chunks, first after {first or 0:.2f}s)",
          s.status_code == 200 and chunks >= 2 and "pong" in text.lower(), f"{s.status_code} chunks={chunks} text={text[:80]!r}")

    r = c.post("/v1/chat/completions", headers=H, json=body | {"prompt_logprobs": 20, "logprobs": True, "top_logprobs": 20, "n": 4})
    d = r.json() if r.status_code == 200 else {}
    check("prompt_logprobs / logprobs / n stripped by the gateway",
          r.status_code == 200 and len(d.get("choices", [])) == 1 and not d["choices"][0].get("logprobs")
          and not d.get("prompt_logprobs"), f"{r.status_code} {r.text[:200]}")

    used = next(k for k in store.list_keys(user["id"]) if k["id"] == row["id"])
    check("last used / use count recorded", used["last_used"] and used["uses"] >= 1, str(used))

    # revocation takes effect on the very next request
    store.revoke(row["id"], "keys-check")
    r = c.get("/v1/models", headers=H)
    check("revoked key -> 401 immediately", r.status_code == 401, str(r.status_code))

    # expiry
    key2, row2 = store.create(user["id"], tag + "-exp", "7"); created.append(row2["id"])
    with sqlite3.connect(store.DB_PATH) as con:
        con.execute("UPDATE keys SET expires_at=? WHERE id=?", (int(time.time()) - 1, row2["id"]))
    r = c.get("/v1/models", headers={"Authorization": f"Bearer {key2}"})
    check("expired key -> 401", r.status_code == 401, str(r.status_code))

    # owner no longer exists in Open WebUI (deleted user) -> key dead even though not revoked
    key3, row3 = store.create("keys-check-ghost-user", tag + "-ghost", "7"); created.append(row3["id"])
    r = c.get("/v1/models", headers={"Authorization": f"Bearer {key3}"})
    check("key of a deleted/unknown user -> 401", r.status_code == 401, str(r.status_code))

    # /keys management API refuses requests without an Open WebUI session or the same-origin header
    r = c.get("/keys/api/list", headers={"X-Requested-With": "keys"})
    check("/keys API without session -> 401", r.status_code == 401, str(r.status_code))
    r = c.get("/keys/api/list", headers={"Authorization": f"Bearer {key}", "X-Requested-With": "keys"})
    check("/keys API does not accept API keys as login", r.status_code == 401, str(r.status_code))
    r = c.get("/keys")
    check("/keys page asks to sign in", r.status_code == 401 and "Sign in" in r.text, str(r.status_code))

    with sqlite3.connect(store.DB_PATH) as con:          # leave no test rows behind
        con.executemany("DELETE FROM keys WHERE id=?", [(i,) for i in created])
    try:   # ask the gateway: vLLM's port can move during rollouts (primary/standby)
        r = httpx.get("http://127.0.0.1:8001/health", timeout=10)
        check("gateway + model still healthy", r.status_code == 200, f"{r.status_code} {r.text[:200]}")
    except httpx.HTTPError as e:
        check("gateway + model still healthy", False, repr(e))
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
