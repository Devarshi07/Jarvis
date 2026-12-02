"""Named, per-user API keys. Shared by the key service (app.py) and the admin CLI (cli.py).

Key format:  llm_<id>_<secret>
  id      8 hex chars, public (shown in lists, logs and the audit trail)
  secret  43 chars of url-safe base64 (32 random bytes): never stored
Only sha256(full key) is stored, so a leaked database or backup holds no usable keys. A plain hash (no
salt or KDF) is enough because the secret is 256 random bits; there is nothing to brute-force.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(os.environ.get("LLM_ROOT", Path.home() / "llm-inference"))
DB_PATH = Path(os.environ.get("APIKEYS_DB", ROOT / "webui-data" / "apikeys.db"))   # backed up with webui-data/
WEBUI_DB = Path(os.environ.get("WEBUI_DB", ROOT / "webui-data" / "webui.db"))

MAX_KEYS_PER_USER = int(os.environ.get("APIKEYS_MAX_PER_USER", "10"))
NAME_RE = re.compile(r"^[\w .@:/+()-]{1,40}$")
KEY_RE = re.compile(r"^llm_([0-9a-f]{8})_([A-Za-z0-9_-]{43})$")
EXPIRY_DAYS = {"7": 7, "30": 30, "90": 90, "365": 365, "never": None}
ACTIVE_ROLES = {"user", "admin"}          # Open WebUI roles allowed to use keys ("pending" is not)


class KeyError_(ValueError):
    """User-facing validation error."""


@contextmanager
def _con():
    con = sqlite3.connect(DB_PATH, timeout=10, isolation_level=None)   # autocommit; explicit BEGIN where needed
    con.row_factory = sqlite3.Row
    try:
        yield con
    finally:
        con.close()


def init() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _con() as con:
        con.executescript("""
        CREATE TABLE IF NOT EXISTS keys (
            id          TEXT PRIMARY KEY,
            user_id     TEXT NOT NULL,
            name        TEXT NOT NULL,
            hash        TEXT NOT NULL,
            created_at  INTEGER NOT NULL,
            expires_at  INTEGER,
            revoked_at  INTEGER,
            revoked_by  TEXT,
            last_used   INTEGER,
            uses        INTEGER NOT NULL DEFAULT 0
        );
        CREATE INDEX IF NOT EXISTS keys_user ON keys(user_id);
        """)
    os.chmod(DB_PATH, 0o600)


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def status(row) -> str:
    now = time.time()
    if row["revoked_at"]:
        return "revoked"
    if row["expires_at"] and row["expires_at"] <= now:
        return "expired"
    return "active"


def public(row) -> dict:
    d = {k: row[k] for k in ("id", "user_id", "name", "created_at", "expires_at", "revoked_at", "last_used", "uses")}
    d["prefix"] = f"llm_{row['id']}_…"
    d["status"] = status(row)
    return d


def create(user_id: str, name: str, expiry: str = "90") -> tuple[str, dict]:
    """Returns (full_key, public_row). The full key is shown once and never stored."""
    name = (name or "").strip()
    if not NAME_RE.match(name):
        raise KeyError_("name must be 1-40 characters (letters, digits, spaces and . _ - @ : / + ( ))")
    if expiry not in EXPIRY_DAYS:
        raise KeyError_("expiry must be one of: " + ", ".join(EXPIRY_DAYS))
    now = int(time.time())
    days = EXPIRY_DAYS[expiry]
    with _con() as con:
        con.execute("BEGIN IMMEDIATE")
        live = [r for r in con.execute("SELECT * FROM keys WHERE user_id=? AND revoked_at IS NULL", (user_id,))
                if status(r) == "active"]
        if len(live) >= MAX_KEYS_PER_USER:
            con.execute("ROLLBACK")
            raise KeyError_(f"limit of {MAX_KEYS_PER_USER} active keys reached; revoke one first")
        if any(r["name"].lower() == name.lower() for r in live):
            con.execute("ROLLBACK")
            raise KeyError_(f'you already have an active key named "{name}"')
        while True:
            kid = secrets.token_hex(4)
            if not con.execute("SELECT 1 FROM keys WHERE id=?", (kid,)).fetchone():
                break
        key = f"llm_{kid}_{secrets.token_urlsafe(32)}"
        con.execute("INSERT INTO keys (id, user_id, name, hash, created_at, expires_at) VALUES (?,?,?,?,?,?)",
                    (kid, user_id, name, _hash(key), now, now + days * 86400 if days else None))
        con.execute("COMMIT")
        row = con.execute("SELECT * FROM keys WHERE id=?", (kid,)).fetchone()
    return key, public(row)


def list_keys(user_id: str | None = None, include_dead: bool = True) -> list[dict]:
    with _con() as con:
        if user_id:
            rows = con.execute("SELECT * FROM keys WHERE user_id=? ORDER BY created_at DESC", (user_id,)).fetchall()
        else:
            rows = con.execute("SELECT * FROM keys ORDER BY user_id, created_at DESC").fetchall()
    out = [public(r) for r in rows]
    return out if include_dead else [k for k in out if k["status"] == "active"]


def revoke(key_id: str, by: str, user_id: str | None = None) -> bool:
    """Revoke one key. With user_id, only if that user owns it (so users can't revoke others' keys)."""
    q, args = "UPDATE keys SET revoked_at=?, revoked_by=? WHERE id=? AND revoked_at IS NULL", [int(time.time()), by, key_id]
    if user_id:
        q += " AND user_id=?"
        args.append(user_id)
    with _con() as con:
        return con.execute(q, args).rowcount == 1


def revoke_user(user_id: str, by: str) -> int:
    with _con() as con:
        return con.execute("UPDATE keys SET revoked_at=?, revoked_by=? WHERE user_id=? AND revoked_at IS NULL",
                           (int(time.time()), by, user_id)).rowcount


def verify(key: str) -> dict | None:
    """The key's row if the key is valid, active and its owner may use it; else None."""
    m = KEY_RE.match(key or "")
    if not m:
        return None
    with _con() as con:
        row = con.execute("SELECT * FROM keys WHERE id=?", (m.group(1),)).fetchone()
    if not row or not hmac.compare_digest(row["hash"], _hash(key)) or status(row) != "active":
        return None
    return dict(row)


def touch(key_id: str) -> None:
    with _con() as con:
        con.execute("UPDATE keys SET last_used=?, uses=uses+1 WHERE id=?", (int(time.time()), key_id))


# ---------------------------------------------------------------- Open WebUI users (read-only)
def webui_user(user_id: str) -> dict | None:
    """id, name, email, role straight from Open WebUI's database, opened read-only."""
    con = sqlite3.connect(f"file:{WEBUI_DB}?mode=ro", uri=True, timeout=5)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute('SELECT id, name, email, role FROM "user" WHERE id=?', (user_id,)).fetchone()
        return dict(row) if row else None
    finally:
        con.close()


def webui_user_by_email(email: str) -> dict | None:
    con = sqlite3.connect(f"file:{WEBUI_DB}?mode=ro", uri=True, timeout=5)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute('SELECT id, name, email, role FROM "user" WHERE lower(email)=lower(?)', (email,)).fetchone()
        return dict(row) if row else None
    finally:
        con.close()
