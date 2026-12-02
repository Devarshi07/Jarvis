#!/usr/bin/env python3
"""Make chat deletion complete on this machine (runs nightly before the backup).

Open WebUI already hard-deletes a chat's row, messages, tags, comments and shared copies.
What it leaves behind, and what this job removes:

  1. uploaded files (images/documents) no longer referenced by any chat, message, note,
     channel or knowledge base: DB row + the file in webui-data/uploads/
  2. stray files in webui-data/uploads/ with no DB row at all
  3. deleted text still sitting in SQLite free pages / the WAL: checkpoint + VACUUM

Safety: only files older than --min-age-hours (default 2) are touched, so an upload that is
being attached right now is never removed; references are searched in every text column of
every table, not just chats. Dry run by default; pass --apply to delete.

Usage: envs/webui/bin/python scripts/purge.py [--apply]
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("LLM_ROOT", Path.home() / "llm-inference"))
DATA = ROOT / "webui-data"
DB = DATA / "webui.db"
UPLOADS = DATA / "uploads"
SKIP_TABLES = {"file", "chat_file", "alembic_version", "migratehistory"}


def text_columns(con: sqlite3.Connection) -> list[tuple[str, str]]:
    cols = []
    for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"):
        if t in SKIP_TABLES:
            continue
        for _, name, ctype, *_ in con.execute(f'PRAGMA table_info("{t}")'):
            if not ctype or any(x in ctype.upper() for x in ("TEXT", "CHAR", "JSON", "CLOB")):
                cols.append((t, name))
    return cols


def is_referenced(con, cols, file_id: str) -> bool:
    # a live chat link counts; links of deleted chats are already cascaded away
    if con.execute("SELECT 1 FROM chat_file cf JOIN chat c ON c.id = cf.chat_id WHERE cf.file_id = ? LIMIT 1",
                   (file_id,)).fetchone():
        return True
    pattern = f"%{file_id}%"
    for t, c in cols:
        if con.execute(f'SELECT 1 FROM "{t}" WHERE "{c}" LIKE ? LIMIT 1', (pattern,)).fetchone():
            return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="actually delete (default: dry run)")
    ap.add_argument("--min-age-hours", type=float, default=2.0)
    args = ap.parse_args()
    cutoff = time.time() - args.min_age_hours * 3600
    mode = "APPLY" if args.apply else "DRY RUN"

    con = sqlite3.connect(DB, timeout=30, isolation_level=None)
    con.execute("PRAGMA busy_timeout = 30000")
    cols = text_columns(con)

    # 1. orphaned file records (+ their file on disk)
    orphans = []
    for fid, path, created in con.execute("SELECT id, path, created_at FROM file").fetchall():
        created_s = created / 1e9 if created and created > 1e12 else (created or 0)  # ns or s timestamps
        if created_s > cutoff:
            continue
        if not is_referenced(con, cols, fid):
            orphans.append((fid, path))
    freed = 0
    for fid, path in orphans:
        p = Path(path) if path else None
        if p and not p.is_absolute():
            p = DATA / p
        inside = p is not None and UPLOADS.resolve() in p.resolve().parents
        size = p.stat().st_size if inside and p.exists() else 0
        freed += size
        print(f"[{mode}] orphaned upload {fid} ({size / 1024:.0f} KB)")
        if args.apply:
            con.execute("BEGIN IMMEDIATE")
            con.execute("DELETE FROM chat_file WHERE file_id = ?", (fid,))
            con.execute("DELETE FROM file WHERE id = ?", (fid,))
            con.execute("COMMIT")
            if inside and p.exists():
                p.unlink()

    # 2. files on disk with no DB row
    known = {Path(r[0]).name for r in con.execute("SELECT path FROM file WHERE path IS NOT NULL")}
    stray = [f for f in UPLOADS.iterdir() if f.is_file() and f.name not in known and f.stat().st_mtime < cutoff] \
        if UPLOADS.exists() else []
    for f in stray:
        freed += f.stat().st_size
        print(f"[{mode}] stray upload file {f.name}")
        if args.apply:
            f.unlink()

    # 3. scrub deleted text out of the database file
    free_pages = con.execute("PRAGMA freelist_count").fetchone()[0]
    print(f"[{mode}] database free pages holding deleted data: {free_pages}")
    if args.apply:
        con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        for attempt in range(5):
            try:
                con.execute("VACUUM")
                con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                break
            except sqlite3.OperationalError as e:  # Open WebUI mid-write: try again shortly
                print(f"VACUUM busy ({e}); retrying")
                time.sleep(5)
    con.close()
    print(f"[{mode}] {len(orphans)} orphaned uploads, {len(stray)} stray files, {freed / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
