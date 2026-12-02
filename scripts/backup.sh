#!/usr/bin/env bash
# Nightly: purge deleted-chat leftovers, then snapshot Open WebUI's data (users, chats, uploads,
# invites). Snapshots are kept RETENTION_DAYS (default 7) on the SSD and on the 1 TB HDD when it
# is mounted, so a deleted chat is gone from this machine, backups included, within that window.
set -euo pipefail
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
RETENTION_DAYS="${RETENTION_DAYS:-7}"
PY="$ROOT/envs/webui/bin/python"
DATA="$ROOT/webui-data"
DEST="$ROOT/backups"; mkdir -p "$DEST"
STAMP=$(date +%F_%H%M)

# 1. make deletions complete: orphaned uploads, stray files, deleted text in DB free pages
LLM_ROOT="$ROOT" "$PY" -I "$ROOT/scripts/purge.py" --apply

# 2. consistent copies of the live SQLite databases (SQLite online-backup API: includes the WAL)
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
for db in webui.db invites.db; do
  [[ -f "$DATA/$db" ]] && "$PY" -I -c 'import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close(); s.close()' "$DATA/$db" "$TMP/$db"
done
# uploads only; the cache is regenerable program data and the DBs are copied above
[[ -d "$DATA/uploads" ]] && tar -C "$DATA" -cf "$TMP/uploads.tar" uploads
tar -C "$TMP" -czf "$DEST/webui-$STAMP.tgz" .

# 3. retention, on the SSD and on the HDD copy. Rollback snapshots that maintenance scripts take
#    before editing the DB (webui.db.bak-*, webui.db.before-*) are full copies of every chat, so
#    they expire on the same schedule.
find "$DEST" -maxdepth 1 -name 'webui-*.tgz' -mtime +"$RETENTION_DAYS" -delete
find "$DATA" "$DEST" -maxdepth 1 -type f \( -name 'webui.db.bak-*' -o -name 'webui.db.before-*' \) \
  -mtime +"$RETENTION_DAYS" -delete
HDD="/run/media/$USER/Local Disk"
if [[ -d $HDD ]]; then
  mkdir -p "$HDD/llm-backups"
  cp "$DEST/webui-$STAMP.tgz" "$HDD/llm-backups/"
  find "$HDD/llm-backups" -maxdepth 1 -name 'webui-*.tgz' -mtime +"$RETENTION_DAYS" -delete
fi

# 4. log retention: guardrail audit log (metadata only: event, hashed user id, verdicts, sizes,
#    timings) for 30 days, which is enough to investigate abuse/rate-limit incidents; red-team test output likewise.
LOG_RETENTION_DAYS="${LOG_RETENTION_DAYS:-30}"
[[ -d "$ROOT/logs/audit" ]] && find "$ROOT/logs/audit" -maxdepth 1 -name '*.jsonl' -mtime +"$LOG_RETENTION_DAYS" -delete
find "$ROOT/logs" -maxdepth 1 -name 'redteam-*.log' -mtime +"$LOG_RETENTION_DAYS" -delete

echo "backup: $DEST/webui-$STAMP.tgz ($(du -h "$DEST/webui-$STAMP.tgz" | cut -f1)), keeping $RETENTION_DAYS days"
