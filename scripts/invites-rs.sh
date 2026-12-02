#!/usr/bin/env bash
# Invite gateway, Rust port (rust/invites, binary llm-invites): drop-in replacement for invites.sh with
# the same env, the same 127.0.0.1:8090 bind and the same webui-data/invites.db. Funnel routes /join,
# /invites, /api/config and /api/v1/auths/signup here. Build: cd rust && nice cargo build --release -p llm-invites
set -euo pipefail
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
cd "$ROOT/services/invite_gateway"
set -a; source "$ROOT/.env"; set +a
export LLM_ROOT="$ROOT" PUBLIC_URL="${PUBLIC_URL:-https://your-host.ts.net}"
# uvicorn's --host/--port; under systemd socket activation (LISTEN_FDS) the inherited socket wins.
export BIND_ADDR="${BIND_ADDR:-127.0.0.1:8090}"
exec "$ROOT/rust/bin/llm-invites"   # installed copy; rebuilds in target/ do not touch the live binary
