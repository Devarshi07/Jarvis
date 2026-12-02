#!/usr/bin/env bash
# Invite gateway (invite-only sign-up for Open WebUI), bound to localhost; Funnel routes
# /join, /invites, /api/config and /api/v1/auths/signup here.
set -euo pipefail
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
cd "$ROOT/services/invite_gateway"
set -a; source "$ROOT/.env"; set +a
export LLM_ROOT="$ROOT" PUBLIC_URL="${PUBLIC_URL:-https://your-host.ts.net}"
exec "$ROOT/envs/webui/bin/python" -m uvicorn app:app --host 127.0.0.1 --port 8090 --proxy-headers --no-access-log
