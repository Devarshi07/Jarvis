#!/usr/bin/env bash
# Named API key service (127.0.0.1:8002). Funnel routes /v1 and /keys here; it forwards
# authenticated API calls to the guardrail gateway on 127.0.0.1:8001. See services/api_keys/app.py.
set -euo pipefail
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
cd "$ROOT/services/api_keys"
set -a; source "$ROOT/.env"; set +a
export LLM_ROOT="$ROOT" PUBLIC_URL="${PUBLIC_URL:-https://your-host.ts.net}"
exec "$ROOT/envs/gateway/bin/python" -m uvicorn app:app --host 127.0.0.1 --port 8002 \
  --proxy-headers --no-server-header --no-access-log --timeout-graceful-shutdown 120
