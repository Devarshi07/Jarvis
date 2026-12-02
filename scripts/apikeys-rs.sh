#!/usr/bin/env bash
# Named API key service, Rust port (127.0.0.1:8002): drop-in for scripts/apikeys.sh. Funnel routes /v1 and /keys
# here; it forwards authenticated API calls to the guardrail gateway on 127.0.0.1:8001. See rust/apikeys/.
# Same environment as the Python service (.env, LLM_ROOT, PUBLIC_URL); the uvicorn flags map to built-ins:
# --proxy-headers (X-Forwarded-For/-Proto from FORWARDED_ALLOW_IPS, default 127.0.0.1,::1), no Server header,
# no access log, 120 s graceful shutdown. Under systemd socket activation (LISTEN_FDS) it takes fd 3 instead.
# Admin CLI: rust/target/release/llm-apikeys cli list|create|revoke|revoke-user (same as scripts/keys.sh).
set -euo pipefail
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
cd "$ROOT/services/api_keys"
set -a; source "$ROOT/.env"; set +a
export LLM_ROOT="$ROOT" PUBLIC_URL="${PUBLIC_URL:-https://your-host.ts.net}" BIND_ADDR=127.0.0.1:8002
exec "$ROOT/rust/bin/llm-apikeys"   # installed copy; rebuilds in target/ do not touch the live binary
