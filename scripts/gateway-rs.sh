#!/usr/bin/env bash
# Guardrail gateway, Rust port (rust/gateway): Open WebUI -> 127.0.0.1:8001 -> vLLM 127.0.0.1:8000.
# Same environment as scripts/gateway.sh. Policy: gateway/policy.toml. The guard model runs in the sidecar
# (scripts/guard.sh, llm-guard.service) at $GUARD_URL.
set -euo pipefail
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
cd "$ROOT"
set -a; source "$ROOT/.env"; set +a
export LLM_ROOT="$ROOT" GUARD_URL="${GUARD_URL:-http://127.0.0.1:8005}"
# Under systemd the socket comes from llm-gateway.socket (fd 3, LISTEN_FDS/LISTEN_PID survive the exec); run by
# hand it binds the port itself. Graceful shutdown waits up to 120 s for in-flight answers, like uvicorn's.
if [[ ${LISTEN_FDS:-0} -lt 1 ]]; then export BIND_ADDR="${BIND_ADDR:-127.0.0.1:8001}"; fi
exec "$ROOT/rust/bin/llm-gateway"   # installed copy (rollout.py gateway copies new builds here)
