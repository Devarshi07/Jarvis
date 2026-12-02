#!/usr/bin/env bash
# Second guardrail gateway, for Inkling: Open WebUI -> 127.0.0.1:8021 -> Inkling vLLM 127.0.0.1:8020.
#
# Runs the production gateway binary (~/llm-inference/rust/bin/llm-gateway, read-only use) with:
#   - its own root (gateway-inkling/): Inkling policy in gateway-inkling/gateway/policy.toml,
#     audit log and mode file in gateway-inkling/logs/ (production's logs are never written);
#   - the same keys as production (sourced from ~/llm-inference/.env), so Open WebUI uses the
#     same gateway key for both connections;
#   - the same guard sidecar (moderation, 127.0.0.1:8005) and CPU stand-in fallback (8010).
# Managed as a user unit: systemctl --user {start,stop,restart,status} llm-gateway-inkling
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
PROD="${PROD_ROOT:-$HOME/llm-inference}"
set -a; source "$PROD/.env"; set +a
export LLM_ROOT="$HERE/gateway-inkling"
export GUARD_URL="${GUARD_URL:-http://127.0.0.1:8005}"
export VLLM_URL="${VLLM_URL:-http://127.0.0.1:${INKLING_PORT:-8020}}"
export STANDBY_URL="${STANDBY_URL:-http://127.0.0.1:8010}"
export BIND_ADDR="${BIND_ADDR:-127.0.0.1:8021}"
cd "$LLM_ROOT"
exec "$PROD/rust/bin/llm-gateway"
