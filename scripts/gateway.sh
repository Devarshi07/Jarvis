#!/usr/bin/env bash
# Guardrail gateway: Open WebUI -> 127.0.0.1:8001 -> vLLM 127.0.0.1:8000. Policy: gateway/policy.toml
set -euo pipefail
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
cd "$ROOT"
set -a; source "$ROOT/.env"; set +a
export LLM_ROOT="$ROOT" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
# Under systemd the socket comes from llm-gateway.socket (fd 3); run by hand it binds the port itself.
if [[ ${LISTEN_FDS:-0} -ge 1 ]]; then BIND=(--fd 3); else BIND=(--host 127.0.0.1 --port 8001); fi
exec "$ROOT/envs/gateway/bin/python" -m uvicorn gateway.app:app "${BIND[@]}" --timeout-graceful-shutdown 120 \
  --no-server-header --no-access-log --timeout-keep-alive 30
