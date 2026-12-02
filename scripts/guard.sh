#!/usr/bin/env bash
# Guard sidecar for the Rust gateway: Qwen3Guard-Gen on the CPU behind 127.0.0.1:8005 (gateway/guard_server.py).
# Model and threads come from gateway/policy.toml [moderation]; GUARD_KEEPWARM_S (default 120) as in gateway/guard.py.
set -euo pipefail
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
cd "$ROOT"
export LLM_ROOT="$ROOT" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
exec "$ROOT/envs/gateway/bin/python" -m uvicorn gateway.guard_server:app --host 127.0.0.1 --port "${GUARD_PORT:-8005}" \
  --workers 1 --timeout-graceful-shutdown 30 --no-server-header --no-access-log --timeout-keep-alive 75
