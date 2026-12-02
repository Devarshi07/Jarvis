#!/usr/bin/env bash
# CPU stand-in model (Qwen3.5-0.8B, 127.0.0.1:8010): answers chats while vLLM is down for an upgrade or crash.
# Started automatically when llm-vllm stops (ExecStopPost) and by scripts/rollout.py; exits by itself once
# vLLM has been healthy for 3 minutes.
set -euo pipefail
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
cd "$ROOT"
set -a; source "$ROOT/.env"; set +a
export LLM_ROOT="$ROOT" HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false TRANSFORMERS_VERBOSITY=error
exec "$ROOT/envs/gateway/bin/python" -m uvicorn standby.server:app --host 127.0.0.1 --port 8010 \
  --no-server-header --no-access-log --timeout-keep-alive 30
