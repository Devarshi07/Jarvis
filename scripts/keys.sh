#!/usr/bin/env bash
# Admin CLI for named API keys: list | create EMAIL NAME [--expiry 7|30|90|365|never] | revoke ID | revoke-user EMAIL
set -euo pipefail
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
cd "$ROOT/services/api_keys"
export LLM_ROOT="$ROOT"
exec "$ROOT/envs/gateway/bin/python" cli.py "$@"
