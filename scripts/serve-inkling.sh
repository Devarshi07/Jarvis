#!/usr/bin/env bash
# Test server for Inkling-2-Mini (8 GB GGUF, 32K context) on llama.cpp b12622.
# Runs only from this copy folder; port 8020 so the original stack (vLLM on 8000) is never touched.
# Flags are the model card's tested 32K operating point: all layers on GPU, q8_0 KV cache, -ub 32.
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$HERE/llama.cpp/b12622"
MODEL="$HERE/models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf"
export LD_LIBRARY_PATH="$BIN${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$HERE/logs"
exec "$BIN/llama-server" -m "$MODEL" \
  -ngl 99 -fit off -fa on -ctk q8_0 -ctv q8_0 \
  -c "${CTX:-32768}" -ub 32 -b 2048 -np 1 --jinja --cache-ram 0 \
  --host 127.0.0.1 --port "${PORT:-8020}" --alias inkling-2-mini "$@"
