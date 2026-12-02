#!/usr/bin/env bash
# Stop the vLLM server started by scripts/serve.sh and wait until the GPU is released.
# The [v] bracket keeps the pattern from matching this script's own command line.
pkill -f "[v]llm.entrypoints.cli.main serve" || { echo "no vLLM server running"; exit 0; }
for _ in $(seq 1 30); do
  pgrep -f "[v]llm.entrypoints.cli.main serve" >/dev/null || break
  sleep 1
done
pkill -9 -f "[v]llm.entrypoints.cli.main serve" 2>/dev/null || true
echo "vLLM stopped; GPU memory used: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
