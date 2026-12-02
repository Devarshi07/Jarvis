#!/usr/bin/env bash
# Serve a 9B candidate in "scoring mode" and KL-score it against the FP8 reference.
# prompt_logprobs materializes full-vocab (248K) logprobs per prompt token, so scoring mode
# trades KV/context for headroom: tiny KV budget, 256-token prefill chunks, 1 request at a time.
# Usage: scripts/kl_serve_score.sh <model_dir> [extra serve args]
set -uo pipefail
cd "$HOME/llm-inference"
M="$1"; shift; NAME="$(basename "$M")"
./scripts/stop.sh >/dev/null
(./scripts/serve.sh config/q9-score.yaml --model "$M" --served-model-name "$NAME" --max-model-len 4096 \
   --max-num-batched-tokens 256 --max-num-seqs 1 --kv-cache-memory-bytes 429496729 \
   --gpu-memory-utilization 0.95 "$@" > "logs/serve_score_$NAME.log" 2>&1 &)
sleep 2; until grep -qE "Application startup complete|Engine core initialization failed" "logs/serve_score_$NAME.log"; do sleep 3; done
grep -q "initialization failed" "logs/serve_score_$NAME.log" && { echo "serve failed: logs/serve_score_$NAME.log"; exit 1; }
VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE= envs/vllm/bin/python scripts/kl_harness.py score --tokenizer models/qwen3.5-9b-bf16 \
  --ref eval/reference/ref-9b-fp8-heldout.jsonl --workers 1 --save "bench/results/kl/$NAME-heldout.json" 2>&1 | grep -vE "^W1128"
./scripts/stop.sh >/dev/null
