#!/usr/bin/env bash
# Build the 9B quant variants back to back (each ~30-60 min; needs the GPU free).
set -uo pipefail
cd "$HOME/llm-inference"
COMMON="--model models/qwen3.5-9b-bf16 --algo gptq --weights nvfp4a16 --lm-head fp8 --vision fp8 --kv fp8 --calib 128 --seq-len 2048 --offload-folder models/.offload --log-error"
for spec in "q9-b-gdn4=--gdn 4bit" "q9-a-gdn8=--gdn 8bit"; do
  name="${spec%%=*}"; flags="${spec#*=}"
  [[ -f models/$name/config.json ]] && { echo "skip $name"; continue; }
  echo "=== $(date +%T) $name"
  rm -rf models/.offload/*
  /usr/bin/time -v envs/quant/bin/python config/quant/quantize_qwen35.py $COMMON $flags --out "models/$name" > "logs/quant_$name.log" 2>&1
  echo "=== $(date +%T) $name exit=$? $(tail -n 1 logs/quant_$name.log)"
  grep -E "Maximum resident|Elapsed" "logs/quant_$name.log"
done
rm -rf models/.offload/*
