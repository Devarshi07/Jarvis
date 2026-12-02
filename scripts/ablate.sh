#!/usr/bin/env bash
# Quantize -> serve -> KL-score -> smoke-test a list of recipe variants, one at a time.
# Usage: scripts/ablate.sh <src_model> <ref_jsonl> <name>="<quantize flags>" ...
# Results append to bench/results/kl/ablation.tsv
set -uo pipefail
ROOT="$HOME/llm-inference"; cd "$ROOT"
SRC="$1"; REF="$2"; shift 2
TSV=bench/results/kl/ablation.tsv; mkdir -p bench/results/kl
[[ -f $TSV ]] || printf "variant\tflags\tsize_gib\tdNLL\tKL\ttop1\tsmoke\n" > "$TSV"
for spec in "$@"; do
  name="${spec%%=*}"; flags="${spec#*=}"; out="models/$name"
  echo "=== $(date +%T) $name: $flags"
  ./scripts/stop.sh >/dev/null
  if [[ ! -f $out/config.json ]]; then
    envs/quant/bin/python config/quant/quantize_qwen35.py --model "$SRC" --out "$out" $flags > "logs/quant_$name.log" 2>&1 \
      || { echo "quantize failed (logs/quant_$name.log)"; printf "%s\t%s\tFAIL\n" "$name" "$flags" >> "$TSV"; continue; }
  fi
  size=$(du -b "$out"/*.safetensors | awk '{s+=$1} END {printf "%.2f", s/2^30}')
  sed -e "s#^model: .*#model: $out#; s#^served-model-name: .*#served-model-name: $name#" config/dryrun-0.8b.yaml > "config/ablate-$name.yaml"
  (./scripts/serve.sh "config/ablate-$name.yaml" --kv-cache-memory-bytes 2147483648 --gpu-memory-utilization 0.95 > "logs/serve_$name.log" 2>&1 &)
  sleep 2; until grep -qE "Application startup complete|Engine core initialization failed" "logs/serve_$name.log"; do sleep 3; done
  if grep -q "initialization failed" "logs/serve_$name.log"; then
    echo "serve failed (logs/serve_$name.log)"; printf "%s\t%s\t%s\tSERVE_FAIL\n" "$name" "$flags" "$size" >> "$TSV"; continue
  fi
  kl=$(envs/vllm/bin/python scripts/kl_harness.py score --tokenizer "$SRC" --ref "$REF" --save "bench/results/kl/$name.json" 2>/dev/null | head -1)
  smoke=$(envs/vllm/bin/python scripts/smoke_test.py 2>/dev/null | grep -oE "^\[(PASS|FAIL)\] [a-zA-Z ]+" | sed 's/\[PASS\] /+/; s/\[FAIL\] /-/' | tr '\n' ' ')
  echo "$kl"; echo "smoke: $smoke"
  read -r d k t < <(echo "$kl" | sed -E 's/.*dNLL ([^ ]+) +KL ([^ ]+) +top1 ([^ ]+).*/\1 \2 \3/')
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\n" "$name" "$flags" "$size" "$d" "$k" "$t" "$smoke" >> "$TSV"
done
./scripts/stop.sh >/dev/null
column -t -s $'\t' "$TSV"
