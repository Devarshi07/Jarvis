#!/usr/bin/env bash
# Speed benchmarks against the running vLLM server (127.0.0.1:8000).
#
# Usage: scripts/bench.sh <label> <tokenizer_dir> [suite ...]
#   chat    Spec-Bench prompts (realistic text; fair for MTP/DFlash), concurrency 1/2/3, 512 output tokens
#   decode  random 1k-token prompts, 512 forced output tokens, concurrency 1/2/3 (raw decode speed)
#   long    one 64K-token prompt (and 128K if LONG_LENS includes it): TTFT + decode at long context
# Default suites: chat decode. Results land in bench/results/<label>/ and a summary table is printed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
LABEL="${1:?usage: scripts/bench.sh <label> <tokenizer_dir> [suite...]}"
TOKENIZER="${2:?usage: scripts/bench.sh <label> <tokenizer_dir> [suite...]}"
shift 2
SUITES=("${@:-chat decode}")
[[ ${#SUITES[@]} -eq 1 ]] && read -r -a SUITES <<<"${SUITES[0]}"
LONG_LENS="${LONG_LENS:-65536}"
THINKING="${THINKING:-false}"

set -a; source "$ROOT/.env"; set +a
VLLM="$ROOT/envs/vllm/bin/vllm"
BASE="http://127.0.0.1:8000"
MODEL="$(curl -sf -H "Authorization: Bearer $VLLM_API_KEY" "$BASE/v1/models" \
        | "$ROOT/envs/vllm/bin/python" -c 'import sys,json; print(json.load(sys.stdin)["data"][0]["id"])')"
OUT="$ROOT/bench/results/$LABEL"
mkdir -p "$OUT"
echo "Benchmarking model '$MODEL' -> $OUT (suites: ${SUITES[*]})"

COMMON=(
  --backend openai-chat --base-url "$BASE" --endpoint /v1/chat/completions
  --model "$MODEL" --tokenizer "$TOKENIZER"
  --header "Authorization=Bearer $VLLM_API_KEY"
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99
  --save-result --result-dir "$OUT" --seed 0 --disable-tqdm
  --extra-body "{\"chat_template_kwargs\": {\"enable_thinking\": $THINKING}}"
)

for suite in "${SUITES[@]}"; do
  case "$suite" in
    chat)
      for c in 1 2 3; do
        echo "--- chat (Spec-Bench) concurrency=$c"
        "$VLLM" bench serve "${COMMON[@]}" \
          --dataset-name spec_bench --dataset-path eval/datasets/spec_bench/question.jsonl \
          --spec-bench-output-len 512 --temperature 0.7 \
          --num-prompts $((c * 16)) --max-concurrency "$c" --num-warmups 2 \
          --result-filename "chat_c${c}.json"
      done
      ;;
    decode)
      for c in 1 2 3; do
        echo "--- decode (random 1024 -> 512) concurrency=$c"
        "$VLLM" bench serve "${COMMON[@]}" \
          --dataset-name random --random-input-len 1024 --random-output-len 512 --ignore-eos \
          --num-prompts $((c * 8)) --max-concurrency "$c" --num-warmups 1 \
          --result-filename "decode_c${c}.json"
      done
      ;;
    long)
      for len in $LONG_LENS; do
        echo "--- long context: ${len}-token prompt -> 256 tokens"
        "$VLLM" bench serve "${COMMON[@]}" \
          --dataset-name random --random-input-len "$len" --random-output-len 256 --ignore-eos \
          --random-range-ratio 0 --num-prompts 2 --max-concurrency 1 \
          --result-filename "long_${len}.json"
      done
      ;;
    *) echo "unknown suite: $suite" >&2; exit 2 ;;
  esac
done

"$ROOT/envs/vllm/bin/python" "$ROOT/scripts/bench_summary.py" "$OUT"
