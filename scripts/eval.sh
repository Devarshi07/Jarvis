#!/usr/bin/env bash
# Quality benchmarks (lm-evaluation-harness) against the running vLLM server.
#
# Usage: scripts/eval.sh <label> [suite]
#   quick  GSM8K-CoT(250) + IFEval(541) + MMLU-Pro(~560, 40/subject) + HumanEval-instruct(164)
#   long   RULER needle-in-a-haystack at 16K/32K/64K (needs max-model-len >= 65536)
# Env: MODE=fast (default; thinking off, comparable across variants) | think (thinking on)
#      LIMIT_SCALE=1.0 (multiply sample limits, e.g. 0.2 for a smoke run)
# Results: eval/results/<label>/ (lm-eval JSON + samples), summary printed at the end.
#
# HumanEval executes model-written code locally (lm-eval's standard sandbox-less runner).
set -euo pipefail

ROOT="${LLM_ROOT:-$HOME/llm-inference}"
cd "$ROOT"
LABEL="${1:?usage: scripts/eval.sh <label> [quick|long]}"
SUITE="${2:-quick}"
MODE="${MODE:-fast}"
SCALE="${LIMIT_SCALE:-1.0}"

set -a; source "$ROOT/.env"; set +a
export OPENAI_API_KEY="$VLLM_API_KEY" HF_ALLOW_CODE_EVAL=1
BASE="http://127.0.0.1:8000"
MODEL="$(curl -sf -H "Authorization: Bearer $VLLM_API_KEY" "$BASE/v1/models" \
        | envs/vllm/bin/python -c 'import sys,json; print(json.load(sys.stdin)["data"][0]["id"])')"
OUT="$ROOT/eval/results/$LABEL-$MODE"
mkdir -p "$OUT"

if [[ $MODE == think ]]; then
  GEN='{"chat_template_kwargs": {"enable_thinking": true}, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "max_gen_toks": 16384}'
else
  GEN='{"chat_template_kwargs": {"enable_thinking": false}, "temperature": 0, "max_gen_toks": 2048}'
fi
lim() { envs/vllm/bin/python -c "print(max(1, round($1 * $SCALE)))"; }

run() {  # run <tasks> <limit|-> [extra lm_eval args...]
  local tasks="$1" limit="$2"; shift 2
  local limit_arg=(); [[ $limit != - ]] && limit_arg=(--limit "$(lim "$limit")")
  echo "--- $tasks (model $MODEL, mode $MODE)"
  envs/eval/bin/lm_eval --model local-chat-completions \
    --model_args "base_url=$BASE/v1/chat/completions,model=$MODEL,num_concurrent=3,max_retries=3,timeout=3600,tokenized_requests=False,tokenizer_backend=None" \
    --apply_chat_template --tasks "$tasks" "${limit_arg[@]}" \
    --gen_kwargs "$GEN" --output_path "$OUT" --log_samples --seed 1234 "$@"
}

case "$SUITE" in
  quick)
    run gsm8k_cot_zeroshot 250
    run ifeval -
    run mmlu_pro 40
    run humaneval_instruct - --confirm_run_unsafe_code
    ;;
  long)
    # One length per run: lm-eval orders samples by length, so --limit would only keep the shortest.
    for len in ${RULER_LENGTHS:-16384 32768 65000}; do
      run niah_single_1,niah_multikey_1 50 \
        --metadata '{"max_seq_lengths": ['"$len"'], "tokenizer": "'"$ROOT/models/qwen3.5-9b-bf16"'"}'
    done
    ;;
  *) echo "unknown suite: $SUITE" >&2; exit 2 ;;
esac

envs/vllm/bin/python - "$OUT" <<'EOF'
import json, pathlib, sys
rows = []
for f in sorted(pathlib.Path(sys.argv[1]).rglob("results_*.json")):
    for task, m in json.loads(f.read_text())["results"].items():
        for k, v in m.items():
            if isinstance(v, (int, float)) and "stderr" not in k and k != "alias":
                rows.append((task, k, v))
for task, k, v in rows:
    print(f"{task:<34}{k:<38}{v:.4f}")
EOF
