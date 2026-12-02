#!/usr/bin/env bash
# GPU-window runbook for the 128K / custom-kernel experiments. Runs ONLY inside a window:
#   envs/gateway/bin/python scripts/gpu_window.py start
#   scripts/window_128k.sh <stage> [<stage> ...]        # stages below, in any order
#   envs/gateway/bin/python scripts/gpu_window.py end
#
# Stages (each starts and stops its own server; logs and results go to logs/window/):
#   kernel   plugins/vllm_fp4attn correctness on the GPU + A/B speed vs XQA (no server)
#   kl       teacher-forced KL vs the FP8 reference with NVFP4 KV, plain and Hadamard-rotated
#            (compare with FP8 KV: 0.0216 held-out, bench/REPORT.md)
#   quality  128K NVFP4: think_check (loop rate; FP8 KV baseline 1/24) + RULER NIAH @128K (10 samples)
#   rot      the same with VLLM_KVROT=1 (only worth running if `quality` or `kl` shows a loss)
#   cpuvis   128K + vision encoder in host RAM: freed VRAM, smoke test (image), Spec-Bench, decode profile,
#            then the same with the Triton NVFP4 decode kernel (VLLM_FP4ATTN=1)
#   mtp2     2 MTP draft tokens instead of 1: Spec-Bench
#   compile  torch.compile on (vLLM turns it off for Qwen3.5; 2026-11-30: model unsupported, no change)
#   long     64K / 130K-token prompts on the production config: TTFT + decode speed
#   fastdecode  vllm_bagemv + vllm_drafthead (GPU tests, micro-bench, 5 serve variants incl. k=2)
#   boost256 KL A/B nvfp4 vs nvfp4_4over6 (+kvrot), then base vs MTP-drafter SWA (A2) vs SWA+4over6: speed/acceptance/pool/recall
#   cpuvis2  vllm_cpuvision v2 on the production config: self-check line, smoke, vision_check (5 images)
set -uo pipefail
cd "$HOME/llm-inference"
W=logs/window; mkdir -p "$W"
TOK=models/qwen3.5-9b-bf16
PY=envs/vllm/bin/python
# Same JIT toolchain env as scripts/serve.sh, for stages that call FlashInfer outside a server
# (the `kernel` bench JIT-builds XQA and failed with "Could not find nvcc" without it).
export CUDA_HOME="$(ls -d "$HOME"/llm-inference/envs/vllm/lib/python3.*/site-packages/nvidia/cu13 | head -1)"
export PATH="$CUDA_HOME/bin:$HOME/llm-inference/envs/vllm/bin:$PATH"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:--DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK}"

if [[ $(systemctl --user is-active llm-vllm.service) == active ]]; then
  echo "llm-vllm is running: open a window first (envs/gateway/bin/python scripts/gpu_window.py start)" >&2
  exit 1
fi
# llm-vllm is also briefly down while a rollout restarts it (02:58 incident): require an open window's GPU lease.
if ! envs/gateway/bin/python scripts/gpu_window.py status >&2; then
  echo "no open GPU window (a rollout may own the GPU): open one with gpu_window.py start" >&2
  exit 1
fi

log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$W/runbook.log"; }

serve() {  # serve <name> <config> [extra serve args...]; env vars pass through
  local name="$1" cfg="$2"; shift 2
  scripts/stop.sh >/dev/null
  log "serve $name: $cfg $*"
  (scripts/serve.sh "$cfg" "$@" > "$W/serve_$name.log" 2>&1 &)
  sleep 3
  until grep -qE "Application startup complete|initialization failed|Traceback" "$W/serve_$name.log"; do sleep 3; done
  if ! grep -q "Application startup complete" "$W/serve_$name.log"; then
    log "serve $name FAILED (see $W/serve_$name.log)"; return 1
  fi
  grep -hE "GPU KV cache size|vllm_cpuvision|vllm_kvrot|vllm_fp4attn" "$W/serve_$name.log" | sed 's/^.*\] //' | tee -a "$W/runbook.log"
}

quality_suite() {  # quality_suite <label>
  local label="$1"
  log "$label: think_check (24 prompts, T 0.6, 8K cap)"
  $PY scripts/think_check.py --n 24 2>&1 | tail -6 | tee -a "$W/runbook.log"
  log "$label: RULER NIAH single+multikey @130K, 10 samples"
  LIMIT_SCALE=0.2 RULER_LENGTHS=130000 scripts/eval.sh "$label" long 2>&1 | grep -E "niah|\|" | tail -8 | tee -a "$W/runbook.log"
  log "$label: tool_check (48 held-out tool calls)"
  $PY scripts/tool_check.py --n 48 2>&1 | tail -3 | tee -a "$W/runbook.log"
}

for stage in "$@"; do
  case "$stage" in
    kernel)
      scripts/stop.sh >/dev/null
      log "kernel: correctness on GPU"
      $PY plugins/vllm_fp4attn/tests/test_kernel.py --cuda 2>&1 | grep -E "PASS|FAIL" | tee -a "$W/runbook.log"
      log "kernel: A/B vs XQA (one attention layer; x8 layers per step)"
      $PY plugins/vllm_fp4attn/bench.py --layout NHD --page 64 --lens 4096 32768 65536 131072 --batch 1 3 \
          --splits 8 16 32 --block-n 32 64 --warps 4 8 2>&1 | grep -vE "^W11" | tee -a "$W/runbook.log"
      ;;
    kl)
      log "kl: NVFP4 KV"
      scripts/kl_serve_score.sh models/q9h-kv-nvfp4 --kv-cache-dtype nvfp4 2>&1 | tail -4 | tee -a "$W/runbook.log"
      log "kl: NVFP4 KV + Hadamard rotation"
      VLLM_KVROT=1 scripts/kl_serve_score.sh models/q9h-kv-nvfp4-rot --kv-cache-dtype nvfp4 2>&1 | tail -4 | tee -a "$W/runbook.log"
      ;;
    quality)
      serve q128k config/candidate-q9h-128k.yaml && quality_suite q128k-nvfp4
      ;;
    rot)
      VLLM_KVROT=1 serve q128k-rot config/candidate-q9h-128k.yaml && quality_suite q128k-nvfp4-rot
      ;;
    cpuvis)
      if serve cpuvis config/candidate-q9h-128k-cpuvis.yaml; then
        $PY scripts/smoke_test.py 2>&1 | tail -8 | tee -a "$W/runbook.log"
        scripts/bench.sh w-cpuvis "$TOK" chat 2>&1 | tail -6 | tee -a "$W/runbook.log"
      fi
      PROF='{"profiler": "torch", "torch_profiler_dir": "logs/window/profile-xqa", "torch_profiler_with_stack": false, "active_iterations": 80}'
      if serve cpuvis-prof config/candidate-q9h-128k-cpuvis.yaml --profiler-config "$PROF"; then
        $PY scripts/profile_decode.py --dir logs/window/profile-xqa 2>&1 | tee -a "$W/runbook.log"
        $PY scripts/profile_decode.py --dir logs/window/profile-xqa --context 60000 2>&1 | tee -a "$W/runbook.log"
      fi
      # SKIP_FP4ATTN=1: the 2026-11-30 kernel A/B showed XQA 13-28% faster at every length.
      if [[ ${SKIP_FP4ATTN:-0} != 1 ]] && VLLM_FP4ATTN=1 serve cpuvis-fp4attn config/candidate-q9h-128k-cpuvis.yaml; then
        $PY scripts/smoke_test.py 2>&1 | tail -8 | tee -a "$W/runbook.log"
        scripts/bench.sh w-cpuvis-fp4attn "$TOK" chat 2>&1 | tail -6 | tee -a "$W/runbook.log"
        LONG_LENS=130000 scripts/bench.sh w-cpuvis-fp4attn-long "$TOK" long 2>&1 | tail -4 | tee -a "$W/runbook.log"
      fi
      if serve cpuvis-xqa-long config/candidate-q9h-128k-cpuvis.yaml; then
        LONG_LENS=130000 scripts/bench.sh w-cpuvis-xqa-long "$TOK" long 2>&1 | tail -4 | tee -a "$W/runbook.log"
      fi
      ;;
    compile)
      # vLLM 0.34 auto-enables breakable CUDA graphs for Qwen3.5, which forces compilation mode NONE
      # (no torch.compile/Inductor fusions). Opt out and compare against the cpuvis Spec-Bench.
      if VLLM_USE_BREAKABLE_CUDAGRAPH=0 serve compile config/candidate-q9h-128k-cpuvis.yaml; then
        grep -hE "Compil|compil.*took|torch.compile" "$W/serve_compile.log" | sed 's/^.*\] //' | tail -4 | tee -a "$W/runbook.log"
        $PY scripts/smoke_test.py 2>&1 | tail -8 | tee -a "$W/runbook.log"
        scripts/bench.sh w-compile "$TOK" chat 2>&1 | tail -6 | tee -a "$W/runbook.log"
      fi
      ;;
    long)
      # 128K decode/TTFT on the production config. 130000 + 256 output fits max-model-len 131072
      # (131072 itself is rejected: prompt + output > max-model-len).
      if serve long config/candidate-q9h-128k.yaml; then
        LONG_LENS="65536 130000" scripts/bench.sh w-long "$TOK" long 2>&1 | tail -5 | tee -a "$W/runbook.log"
      fi
      ;;
    mtp2)
      if serve mtp2 config/candidate-q9h-128k-cpuvis.yaml --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}'; then
        scripts/bench.sh w-mtp2 "$TOK" chat 2>&1 | tail -6 | tee -a "$W/runbook.log"
      fi
      ;;
    fastdecode)
      # Decode kernels from the 2026-11-30 profile (plugins/README.md): vllm_bagemv (split-K GEMM for
      # GDN in_proj_ba) and vllm_drafthead (trimmed MTP lm_head). Production config throughout, with a
      # same-session baseline. Spec-Bench chat + smoke per variant; acceptance from the server log.
      log "fastdecode: bagemv kernel correctness + micro-bench on the GPU"
      $PY plugins/vllm_bagemv/tests/test_kernel.py --cuda 2>&1 | grep -E "PASS|FAIL" | tee -a "$W/runbook.log"
      $PY plugins/vllm_bagemv/bench.py --m 1 2 4 6 12 2>&1 | tee -a "$W/runbook.log"
      VOCAB=${DRAFTHEAD_VOCAB:-config/drafthead-vocab-32k.json}
      fd_variant() {  # fd_variant <name> [extra serve args...]; plugin env vars pass through
        local name="$1"; shift
        if serve "fd-$name" config/candidate-q9h-128k.yaml "$@"; then
          grep -hE "vllm_bagemv:|vllm_drafthead:" "$W/serve_fd-$name.log" | sed 's/^.*\] //' | sort -u | tee -a "$W/runbook.log"
          $PY scripts/smoke_test.py 2>&1 | tail -8 | tee -a "$W/runbook.log"
          scripts/bench.sh "w-fd-$name" "$TOK" chat 2>&1 | tail -6 | tee -a "$W/runbook.log"
          grep -hoE "Mean acceptance length: [0-9.]+" "$W/serve_fd-$name.log" | awk -v n="$name" \
            '{s+=$4; c++} END {if (c) printf "%s: mean acceptance length %.3f over %d log lines\n", n, s/c, c}' \
            | tee -a "$W/runbook.log"
        fi
      }
      fd_variant base
      VLLM_BAGEMV=1 fd_variant bagemv
      VLLM_DRAFTHEAD_VOCAB=$VOCAB fd_variant drafthead
      VLLM_BAGEMV=1 VLLM_DRAFTHEAD_VOCAB=$VOCAB fd_variant both
      # k=2 needs a few % more KV for the same 131072-token pool; 1.43 GiB may or may not fit next
      # to the 72 MiB trimmed head without vllm_cpuvision (which breaks images today). A failed start
      # is logged and the runbook moves on.
      VLLM_BAGEMV=1 VLLM_DRAFTHEAD_VOCAB=$VOCAB fd_variant both-mtp2 \
        --speculative-config '{"method": "mtp", "num_speculative_tokens": 2}' --kv-cache-memory-bytes 1535115264
      ;;
    cpuvis2)
      # vllm_cpuvision v2 (forward wrappers, shared-tensor exclusion, load-time self-check with
      # auto-restore). Same config as production, so the only difference is VLLM_CPU_VISION=1.
      PROD=$(source config/release.env; echo "$VLLM_CONFIG")
      if [[ ${CPUVIS2_SKIP_BASE:-0} != 1 ]] && serve cpuvis2-base "$PROD"; then
        $PY scripts/vision_check.py --min-correct 0 2>&1 | tee -a "$W/runbook.log"
      fi
      if VLLM_CPU_VISION=1 serve cpuvis2 "$PROD"; then
        grep -hE "vllm_cpuvision" "$W/serve_cpuvis2.log" | sed 's/^.*\] //' | tee -a "$W/runbook.log"
        $PY scripts/smoke_test.py 2>&1 | tail -8 | tee -a "$W/runbook.log"
        $PY scripts/vision_check.py 2>&1 | tee -a "$W/runbook.log"
        grep -hE "vllm_cpuvision: first vision forward" "$W/serve_cpuvis2.log" | sed 's/^.*\] //' | tee -a "$W/runbook.log"
      fi
      ;;
    boost256)
      # 256K prep (bench/PLAN-256K.md section 7). Order: quality first, then speed.
      # 1. KV format A/B on the same held-out KL harness that approved 128K (lower is better; FP8 KV = 0.0216).
      log "boost256: KL nvfp4 (production KV format)"
      scripts/kl_serve_score.sh models/q9h-kv-nvfp4 --kv-cache-dtype nvfp4 2>&1 | tail -3 | tee -a "$W/runbook.log"
      log "boost256: KL nvfp4_4over6 (same bytes, per-block max/6 vs max/4 scale choice)"
      scripts/kl_serve_score.sh models/q9h-kv-4over6 --kv-cache-dtype nvfp4_4over6 2>&1 | tail -3 | tee -a "$W/runbook.log"
      log "boost256: KL nvfp4 + Hadamard rotation (vllm_kvrot)"
      VLLM_KVROT=1 scripts/kl_serve_score.sh models/q9h-kv-nvfp4-rot --kv-cache-dtype nvfp4 2>&1 | tail -3 | tee -a "$W/runbook.log"
      log "boost256: KL nvfp4_4over6 + rotation"
      VLLM_KVROT=1 scripts/kl_serve_score.sh models/q9h-kv-4over6-rot --kv-cache-dtype nvfp4_4over6 2>&1 | tail -3 | tee -a "$W/runbook.log"
      # 2. Speed, acceptance, pool size and recall on the production config (same-session baseline).
      PROD=$(source config/release.env; echo "$VLLM_CONFIG")
      bv() {  # bv <name> [serve args...]; env vars pass through
        local name="$1"; shift
        if serve "b-$name" "$PROD" "$@"; then
          grep -hE "vllm_mtpswa:|GPU KV cache size" "$W/serve_b-$name.log" | sed 's/^.*\] //' | sort -u | tee -a "$W/runbook.log"
          $PY scripts/smoke_test.py 2>&1 | tail -2 | tee -a "$W/runbook.log"
          scripts/bench.sh "w-b-$name" "$TOK" chat 2>&1 | tail -6 | tee -a "$W/runbook.log"
          LONG_LENS=65536 scripts/bench.sh "w-b-$name-long" "$TOK" long 2>&1 | tail -3 | tee -a "$W/runbook.log"
          $PY scripts/longctx_check.py --tokens "${LONGCTX_TOKENS:-120000}" --depths 0.5 2>&1 | tail -2 | tee -a "$W/runbook.log"
          grep -hoE "Mean acceptance length: [0-9.]+" "$W/serve_b-$name.log" | awk -v n="$name" \
            '{s+=$4; c++} END {if (c) printf "%s: mean acceptance length %.3f over %d log lines\n", n, s/c, c}' \
            | tee -a "$W/runbook.log"
          # LAST, per the OOM-fix owner: replays the 02:30 crash shape (11K chat, prefix hit, full chunk).
          # Its "free VRAM after replay" minus the 160 MiB floor is the A3 margin for this variant.
          $PY scripts/chat_replay_check.py --turns 6 --min-free-mib 160 2>&1 | tail -3 | sed "s/^/  $name: /" \
            | tee -a "$W/runbook.log"
        fi
      }
      bv base
      VLLM_MTP_SWA=${MTP_SWA:-4096} bv swa
      VLLM_MTP_SWA=${MTP_SWA:-4096} bv swa-4over6 --kv-cache-dtype nvfp4_4over6
      # A3: spend part of the measured replay margin (-1k: 435 MiB free vs the 160 MiB floor) on KV.
      # +0.2 GiB on top of A2 -> ~186K pool; serve 180,224 tokens and prove recall at 175K. The replay
      # check must still leave >= 160 MiB free.
      VLLM_MTP_SWA=${MTP_SWA:-4096} LONGCTX_TOKENS=175000 bv swa-a3 \
        --kv-cache-memory-bytes "${A3_KV_BYTES:-1932735283}" --max-model-len 180224
      ;;
    *) log "unknown stage $stage"; exit 2 ;;
  esac
done
scripts/stop.sh >/dev/null
log "runbook done: $*"
