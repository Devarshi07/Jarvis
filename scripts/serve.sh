#!/usr/bin/env bash
# Start vLLM's OpenAI-compatible server from a YAML config.
# Usage: scripts/serve.sh config/<name>.yaml [extra vllm serve args...]
# The API key comes from .env (VLLM_API_KEY, which vLLM reads natively).
set -euo pipefail

# Run everything through a space-free path: FlashInfer's JIT (ninja) build files
# don't escape spaces, and the project lives in "~/Desktop/LLM Inference".
# ~/llm-inference is a symlink to the project directory.
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
cd "$ROOT"
# No arguments: serve the active release from config/release.env (VLLM_CONFIG, VLLM_VENV), which
# scripts/rollout.py switches. With a config argument: serve that (tests, benchmarks).
if [[ $# -eq 0 ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/config/release.env"
  CONFIG="$VLLM_CONFIG"
else
  CONFIG="$1"
  shift
fi
VENV="$ROOT/${VLLM_VENV:-envs/vllm}"
echo "serve.sh: config=$CONFIG venv=$VENV"
# Per-config plugin switches (e.g. VLLM_CPU_VISION=1) live next to the config as <config>.env,
# so they travel with it through rollout.py deploys and rollbacks.
CONFIG_ENV="${CONFIG%.yaml}.env"
if [[ -f "$ROOT/$CONFIG_ENV" || -f "$CONFIG_ENV" ]]; then
  [[ -f "$ROOT/$CONFIG_ENV" ]] && CONFIG_ENV="$ROOT/$CONFIG_ENV"
  echo "serve.sh: env=$CONFIG_ENV"
  set -a
  # shellcheck disable=SC1090
  source "$CONFIG_ENV"
  set +a
fi

set -a
# shellcheck disable=SC1091
source "$ROOT/.env"
set +a

export HF_HUB_OFFLINE=1          # serve only from the local models/ directory
export TOKENIZERS_PARALLELISM=false

# Each FlashInfer attention builder (target + MTP drafter) allocates this workspace.
# The 394 MiB default is sized for big GPUs; what prefill needs is
# max_num_batched_tokens(2048) x q_heads(16) x head_dim(256) x 16 B = 128 MiB.
# Saves ~0.5 GiB of VRAM for KV cache. Raise it if max-num-batched-tokens grows.
export VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE="${VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE:-134217728}"

# FlashInfer JIT-compiles kernels missing from its prebuilt cache (e.g. XQA decode for
# head_dim 256 + FP8 KV + MTP). PyTorch's cu13 wheels ship a full nvcc toolkit inside the
# venv, so point CUDA_HOME at it instead of needing a system CUDA install.
export CUDA_HOME="$(ls -d "$VENV"/lib/python3.*/site-packages/nvidia/cu13 | head -1)"
export PATH="$CUDA_HOME/bin:$VENV/bin:$PATH"
# That toolkit is mixed: nvcc 13.5 but cuda_runtime headers 13.2. FlashInfer's bundled CCCL
# rejects the pair (#error "CUDA compiler and CUDA toolkit headers are incompatible") in kernels
# that include it, e.g. the FA2 prefill for the NVFP4 KV cache (128K config). nvcc reads this
# variable on every call, and ninja doesn't track it, so cached kernels are not rebuilt.
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:--DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK}"

# Invoke the CLI module directly: the `vllm` launcher script hard-codes the
# space-containing interpreter path.
exec "$VENV/bin/python" -m vllm.entrypoints.cli.main serve --config "$CONFIG" "$@"
