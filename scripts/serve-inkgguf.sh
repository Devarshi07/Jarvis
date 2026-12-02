#!/usr/bin/env bash
# Inkling-2-Mini on vLLM (nightly) with drofn's 8 GB GGUF weights, for the 8 GB RTX 5060 Ti.
# OpenAI-compatible API on 127.0.0.1:${PORT:-8020} (the original stack's vLLM on :8000 is untouched).
#
# Default: best-quality GGUF (the "32K" file), 4-bit KV cache, experts of 9 once-per-token layers
# in pinned host RAM with a 27-expert VRAM cache per layer -> up to 200K tokens per request,
# ~205K tokens shared by up to 3 users, ~98 tok/s for one user.
#
# Knobs (env):
#   GGUF       which GGUF file (default: the 32K file = best quality)
#   OFFLOAD    experts kept in pinned host RAM, read over PCIe. Each layer frees ~0.27 GB VRAM
#              (~31K tokens of 4-bit KV) and costs ~1 ms per generated token.
#              "coda:6,prelude:3" (default, with CACHE=27), "coda:6,prelude:1" (218K without a cache),
#              "coda:6" (194K), "coda:4" (131K), "" (all VRAM).
#              "cold:X" = X GiB of the least-routed experts of any layer (calibration-dependent).
#   CACHE      VRAM slots per host-RAM layer for recently used experts (default 27, >= 24 for 3 users;
#              0 = off). Decode copies only the experts that miss (~25 %), at full PCIe speed.
#   KV4        1 = 4-bit KV cache (default; same perplexity as fp8, 1.8x the tokens), 0 = fp8
#   CTX        max tokens per request (default 200000)
#   SEQS       max concurrent requests (default 3); they share the KV pool
#   CHUNK      prefill chunk tokens (default 128; larger chunks cost a lot of KV memory)
#   IMAGES     images per request (default 2; 0 = text only). The vision encoder's 607 MiB of
#              weights stay in pinned host RAM.
#   IMAGE_SIDE square size vLLM sizes the image budget for (default 1440 = 1296 tokens). The
#              gateway caps images at 1.64 MP (1280x1280 of area), but one token per started 40x40
#              cell means wide or tall images need more: 1568x1045 -> 1080 tokens, 4434x370 -> 1110.
#
# Faster, slightly less accurate (PPL +2.6%), 232K pool:
#   GGUF=$HERE/models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-64K.gguf OFFLOAD=coda:6 scripts/serve-inkgguf.sh
set -euo pipefail
HERE="$(cd "$(dirname "$0")/.." && pwd)"
export VLLM_INKGGUF="${GGUF:-$HERE/models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf}"
export VLLM_INKGGUF_OFFLOAD="${OFFLOAD-coda:6,prelude:3}"
export VLLM_INKGGUF_CACHE="${CACHE:-27}"
export VLLM_INKGGUF_KV4="${KV4:-1}"
IMAGES="${IMAGES:-2}"; SIDE="${IMAGE_SIDE:-1440}"
if [[ "$IMAGES" -gt 0 ]]; then
  MM="{\"image\": {\"count\": $IMAGES, \"width\": $SIDE, \"height\": $SIDE}}"
else
  MM='{"image": 0}'
fi
# the vision encoder's profile peak (~80 MiB) comes out of the KV pool; 0.95 gives it back (7.27 GiB free at start)
GMU_DEFAULT=0.94; [[ "$IMAGES" -gt 0 ]] && GMU_DEFAULT=0.95
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export VLLM_PLUGINS=inkgguf   # only our plugin in this env
exec "$HERE/envs/vllm-nightly/bin/vllm" serve "$HERE/models/inkling-2-mini-inkgguf" \
  --host 127.0.0.1 --port "${PORT:-8020}" --served-model-name inkling-2-mini \
  --max-model-len "${CTX:-200000}" --max-num-batched-tokens "${CHUNK:-128}" --max-num-seqs "${SEQS:-3}" \
  --gpu-memory-utilization "${GMU:-$GMU_DEFAULT}" --disable-extensible-kv-cache --kv-cache-dtype fp8 \
  --limit-mm-per-prompt "$MM" \
  --reasoning-parser inkling --tool-call-parser inkling --enable-auto-tool-choice \
  -cc "{\"cudagraph_capture_sizes\": ${CGS:-[1, 2, 3, 4]}}" "$@"
