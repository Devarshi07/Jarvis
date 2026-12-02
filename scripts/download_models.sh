#!/usr/bin/env bash
# Download every checkpoint the plan needs into models/<name>, in priority order.
# Re-running is safe: `hf download` skips files that are already complete.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="$ROOT/models"
mkdir -p "$MODELS"

# repo_id                                local dir name                 purpose
REPOS=(
  "RedHatAI/Qwen3.5-4B-quantized.w4a16  qwen3.5-4b-w4a16-redhat"       # Phase 1 smoke test + bake-off contender
  "Qwen/Qwen3.5-0.8B                    qwen3.5-0.8b-bf16"             # Phase 3 recipe dry run
  "inclusionAI/Ling-3.0-tiny-int4       ling-3.0-tiny-int4"            # bake-off contender (text-only)
  "z-lab/Qwen3.5-9B-DFlash              qwen3.5-9b-dflash-drafter"     # Phase 4d turbo drafter
  "RedHatAI/Qwen3.5-9B-FP8-dynamic      qwen3.5-9b-fp8-reference"      # quality-gate reference
  "Qwen/Qwen3.5-9B                      qwen3.5-9b-bf16"               # quantization source
)

for line in "${REPOS[@]}"; do
  read -r repo name <<<"$line"
  echo "=== $(date '+%F %T') downloading $repo -> models/$name"
  uvx --from "huggingface_hub[hf_xet]" hf download "$repo" --local-dir "$MODELS/$name"
  echo "=== $(date '+%F %T') done $repo ($(du -sh "$MODELS/$name" | cut -f1))"
done
echo "=== ALL DOWNLOADS COMPLETE"
