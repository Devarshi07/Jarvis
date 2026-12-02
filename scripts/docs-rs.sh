#!/usr/bin/env bash
# Document service (127.0.0.1:8003), Rust build: drop-in replacement for scripts/docs.sh (services/docs/app.py).
# Sandboxed Markdown/LaTeX -> PDF/DOCX builds for the Open WebUI "Documents" tool, Office -> PDF previews and the
# side panel script. Funnel routes /docview here. See rust/docs/src/main.rs. Tools live in ~/llm-envs/docs.
# Build: cd rust && nice cargo build --release -p llm-docs
set -euo pipefail
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
cd "$ROOT/services/docs"
set -a; source "$ROOT/.env"; set +a
export LLM_ROOT="$ROOT" DOCS_WORK="${DOCS_WORK:-/tmp/llm-docs}" BIND_ADDR="127.0.0.1:8003"
exec "$ROOT/rust/bin/llm-docs"   # installed copy; rebuilds in target/ do not touch the live binary
