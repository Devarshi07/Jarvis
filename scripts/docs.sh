#!/usr/bin/env bash
# Document service (127.0.0.1:8003): sandboxed Markdown/LaTeX -> PDF/DOCX builds for the Open WebUI
# "Documents" tool, Office -> PDF previews and the side panel script. Funnel routes /docview here.
# See services/docs/app.py. Tools live in ~/llm-envs/docs (tectonic, pandoc, TeX cache).
set -euo pipefail
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
cd "$ROOT/services/docs"
set -a; source "$ROOT/.env"; set +a
export LLM_ROOT="$ROOT" DOCS_WORK="${DOCS_WORK:-/tmp/llm-docs}"
exec "$ROOT/envs/gateway/bin/python" -m uvicorn app:app --host 127.0.0.1 --port 8003 \
  --proxy-headers --no-server-header --no-access-log --timeout-graceful-shutdown 30
