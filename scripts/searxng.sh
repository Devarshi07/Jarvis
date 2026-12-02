#!/usr/bin/env bash
# SearXNG metasearch (127.0.0.1:8888) used by Open WebUI's web search. Never exposed publicly.
set -euo pipefail
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
set -a; source "$ROOT/.env"; set +a
export SEARXNG_SETTINGS_PATH="$ROOT/config/searxng/settings.yml"
export SEARXNG_SECRET
cd "$HOME/llm-envs/searxng-src"
exec "$HOME/llm-envs/searxng/bin/granian" --interface wsgi --host 127.0.0.1 --port 8888 \
  --workers 1 --blocking-threads 4 searx.webapp:app
