#!/usr/bin/env bash
# Start Open WebUI (chat UI + accounts) bound to localhost; Tailscale Funnel publishes it.
set -euo pipefail
ROOT="${LLM_ROOT:-$HOME/llm-inference}"
cd "$ROOT"
set -a; source "$ROOT/.env"; set +a

export DATA_DIR="$ROOT/webui-data"            # users, chats, uploads (back this up)
mkdir -p "$DATA_DIR"
export WEBUI_SECRET_KEY                        # from .env: signs sessions
export WEBUI_NAME="Jarvis"
# All model traffic goes through the guardrail gateway (moderation, sanitizing, rate limits);
# Open WebUI never holds vLLM's key. NOTE: Open WebUI persists most settings in its DB after the
# first start, and the DB wins over these env vars. scripts/apply_webui_settings.py writes the
# hardened values into the DB; these env values are the fallback for a fresh DB.
export OPENAI_API_BASE_URL="http://127.0.0.1:8001/v1"
export OPENAI_API_KEY="$GATEWAY_API_KEY"
export ENABLE_OLLAMA_API=false
export ENABLE_FORWARD_USER_INFO_HEADERS=true   # X-OpenWebUI-User-Id -> per-user rate limits + audit

# Invite-only: new accounts are "pending" until an admin approves them (Admin Panel -> Users).
export ENABLE_SIGNUP=true
export DEFAULT_USER_ROLE=pending
export ENABLE_PASSWORD_VALIDATION=true         # >= 8 chars with upper, lower, digit and symbol
export PASSWORD_VALIDATION_HINT="At least 8 characters, including upper and lower case, a number and a symbol."

# Per-user API keys are controlled in Admin -> Authentication (the DB config overrides env); see
# README "API keys". API-key traffic takes the same gateway path (sanitizing, moderation, limits).

# Privacy: admins cannot open users' chats; the gateway keeps a metadata-only audit trail.
export ENABLE_ADMIN_CHAT_ACCESS=false
export AUDIT_LOG_LEVEL=METADATA

# Documents: the gateway's loader extracts text, OCRs scans/images with the vision model and
# flags prompt-injection attempts; the whole document goes into the 64K context (no embedding model).
export CONTENT_EXTRACTION_ENGINE=external
export EXTERNAL_DOCUMENT_LOADER_URL="http://127.0.0.1:8001"
export EXTERNAL_DOCUMENT_LOADER_API_KEY="$GATEWAY_API_KEY"
export BYPASS_EMBEDDING_AND_RETRIEVAL=true
# Memories embed with a local CPU model (path set in the DB by apply_webui_settings.py); never fetch from HF.
export RAG_EMBEDDING_MODEL_AUTO_UPDATE=false
export RAG_FILE_MAX_SIZE=25
export RAG_FILE_MAX_COUNT=5
# No FILE_IMAGE_COMPRESSION_*: the gateway downscales images by area (see apply_webui_settings.py).
export ENABLE_COMMUNITY_SHARING=false
export ENABLE_FOLLOW_UP_GENERATION=false
export JWT_EXPIRES_IN=7d
# Web search via local SearXNG (llm-searxng.service); DB values set by scripts/apply_webui_settings.py.
export ENABLE_WEB_SEARCH=true
export WEB_SEARCH_ENGINE=searxng
export SEARXNG_QUERY_URL="http://127.0.0.1:8888/search?q=<query>"
export WEB_SEARCH_RESULT_COUNT=5
export BYPASS_WEB_SEARCH_EMBEDDING_AND_RETRIEVAL=true
export BYPASS_WEB_SEARCH_WEB_LOADER=true
export WEB_FETCH_MAX_CONTENT_LENGTH=24000
export ENABLE_WEBSOCKET_SUPPORT=true            # set false if streaming breaks behind Funnel

# The open-webui launcher script hard-codes the space-containing venv path; call the entry point directly.
# Open WebUI appends " (Open WebUI)" to any custom WEBUI_NAME; set the plain name before the app imports it.
# (Its license allows removing the branding while the deployment has <= 50 users in any 30-day period.)
# Open WebUI appends " (Open WebUI)" to any custom WEBUI_NAME; set the plain name before the app imports it.
# FROM_INIT_PY must be set first (the CLI normally sets it) or open_webui.env resolves the wrong static paths.
# (Its license allows removing the branding while the deployment has <= 50 users in any 30-day period.)
export FROM_INIT_PY=true
# Jarvis source icons (services/webui_patches/jarvis_sources.py): "Searched N sites" favicons for search_web, source
# chips for fetch_url pages, no [1]-style markers in answers. Patches Open WebUI in-process (UVICORN_WORKERS=1).
# Past chats (jarvis_past_chat.py): view_chat returns a read-only transcript, so the model stops redoing old requests.
export JARVIS_PATCHES="$ROOT/services/webui_patches"
exec "$ROOT/envs/webui/bin/python" -c 'import sys, os, open_webui.env as e; e.WEBUI_NAME = os.environ["WEBUI_NAME"]; sys.path.insert(0, os.environ["JARVIS_PATCHES"]); import jarvis_sources, jarvis_past_chat; from open_webui import app; sys.argv = ["open-webui", "serve", "--host", "127.0.0.1", "--port", "8080"]; app()'
