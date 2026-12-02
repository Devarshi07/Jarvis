#!/usr/bin/env python3
"""Apply the hardened Open WebUI settings to its database (persistent config overrides env vars).

Must run while llm-webui is STOPPED. Backs up webui.db first. Prints each change (secrets redacted).
Usage: envs/webui/bin/python scripts/apply_webui_settings.py [--dry-run]
"""
from __future__ import annotations

import json
import shutil
import socket
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path.home() / "llm-inference"
DB = ROOT / "webui-data/webui.db"
ENV = dict(l.split("=", 1) for l in (ROOT / ".env").read_text().splitlines() if "=" in l and not l.startswith("#"))
GW_KEY = ENV["GATEWAY_API_KEY"]

SETTINGS = {
    # route all model traffic through the guardrail gateway (never straight to vLLM)
    "openai.api_base_urls": ["http://127.0.0.1:8001/v1"],
    "openai.api_keys": [GW_KEY],
    # documents: gateway's loader (text + OCR + injection scan); whole document in context (no embedding model)
    "rag.content_extraction_engine": "external",
    "rag.external_document_loader_url": "http://127.0.0.1:8001",
    "rag.external_document_loader_api_key": GW_KEY,
    "rag.bypass_embedding_and_retrieval": True,
    "rag.file.max_size": 25,
    "rag.file.max_count": 5,
    # no browser-side image shrink: it fits images in a 1280x1280 box, so a wide screenshot (1907 px) arrived
    # at ~0.86 MP and small UI text became unreadable. The gateway downscales by AREA to the 1.64 MP vision
    # budget instead (lossless PNG for screenshots), keeping as much detail as vLLM can take.
    "file.image_compression_width": None,
    "file.image_compression_height": None,
    # privacy / attack surface
    "ui.enable_community_sharing": False,      # no publishing chats to openwebui.com
    "auth.jwt_expiry": "7d",                    # sessions expire weekly instead of after 4 weeks
    # GPU budget: skip the extra "follow-up suggestions" generation after every answer
    "task.follow_up.enable": False,
    # web search: self-hosted SearXNG (llm-searxng, 127.0.0.1:8888). In native function calling (the default)
    # the Web Search toggle gives the model search_web (snippets) + fetch_url (page text, capped below).
    "web.search.enable": True,
    "web.search.engine": "searxng",
    "web.search.searxng_query_url": "http://127.0.0.1:8888/search?q=<query>",
    # 8, not 5: on 2026-11-30 a Boston date plan rested on 4 searches x 5 snippets and the model filled gaps from
    # memory. ~100 tokens per extra snippet.
    "web.search.result_count": 8,
    "web.search.concurrent_requests": 2,
    # legacy (non-native) mode would paste whole pages into context; with no embedding model, keep it to snippets
    "web.search.bypass_embedding_and_retrieval": True,
    "web.search.bypass_web_loader": True,
    "web.fetch.max_content_length": 24000,      # ~6K tokens per fetched page, keeps 64K context safe
    # no prompt suggestions under the message box on a new chat (null would mean Open WebUI's built-in list)
    "ui.prompt_suggestions": [],
    # Memory (personalization). Facts about each user are saved in webui.db (memory table) and recalled into
    # every chat as a hidden recall_memories result; the model also gets search_chats/view_chat for earlier
    # conversations. Users can see/edit/delete theirs in Settings -> Personalization -> Memory, or turn it off.
    # Embeddings: saving/recalling a memory embeds its text. The engine had been "openai" at api.openai.com with
    # no key (found 2026-11-30, before any memory existed), so the first saved memory would have sent users'
    # messages to OpenAI on every turn. Now a local CPU model (models/all-MiniLM-L6-v2, ~90 MB, absolute path
    # so Open WebUI never contacts Hugging Face). Documents and web search still bypass embeddings.
    "rag.embedding_engine": "",
    "rag.embedding_model": str(ROOT / "models/all-MiniLM-L6-v2"),
    "rag.openai.api_base_url": "http://127.0.0.1:9/v1",   # unused with engine ""; never a remote host
    "memories.enable": True,
    # The 9B almost never calls add_memory unprompted (only on an explicit "remember ..."), so Open WebUI's
    # background review learns durable facts instead: after every user turn it asks the model for memory
    # operations (add/replace/remove). The gateway runs these with reasoning_effort low (~10 s of GPU) and gives
    # them no concurrency slot (they overlap title generation and the user's next message). Every turn, not
    # every 2nd: 1 in 5 chats has a single turn, and the 9B sometimes says "noted" without calling add_memory.
    "memories.background_review.enable": True,
    "memories.review_interval_turns": 1,
    # Open WebUI's own tasks (title, tags, search queries) inherit thinking and cap at 1000 tokens. Measured
    # 2026-11-30: titles used 989 of 1000 tokens (9 s), tags used all 1000 and returned nothing, every time.
    # Thinking off: ~2 s and correct. Non-empty params replace the default {"max_tokens": 1000}, so keep it.
    "task.model.params": {"max_tokens": 1000, "reasoning_effort": "none"},
}
SECRET = {"openai.api_keys", "rag.external_document_loader_api_key"}

# Per-model defaults (model table). The system prompt gives the model today's date (Open WebUI fills the
# {{...}} variables per request) and tells it how to use search results; without it the 9B trusts stale
# snippets ("3.14.0 is the latest") instead of opening the page.
SYSTEM_PROMPT = (
    "You are Jarvis, a helpful AI assistant. "
    "Today is {{CURRENT_WEEKDAY}}, {{CURRENT_DATE}}. "
    "When you use web search: results are snippets and may be stale or incomplete. For facts that change over "
    "time (latest versions, prices, news, dates), compare all results, prefer the newest and most official "
    "source, and call fetch_url on it before answering if the snippets are unclear. "
    # The user wants sources as icons beside the answer, not Perplexity-style inline links or [1] markers:
    # services/webui_patches/jarvis_sources.py shows searched sites and opened pages as source icons.
    "Do not put links or [1]-style citation markers in your answer: the app already shows the sites you "
    "searched and the pages you opened as source icons next to your reply. "
    "Never claim something does not exist only because a snippet did not mention it. "
    # Added 2026-11-30 after a Boston date plan (4 searches, 0 pages opened) suggested swan boats and beaches in
    # late November, called a French-Cambodian restaurant "Italian", and turned "ask her to be my girlfriend"
    # into a marriage proposal with a ring.
    "When you recommend specific places, events, restaurants or activities: make sure each one fits today's "
    "date and season (seasonal closures, weather, holiday events happening now), call fetch_url on at least "
    "one or two of the most relevant results before writing a plan, and only state details about a place "
    "(cuisine, prices, hours, what it is) that a source you read actually says; otherwise tell the user to "
    "check it. Stick to what the user actually asked for and do not assume a bigger occasion or plans they "
    "did not mention. "
    # Added 2026-11-30 after a resume chat: thinking was on (effort high) but each step got 1-3 sentences.
    # Asked to summarize an old chat, the model opened it with view_chat, read the old chat's last request
    # ("recompile the resume") as the current one and redid it; the first resume had placeholder contact
    # details instead of the ones in the attached PDF. The user: "it should think about it".
    "Think before you act, and match how long you think to the task. Small talk and simple facts need only a "
    "moment. Anything with several steps, the user's files or past chats, documents (resumes, letters, "
    "LaTeX), code, math or plans needs real thinking: first restate exactly what the user's latest message "
    "asks for, then plan the steps, and after every tool result check that it serves that request before "
    "taking the next step. If the user attached a file, read it before writing anything based on it. "
    "Before your final answer, check it against your sources: every name, date, number, link, contact "
    "detail and school must come from the user's messages, their files or a page you read. Never invent or "
    "guess personal details; if something is missing, ask. A slower correct answer is better than a fast "
    "wrong one. "
    "Past chats you open with search_chats or view_chat are records of finished conversations: the requests "
    "in them were already handled, so do not redo them. Use them only as information for the user's latest "
    "message."
)
MODEL_PARAMS = {"qwen3.5-9b": {"system": SYSTEM_PROMPT}}
# Web Search toggle on by default in new chats: search_web/fetch_url are only offered to the model when the
# chat's toggle is on, and with it off the model says "I can't browse". It still decides when to search.
MODEL_META = {"qwen3.5-9b": {"defaultFeatureIds": ["web_search"], "suggestion_prompts": []}}  # [] = none
# Display name in the chat UI. The model id (qwen3.5-9b) stays: API keys and scripts use it.
MODEL_NAMES = {"qwen3.5-9b": "Jarvis"}


def webui_running() -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", 8080)) == 0


def main() -> int:
    dry = "--dry-run" in sys.argv
    if webui_running() and not dry:
        print("refusing: Open WebUI is running on :8080 (stop llm-webui first)")
        return 1
    if not dry:
        backup = DB.with_name(f"webui.db.bak-{time.strftime('%Y%m%d-%H%M%S')}")
        shutil.copy2(DB, backup)
        print(f"backup: {backup}")
    con = sqlite3.connect(DB)
    current = dict(con.execute("select key, value from config"))
    for key, value in SETTINGS.items():
        new = json.dumps(value)
        old = current.get(key)
        show = (lambda v: "<redacted>") if key in SECRET else (lambda v: v)
        if old == new:
            print(f"  = {key} unchanged")
            continue
        print(f"  {'(dry) ' if dry else ''}{key}: {show(old)} -> {show(new)}")
        if not dry:
            if old is None:
                con.execute("insert into config (key, value, updated_at) values (?, ?, ?)", (key, new, int(time.time())))
            else:
                con.execute("update config set value = ?, updated_at = ? where key = ?", (new, int(time.time()), key))
    for model_id, params in MODEL_PARAMS.items():
        row = con.execute("select params from model where id = ?", (model_id,)).fetchone()
        if row is None:
            print(f"  ! model {model_id} not in DB (open Admin -> Models once), skipped")
            continue
        cur = json.loads(row[0] or "{}")
        changed = {k: v for k, v in params.items() if cur.get(k) != v}
        for k, v in changed.items():
            print(f"  {'(dry) ' if dry else ''}model {model_id} params.{k}: {cur.get(k)!r:.60} -> {v!r:.60}")
        if changed and not dry:
            con.execute("update model set params = ?, updated_at = ? where id = ?",
                        (json.dumps({**cur, **changed}), int(time.time()), model_id))
    for model_id, meta in MODEL_META.items():
        row = con.execute("select meta from model where id = ?", (model_id,)).fetchone()
        if row is None:
            continue
        cur = json.loads(row[0] or "{}")
        changed = {k: v for k, v in meta.items() if cur.get(k) != v}
        for k, v in changed.items():
            print(f"  {'(dry) ' if dry else ''}model {model_id} meta.{k}: {cur.get(k)!r} -> {v!r}")
        if changed and not dry:
            con.execute("update model set meta = ?, updated_at = ? where id = ?",
                        (json.dumps({**cur, **changed}), int(time.time()), model_id))
    for model_id, name in MODEL_NAMES.items():
        row = con.execute("select name from model where id = ?", (model_id,)).fetchone()
        if row and row[0] != name:
            print(f"  {'(dry) ' if dry else ''}model {model_id} name: {row[0]!r} -> {name!r}")
            if not dry:
                con.execute("update model set name = ?, updated_at = ? where id = ?", (name, int(time.time()), model_id))
    if not dry:
        con.commit()
    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
