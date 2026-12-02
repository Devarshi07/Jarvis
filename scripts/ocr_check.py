"""OCR accuracy check: send a screenshot with known text through key service -> gateway -> vLLM and score it.

    envs/gateway/bin/python scripts/ocr_check.py IMAGE --expect "string one" --expect "string two" [--runs 3]
                                                       [--no-instruction]

Scores each run by how many expected strings appear verbatim, and flags any CJK characters (the model inventing
Chinese for icons). Uses a throwaway key for the first admin, deleted afterwards. Fast mode (no thinking).
"""
from __future__ import annotations

import argparse
import base64
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(os.environ.get("LLM_ROOT", Path.home() / "llm-inference"))
sys.path.insert(0, str(ROOT / "services" / "api_keys"))
import store  # noqa: E402

# Same wording as the qwen3.5-9b system prompt in Open WebUI (API calls don't get that prompt automatically).
INSTRUCTION = ("When reading text from an image (OCR, transcribing a screenshot or document): copy the text exactly as "
               "written, character by character, including digits, URLs, IDs, paths and punctuation. Do not translate, "
               "correct or complete it, and keep the original language. Icons, emoji, buttons and pictures are not text: "
               "skip them, or describe them in [brackets]. If a character or word is unreadable, write [unclear] instead "
               "of guessing.")
CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("image")
    p.add_argument("--expect", action="append", default=[])
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--no-instruction", action="store_true")
    p.add_argument("--base", default="http://127.0.0.1:8002")
    p.add_argument("--temperature", type=float, help="override sampling temperature (default: model default)")
    p.add_argument("--dump", help="write each run's text to this file prefix")
    a = p.parse_args()
    data = Path(a.image).read_bytes()
    mime = "image/png" if data[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
    url = f"data:{mime};base64," + base64.b64encode(data).decode()
    con = sqlite3.connect(f"file:{store.WEBUI_DB}?mode=ro", uri=True)
    uid = con.execute("SELECT id FROM \"user\" WHERE role='admin' ORDER BY created_at LIMIT 1").fetchone()[0]
    key, row = store.create(uid, f"ocr-check-{int(time.time())}", "7")
    try:
        c = httpx.Client(base_url=a.base, timeout=300, headers={"Authorization": f"Bearer {key}"})
        msgs = [] if a.no_instruction else [{"role": "system", "content": INSTRUCTION}]
        msgs.append({"role": "user", "content": [
            {"type": "text", "text": "Transcribe all the text in this screenshot."},
            {"type": "image_url", "image_url": {"url": url}}]})
        totals = []
        for i in range(a.runs):
            req = {"model": "qwen3.5-9b", "reasoning_effort": "none", "max_tokens": 2048, "messages": msgs}
            if a.temperature is not None:
                req["temperature"] = a.temperature
            r = c.post("/v1/chat/completions", json=req)
            if r.status_code != 200:
                print(f"run {i + 1}: HTTP {r.status_code} {r.text[:200]}")
                continue
            text = r.json()["choices"][0]["message"]["content"] or ""
            if a.dump:
                Path(f"{a.dump}{i + 1}.txt").write_text(text)
            hits = [e for e in a.expect if e in text]
            miss = [e for e in a.expect if e not in text]
            cjk = CJK.findall(text)
            totals.append((len(hits), len(cjk)))
            print(f"run {i + 1}: {len(hits)}/{len(a.expect)} exact, CJK chars: {len(cjk)} {''.join(cjk)[:20]}"
                  + (f"  missing: {miss}" if miss else ""))
        if totals:
            print(f"mean exact {sum(h for h, _ in totals) / len(totals):.1f}/{len(a.expect)}, "
                  f"runs with CJK: {sum(1 for _, c_ in totals if c_)}/{len(totals)}")
    finally:
        with sqlite3.connect(store.DB_PATH) as w:
            w.execute("DELETE FROM keys WHERE id=?", (row["id"],))


if __name__ == "__main__":
    main()
