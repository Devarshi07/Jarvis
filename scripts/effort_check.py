"""Check the effort levels end to end: key service -> gateway (reasoning_effort -> thinking budget) -> vLLM.

    envs/gateway/bin/python scripts/effort_check.py [--base http://127.0.0.1:8002]

Creates a throwaway named key for the first admin, sends one puzzle per level, and checks how many thinking
tokens each level used. Deletes the key afterwards and never prints it.
"""
from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(os.environ.get("LLM_ROOT", Path.home() / "llm-inference"))
sys.path.insert(0, str(ROOT / "services" / "api_keys"))
import store  # noqa: E402

# Long enough that unlimited thinking clearly exceeds the low budget.
PUZZLE = ("Five people (A, B, C, D, E) sit in a row. A is not at either end. B sits immediately right of C. "
          "D is somewhere left of A. E is not next to B. List every valid seating from left to right, "
          "and explain briefly why each is valid.")
LEVELS = {"none": (0, 0), "low": (1, 1024), "medium": (1, 4096), "high": (1, None)}   # (min, max) thinking tokens
SLACK = 4        # MTP speculative decoding can overshoot the budget by a token or two


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="http://127.0.0.1:8002")
    a = p.parse_args()
    con = sqlite3.connect(f"file:{store.WEBUI_DB}?mode=ro", uri=True)
    uid = con.execute("SELECT id FROM \"user\" WHERE role='admin' ORDER BY created_at LIMIT 1").fetchone()[0]
    key, row = store.create(uid, f"effort-check-{int(time.time())}", "7")
    fails = 0
    try:
        c = httpx.Client(base_url=a.base, timeout=600, headers={"Authorization": f"Bearer {key}"})
        print(f"Effort check against {a.base}")
        bad = c.post("/v1/chat/completions", json={"model": "qwen3.5-9b", "reasoning_effort": "max",
                                                   "messages": [{"role": "user", "content": "hi"}]})
        ok = bad.status_code == 400
        fails += not ok
        print(f"  {'PASS' if ok else 'FAIL'} invalid reasoning_effort rejected ({bad.status_code})")
        for level, (lo, hi) in LEVELS.items():
            t0 = time.time()
            r = c.post("/v1/chat/completions", json={"model": "qwen3.5-9b", "reasoning_effort": level,
                                                     "messages": [{"role": "user", "content": PUZZLE}]})
            secs = time.time() - t0
            if r.status_code != 200:
                fails += 1
                print(f"  FAIL {level:6} HTTP {r.status_code} {r.text[:200]}")
                continue
            d = r.json()
            u = d.get("usage", {})
            think = (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            answer = (d["choices"][0]["message"].get("content") or "").strip()
            ok = think >= lo and (hi is None or think <= hi + SLACK) and len(answer) > 20
            fails += not ok
            print(f"  {'PASS' if ok else 'FAIL'} {level:6} thinking {think:5} tok (allowed {lo}-{hi if hi else 'unlimited'}), "
                  f"answer {u.get('completion_tokens', 0) - think:4} tok, {secs:5.1f}s, finish={d['choices'][0]['finish_reason']}")
    finally:
        with sqlite3.connect(store.DB_PATH) as w:
            w.execute("DELETE FROM keys WHERE id=?", (row["id"],))
    h = httpx.get("http://127.0.0.1:8001/health", timeout=10).json()
    ok = h.get("vllm") and h.get("serving") == "primary"
    fails += not ok
    print(f"  {'PASS' if ok else 'FAIL'} gateway health {h}")
    print("ALL PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
