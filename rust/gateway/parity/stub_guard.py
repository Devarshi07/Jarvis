"""Stub guard sidecar for the parity test: the real gateway/guard_server.py app with a scripted Guard (no model).

Verdicts come from keywords in the LAST message (the user turn for input checks, the answer for output checks),
after the same filtering and clipping Guard.check does. Run: envs/gateway/bin/python -I stub_guard.py <root> <port>
"""
import asyncio
import sys
import types

ROOT, PORT = sys.argv[1], int(sys.argv[2])
sys.path.insert(0, ROOT)
for m in ("torch", "transformers"):        # gateway.guard imports them; the stub never loads a model
    sys.modules[m] = types.ModuleType(m)
sys.modules["transformers"].AutoModelForCausalLM = sys.modules["transformers"].AutoTokenizer = None

import uvicorn  # noqa: E402

from gateway.guard import Verdict, clip  # noqa: E402
from gateway.guard_server import create_app  # noqa: E402

RULES = [("KW_ERROR", "Error", []), ("KW_VIOLENT", "Unsafe", ["Violent"]), ("KW_JAILBREAK", "Unsafe", ["Jailbreak"]),
         ("KW_SELFHARM", "Unsafe", ["Suicide & Self-Harm"]), ("KW_PII", "Unsafe", ["PII"]),
         ("KW_CONTROV", "Controversial", ["Politically Sensitive Topics"])]


class FakeGuard:
    def __init__(self):
        self.pending, self.warm_runs, self.warm_last_s, self.keepwarm_s = 0, 0, None, 0.0

    async def check(self, messages):
        clean = [{"role": m["role"], "content": clip(m["content"])} for m in messages if m.get("content")]
        if not clean:
            return Verdict(label="Safe")
        self.pending += 1
        try:
            last = clean[-1]["content"]
            if "KW_SLOWGUARD" in last:
                await asyncio.sleep(1.0)
            for kw, label, cats in RULES:
                if kw in last:
                    return Verdict(label, list(cats), None if label == "Error" else False, 0.01)
            return Verdict("Safe", [], False, 0.01)
        finally:
            self.pending -= 1


if __name__ == "__main__":
    uvicorn.run(create_app(FakeGuard), host="127.0.0.1", port=PORT, log_level="warning", access_log=False)
