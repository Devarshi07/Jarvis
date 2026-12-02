"""Run a COPY of the Python gateway for the parity test, with its in-process Guard replaced by a client of the
(stub) guard sidecar, so both gateways see the same verdicts. torch/transformers are never imported.

Env: LLM_ROOT (the copy's root, holding gateway/), GUARD_URL, PORT, plus the gateway's usual variables.
Run: envs/gateway/bin/python -I run_py_gateway.py
"""
import os
import sys
import types

ROOT = os.environ["LLM_ROOT"]
sys.path.insert(0, ROOT)
for m in ("torch", "transformers"):
    sys.modules[m] = types.ModuleType(m)
sys.modules["transformers"].AutoModelForCausalLM = sys.modules["transformers"].AutoTokenizer = None

import httpx  # noqa: E402
import uvicorn  # noqa: E402

import gateway.guard as G  # noqa: E402


class RemoteGuard:
    """Same contract as Guard: check(messages) -> Verdict; any failure -> Verdict("Error")."""

    def __init__(self, path: str, threads: int = 4):
        self.client = httpx.AsyncClient(base_url=os.environ["GUARD_URL"], timeout=None)

    async def check(self, messages):
        try:
            r = await self.client.post("/check", json={"messages": messages})
            r.raise_for_status()
            d = r.json()
            return G.Verdict(d["label"], d["categories"], d["refusal"], d["seconds"])
        except Exception:  # noqa: BLE001
            return G.Verdict(label="Error")


G.Guard = RemoteGuard
import gateway.app  # noqa: E402  (imports the patched Guard)

if __name__ == "__main__":
    uvicorn.run(gateway.app.app, host="127.0.0.1", port=int(os.environ["PORT"]), server_header=False,
                access_log=False, timeout_keep_alive=30, timeout_graceful_shutdown=5, log_level="warning")
