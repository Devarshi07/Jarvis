#!/usr/bin/env python3
"""Where does a decode step's GPU time go? (needs a vLLM server started with the torch profiler)

Start the server under test in a GPU window, e.g.:
    scripts/serve.sh config/candidate-q9h-128k.yaml \
      --profiler-config '{"profiler": "torch", "torch_profiler_dir": "logs/profile/128k",
                          "torch_profiler_with_stack": false, "active_iterations": 80}'
Then:
    envs/vllm/bin/python scripts/profile_decode.py --dir logs/profile/128k [--context 65536]

It sends one warm-up, starts the profiler, runs one decode-heavy request (short prompt by default,
or a --context-token filler prompt so attention reads a long KV cache), stops the profiler, and
groups the GPU kernel time in the newest trace by category:
  weight GEMM/GEMV (Marlin etc.), attention (XQA/FlashInfer), Gated DeltaNet (FLA/conv),
  norms/rope/activations, sampling/logits, copies, other.
That tells us whether a custom FP4 GEMV (weights) or attention kernel is worth writing.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from smoke_test import load_api_key  # noqa: E402

CATS = [
    ("weight GEMM/GEMV", r"marlin|gemm|gemv|cutlass|xmma|wgmma|matmul|_mm_|splitk|nvjet|cublas"),
    ("attention (XQA/FlashInfer)", r"xqa|fmha|flashinfer|batchprefill|batchdecode|attention|mha_|fp4_decode"),
    ("Gated DeltaNet", r"gated_delta|gdn|chunk_|fused_recurrent|recurrent|conv1d|causal_conv|delta_rule|fla_|kkt|solve_tril"),
    ("norm/rope/act/gate", r"rms|norm|rope|rotary|silu|gelu|act_and_mul|sigmoid|gate|elementwise|vectorized|add_|mul_"),
    ("sampling/logits", r"sampl|topk|top_k|top_p|softmax|argmax|logit|gumbel|penalt|sort|cumsum|multinomial"),
    ("copies/memset", r"memcpy|memset|copy|cat_|index|gather|scatter|fill"),
]


def categorize(name: str) -> str:
    low = name.lower()
    for cat, pat in CATS:
        if re.search(pat, low):
            return cat
    return "other"


def newest_trace(d: Path) -> Path:
    files = sorted(d.rglob("*.json*"), key=lambda p: p.stat().st_mtime)
    if not files:
        raise SystemExit(f"no trace files under {d}")
    return files[-1]


def load_events(p: Path) -> list[dict]:
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt") as f:
        return json.load(f).get("traceEvents", [])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--dir", required=True, help="torch_profiler_dir given to the server")
    ap.add_argument("--context", type=int, default=0, help="approx prompt tokens of filler (0 = short prompt)")
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()

    headers = {"Authorization": f"Bearer {load_api_key()}"}
    c = httpx.Client(base_url=a.url, headers=headers, timeout=1800)
    model = c.get("/v1/models").json()["data"][0]["id"]
    filler = ("The quick brown fox jumps over the lazy dog. " * (a.context // 10 + 1)) if a.context else ""
    msgs = [{"role": "user", "content": filler + "Write a 300-word story about a lighthouse."}]
    body = dict(model=model, messages=msgs, max_tokens=a.max_tokens, temperature=0.0,
                chat_template_kwargs={"enable_thinking": False})

    c.post("/v1/chat/completions", json={**body, "max_tokens": 8})  # warm-up (+ prefix cache)
    c.post("/start_profile")
    t0 = time.time()
    r = c.post("/v1/chat/completions", json=body).json()
    dt = time.time() - t0
    c.post("/stop_profile")
    n = r["usage"]["completion_tokens"]
    print(f"request: {r['usage']['prompt_tokens']} prompt tok, {n} output tok, {dt:.2f}s wall")

    time.sleep(5)  # the profiler writes the trace asynchronously
    trace = newest_trace(Path(a.dir))
    ev = [e for e in load_events(trace) if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e]
    by_cat, by_name = defaultdict(float), defaultdict(float)
    for e in ev:
        by_cat[categorize(e["name"])] += e["dur"]
        by_name[e["name"]] += e["dur"]
    total = sum(by_cat.values())
    print(f"trace: {trace}  ({len(ev)} GPU events, {total / 1e3:.1f} ms GPU time)")
    print(f"{'category':<28} {'ms':>9} {'share':>7}")
    for cat, us in sorted(by_cat.items(), key=lambda x: -x[1]):
        print(f"{cat:<28} {us / 1e3:>9.1f} {us / total:>7.1%}")
    print(f"\ntop {a.top} kernels:")
    for name, us in sorted(by_name.items(), key=lambda x: -x[1])[: a.top]:
        print(f"  {us / total:>6.1%}  {categorize(name):<26} {name[:110]}")


if __name__ == "__main__":
    main()
