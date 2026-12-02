"""Decode GEMV bandwidth per matrix type (batch 1), with the tuned default tile configs."""
import os
import sys

import torch
import triton

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm_inkgguf import dp4a as D  # noqa: E402
from vllm_inkgguf.gguf_tensors import GGUFFile  # noqa: E402

GG = os.environ.get("GGUF", os.path.join(os.path.dirname(__file__),
                    "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf"))
f = GGUFFile(GG)
dev = "cuda"
# flush L2 between runs: the real decode never finds these weights in L2
flush = torch.empty(64 << 20, dtype=torch.uint8, device=dev)


def bench(fn):
    def run():
        flush.zero_()
        fn()
    t_flush = triton.testing.do_bench(lambda: flush.zero_(), warmup=5, rep=50)
    return (triton.testing.do_bench(run, warmup=5, rep=50) - t_flush) * 1e3


rows = []
for name, moe in [("blk.9.ffn_gate_up_exps.weight", True), ("blk.9.ffn_down_exps.weight", True),
                  ("blk.2.ffn_gate_up_exps.weight", True), ("blk.11.attn_q.weight", False),
                  ("blk.11.attn_output.weight", False), ("output.weight", False)]:
    w = f.qweight(name).to(dev)
    x = torch.randn(1, w.k, device=dev, dtype=torch.bfloat16)
    xq = D.quantize_q8(x)
    if moe:
        ids = torch.randperm(w.num_experts, device=dev)[:8].int()
        out = torch.empty(8, w.n, device=dev, dtype=torch.bfloat16)
        nbytes = 8 * w.nbytes() / w.num_experts
        fn = lambda: D.gemv_q8(xq, w, out, rows=8, ids=ids, topk=8, gather=True)  # noqa: E731
    else:
        out = torch.empty(1, w.n, device=dev, dtype=torch.bfloat16)
        nbytes = w.nbytes()
        fn = lambda: D.gemv_q8(xq, w, out, rows=1)  # noqa: E731
    us = bench(fn)
    print(f"{name:34s} kind {w.kind} n {w.n:6d} k {w.k}: {nbytes / 2**20:7.2f} MiB in {us:7.1f} us "
          f"-> {nbytes / us / 1e3:6.1f} GB/s", flush=True)
big = torch.empty(512 << 20, dtype=torch.uint8, device=dev)
dst = torch.empty_like(big)
us = triton.testing.do_bench(lambda: dst.copy_(big), warmup=5, rep=30) * 1e3
print(f"device copy (read+write): {2 * big.numel() / us / 1e3:.0f} GB/s")
