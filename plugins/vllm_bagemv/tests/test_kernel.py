#!/usr/bin/env python3
"""vllm_bagemv tests. CPU (default): Triton interpreter, fp32 dots. --cuda: real GPU kernel.

    TRITON_INTERPRET=1 envs/vllm/bin/python plugins/vllm_bagemv/tests/test_kernel.py
    envs/vllm/bin/python plugins/vllm_bagemv/tests/test_kernel.py --cuda      # in a GPU window
"""
from __future__ import annotations

import argparse
import os
import sys
import types
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--cuda", action="store_true")
args = ap.parse_args()
if not args.cuda:
    os.environ["TRITON_INTERPRET"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from vllm_bagemv import wrap_module  # noqa: E402
from vllm_bagemv.kernel import skinny_gemm  # noqa: E402

dev = "cuda" if args.cuda else "cpu"
torch.manual_seed(0)
fails = 0


def check(name, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    fails += not ok


# --- kernel vs fp32 reference -------------------------------------------------------------
cases = [
    # (M, N, K, split_k, block_n, block_k)
    (1, 64, 4096, 16, 16, 128),   # production shape, 1 token
    (2, 64, 4096, 16, 16, 128),   # 1 user + MTP k=1
    (6, 64, 4096, 16, 16, 128),   # 3 users + MTP k=1
    (12, 64, 4096, 16, 16, 128),  # largest captured decode graph
    (16, 64, 4096, 16, 16, 128),
    (3, 64, 4096, 32, 32, 128),   # other tilings
    (5, 64, 4096, 8, 64, 256),
    (7, 48, 1024, 4, 16, 64),     # N not a multiple of block_n, small K
    (4, 64, 4096, 16, 16, 512),   # block_k clamps to K/split_k
]
for M, N, K, sk, bn, bk in cases:
    x = torch.randn(M, K, dtype=torch.bfloat16, device=dev)
    w = (torch.randn(N, K, dtype=torch.bfloat16, device=dev) * 0.02)
    ref = (x.float() @ w.float().t())
    y = skinny_gemm(x, w, split_k=sk, block_n=bn, block_k=bk)
    rel = ((y.float() - ref).abs().max() / ref.abs().max()).item()
    tol = 1e-2 if args.cuda else 8e-3  # one bf16 rounding of the output (2^-8 relative)
    check(f"M={M} N={N} K={K} split_k={sk} block_n={bn} block_k={bk}", rel < tol and y.shape == (M, N)
          and y.dtype == x.dtype, f"rel {rel:.2e}")

# Strided x (a column slice of a wider buffer, as some callers pass) with unit K stride.
big = torch.randn(4, 4096 + 128, dtype=torch.bfloat16, device=dev)
x = big[:, :4096]
w = torch.randn(64, 4096, dtype=torch.bfloat16, device=dev) * 0.02
rel = ((skinny_gemm(x, w).float() - x.float() @ w.float().t()).abs().max()
       / (x.float() @ w.float().t()).abs().max()).item()
check("row stride != K", rel < 1e-2, f"rel {rel:.2e}")

# Bad inputs raise (the plugin turns that into a cuBLAS fallback).
for name, xx in (("M=17", torch.randn(17, 4096, dtype=torch.bfloat16, device=dev)),
                 ("K mismatch", torch.randn(2, 2048, dtype=torch.bfloat16, device=dev))):
    try:
        skinny_gemm(xx, w)
        check(f"rejects {name}", False)
    except ValueError:
        check(f"rejects {name}", True)


# --- wrapper routing ------------------------------------------------------------------------
class FakeLinear(torch.nn.Module):
    """Stands in for vLLM's MergedColumnParallelLinear: forward returns (out, bias)."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(64, 4096, dtype=torch.bfloat16, device=dev) * 0.02,
                                         requires_grad=False)
        self.bias = None
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return torch.nn.functional.linear(x.to(self.weight.dtype), self.weight), None


lin = FakeLinear()
wrap_module(lin)
for M, expect_triton in ((1, True), (6, True), (16, True), (17, False), (2048, False)):
    lin.calls = 0
    x = torch.randn(M, 4096, dtype=torch.bfloat16, device=dev)
    out, b = lin(x)
    ok = b is None and out.shape == (M, 64) and (lin.calls == 0) == expect_triton
    check(f"routing M={M} -> {'triton' if expect_triton else 'cuBLAS'}", ok, f"orig calls {lin.calls}")
lin.calls = 0
lin(torch.randn(3, 4096, dtype=torch.float32, device=dev))
check("dtype mismatch -> cuBLAS", lin.calls == 1)
lin.calls = 0
lin(torch.randn(4096, 3, dtype=torch.bfloat16, device=dev).t())
check("non-unit K stride -> cuBLAS", lin.calls == 1)
wrap_module(lin)
check("wrap is idempotent", getattr(lin.forward, "__wrapped__", None) is not None
      and not getattr(lin.forward.__wrapped__, "_bagemv", False))

# A kernel error disables the fast path for the process instead of raising.
import vllm_bagemv.kernel as K  # noqa: E402

lin2 = FakeLinear()
real = K.skinny_gemm


def boom(*a, **k):
    raise RuntimeError("simulated compile error")


import vllm_bagemv as P  # noqa: E402

sys.modules["vllm_bagemv.kernel"].skinny_gemm = boom
wrap_module(lin2)  # binds the (broken) kernel
out, _ = lin2(torch.randn(2, 4096, dtype=torch.bfloat16, device=dev))
out2, _ = lin2(torch.randn(2, 4096, dtype=torch.bfloat16, device=dev))
check("kernel error -> logged once, cuBLAS afterwards", lin2.calls == 2 and out.shape == (2, 64))
sys.modules["vllm_bagemv.kernel"].skinny_gemm = real

# install(): only *.in_proj_ba modules with an unquantized method are wrapped.
model = torch.nn.Module()
model.layers = torch.nn.ModuleList()
for i in range(3):
    layer = torch.nn.Module()
    layer.linear_attn = torch.nn.Module()
    ba = FakeLinear()
    ba.quant_method = type("UnquantizedLinearMethod", (), {})()
    layer.linear_attn.in_proj_ba = ba
    other = FakeLinear()
    other.quant_method = type("UnquantizedLinearMethod", (), {})()
    layer.linear_attn.out_proj = other
    model.layers.append(layer)
quant = FakeLinear()
quant.quant_method = type("CompressedTensorsLinearMethod", (), {})()
model.layers[2].linear_attn.in_proj_ba = quant
n = P.install(model)
check("install wraps only unquantized in_proj_ba", n == 2
      and getattr(model.layers[0].linear_attn.in_proj_ba.forward, "_bagemv", False)
      and not getattr(model.layers[0].linear_attn.out_proj.forward, "_bagemv", False)
      and not getattr(model.layers[2].linear_attn.in_proj_ba.forward, "_bagemv", False), f"wrapped {n}")

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)
