#!/usr/bin/env python3
"""GPU micro-benchmark for the in_proj_ba GEMM (run in a GPU window; needs the GPU to itself).

Times 24 back-to-back calls (one decode step's worth) inside a CUDA graph, for each M:
  * cuBLAS F.linear (what production runs today)
  * our split-K Triton kernel over a small grid of tilings
  * vLLM's CuTe-DSL skinny GEMM with a few hand-picked configs (no sm_120 plan ships)
and checks each result against fp32. Also times the same 24 calls overlapped with a
Marlin-sized "qkvz" BF16 GEMV on a second stream, which is how vLLM schedules it.

    envs/vllm/bin/python plugins/vllm_bagemv/bench.py --m 1 2 4 6 12
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vllm_bagemv.kernel import skinny_gemm  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--m", type=int, nargs="+", default=[1, 2, 4, 6, 12])
ap.add_argument("--n", type=int, default=64)
ap.add_argument("--k", type=int, default=4096)
ap.add_argument("--layers", type=int, default=24)
ap.add_argument("--iters", type=int, default=200)
a = ap.parse_args()
dev = torch.device("cuda")
torch.manual_seed(0)

W = [torch.randn(a.n, a.k, dtype=torch.bfloat16, device=dev) * 0.02 for _ in range(a.layers)]
# A stand-in for the concurrent in_proj_qkvz read (~27 MB per layer); BF16 GEMV of the same bytes.
QKVZ = torch.randn(3264, a.k, dtype=torch.bfloat16, device=dev)


def graph_time(fn, overlap: bool = False) -> float:
    side = torch.cuda.Stream()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        if overlap:
            # aux-first order like vLLM's execute_in_parallel: ba on the side stream, qkvz on main
            ev0, ev1 = torch.cuda.Event(), torch.cuda.Event()
            ev0.record()
            side.wait_event(ev0)
            with torch.cuda.stream(side):
                fn()
                ev1.record(side)
            for _ in range(a.layers):
                torch.nn.functional.linear(XQ, QKVZ)
            torch.cuda.current_stream().wait_event(ev1)
        else:
            fn()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(a.iters):
        g.replay()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) * 1000 / a.iters  # us per step (all layers)


def cute_fn(x, cfg):
    from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import shape_dynamic_skinny_gemm

    return lambda: [shape_dynamic_skinny_gemm(x, w, cfg) for w in W]


def rel_err(y, x, w):
    ref = x.float() @ w.float().t()
    return ((y.float() - ref).abs().max() / ref.abs().max()).item()


print(f"N={a.n} K={a.k}, {a.layers} calls per step; times are us per step (graph replay)")
print(f"{'M':>3} {'backend':40s} {'alone':>9} {'+qkvz overlap':>14} {'rel err':>9}")
for M in a.m:
    x = torch.randn(M, a.k, dtype=torch.bfloat16, device=dev)
    XQ = torch.randn(M, a.k, dtype=torch.bfloat16, device=dev)
    qkvz_alone = graph_time(lambda: [torch.nn.functional.linear(XQ, QKVZ) for _ in range(a.layers)])
    print(f"{M:3d} {'(qkvz GEMV alone, reference)':40s} {qkvz_alone:9.1f}")
    rows = [("cuBLAS F.linear", lambda: [torch.nn.functional.linear(x, w) for w in W],
             torch.nn.functional.linear(x, W[0]))]
    for sk, bn, bk, nw in itertools.product((8, 16, 32), (16, 32, 64), (128, 256), (4,)):
        if a.k % sk or (a.k // sk) % min(bk, a.k // sk):
            continue
        kn = dict(split_k=sk, block_n=bn, block_k=bk, num_warps=nw)
        try:
            y = skinny_gemm(x, W[0], **kn)
        except Exception as ex:  # a tiling Triton can't build is just skipped
            print(f"    skip triton {kn}: {ex}")
            continue
        rows.append((f"triton sk={sk} bn={bn} bk={bk} w={nw}",
                     (lambda kn=kn: [skinny_gemm(x, w, **kn) for w in W]), y))
    try:
        from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
            SkinnyGemmConfig, shape_dynamic_skinny_gemm)
        if shape_dynamic_skinny_gemm.is_available():
            for bs, opb, ku, vw in ((32, 1, 4, 4), (64, 1, 4, 2), (64, 2, 2, 8), (128, 1, 2, 8)):
                cfg = SkinnyGemmConfig(M, bs, opb, k_unroll=ku, vector_width=vw, static_k=a.k)
                try:
                    y = shape_dynamic_skinny_gemm(x, W[0], cfg)
                    rows.append((f"cute bs={bs} opb={opb} ku={ku} vw={vw}", cute_fn(x, cfg), y))
                except Exception as ex:
                    print(f"    skip cute {cfg}: {type(ex).__name__}: {str(ex)[:80]}")
    except ImportError as ex:
        print(f"    cute unavailable: {ex}")
    for name, fn, y in rows:
        t = graph_time(fn)
        to = graph_time(fn, overlap=True)
        print(f"{M:3d} {name:40s} {t:9.1f} {to:14.1f} {rel_err(y, x, W[0]):9.2e}")
