"""Split-K skinny GEMM for small BF16 projections at decode batch sizes: y[M, N] = x[M, K] @ W[N, K]^T.

Target: Qwen3.5 GDN `in_proj_ba` (N = 2 x num_v_heads = 64, K = hidden = 4096), called 24 times
per decode step with M = tokens in the step (1-12 with MTP and 3 users). cuBLAS picks a 4-CTA
kernel for it (65 us for 512 KB; measured 2026-11-30) that runs beside the in_proj_qkvz Marlin
GEMM and slows it by ~22 us per layer.

Two launches, both CUDA-graph safe (no host sync, no data-dependent grid):
  1. `_splitk_partial`: grid (N / BLOCK_N, SPLIT_K). Each program reads one [BLOCK_N, K / SPLIT_K]
     slice of W once and every row of x for that K range, and writes an fp32 partial
     [BLOCK_M, BLOCK_N]. With the defaults (BLOCK_N 16, SPLIT_K 16) that is 64 programs of 8 KB
     of W each, so the 512 KB read is spread over every SM instead of 4.
  2. `_splitk_reduce`: sums the SPLIT_K partials in a fixed order and rounds once to the output
     dtype. Deterministic (no atomics), and the result differs from cuBLAS only by fp32
     summation order (a bf16 ulp at most).

M is a runtime argument, padded to BLOCK_M = 16 inside the kernel (tl.dot needs 16 rows), so one
compiled kernel serves every decode batch size; larger M (prefill chunks) goes back to cuBLAS in
the plugin.
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

# Triton's CPU interpreter multiplies bf16 bit patterns as integers in tl.dot, so CPU tests run
# the dot in fp32; on the GPU it is bf16 x bf16 -> fp32 on tensor cores.
_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"

BLOCK_M = 16


@triton.jit
def _splitk_partial(
    x_ptr, w_ptr, part_ptr,
    M, N, K,
    stride_xm, stride_wn,
    K_PER_SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    DOT_FP32: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_ok = offs_m < M
    n_ok = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    k_base = pid_k * K_PER_SPLIT
    for kk in tl.static_range(0, K_PER_SPLIT, BLOCK_K):
        offs_k = k_base + kk + tl.arange(0, BLOCK_K)
        k_ok = offs_k < K
        x = tl.load(x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                    mask=m_ok[:, None] & k_ok[None, :], other=0.0)
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
                    mask=n_ok[:, None] & k_ok[None, :], other=0.0)
        if DOT_FP32:
            acc += tl.dot(x.to(tl.float32), tl.trans(w.to(tl.float32)))
        else:
            acc += tl.dot(x, tl.trans(w))
    # part layout [SPLIT_K, BLOCK_M, N]: padded rows are written too (zeros), so the reduce
    # kernel never needs M.
    p = part_ptr + pid_k * BLOCK_M * N + offs_m[:, None] * N + offs_n[None, :]
    tl.store(p, acc, mask=n_ok[None, :])


@triton.jit
def _splitk_reduce(
    part_ptr, y_ptr,
    M, N, stride_ym,
    SPLIT_K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(part_ptr + s * BLOCK_M * N + offs_m[:, None] * N + offs_n[None, :],
                       mask=n_ok[None, :], other=0.0)
    tl.store(y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
             acc.to(y_ptr.dtype.element_ty), mask=(offs_m < M)[:, None] & n_ok[None, :])


def skinny_gemm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    split_k: int = 16,
    block_n: int = 16,
    block_k: int = 128,
    num_warps: int = 4,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """x [M, K] (M <= 16, unit stride on K), weight [N, K] contiguous -> [M, N] in x.dtype."""
    M, K = x.shape
    N, Kw = weight.shape
    if Kw != K or M > BLOCK_M or M < 1:
        raise ValueError(f"skinny_gemm: bad shapes x {tuple(x.shape)} w {tuple(weight.shape)}")
    if x.stride(1) != 1 or not weight.is_contiguous():
        raise ValueError("skinny_gemm: x needs unit stride on K and weight must be contiguous")
    if K % split_k:
        raise ValueError(f"skinny_gemm: K={K} not divisible by split_k={split_k}")
    k_per_split = K // split_k
    block_k = min(block_k, k_per_split)
    if k_per_split % block_k:
        raise ValueError(f"skinny_gemm: K/split_k={k_per_split} not a multiple of block_k={block_k}")
    part = torch.empty((split_k, BLOCK_M, N), dtype=torch.float32, device=x.device)
    if out is None:
        out = torch.empty((M, N), dtype=x.dtype, device=x.device)
    grid_n = triton.cdiv(N, block_n)
    _splitk_partial[(grid_n, split_k)](
        x, weight, part, M, N, K, x.stride(0), weight.stride(0),
        K_PER_SPLIT=k_per_split, BLOCK_M=BLOCK_M, BLOCK_N=block_n, BLOCK_K=block_k,
        DOT_FP32=_INTERPRET, num_warps=num_warps,
    )
    _splitk_reduce[(grid_n,)](
        part, out, M, N, out.stride(0),
        SPLIT_K=split_k, BLOCK_M=BLOCK_M, BLOCK_N=block_n, num_warps=num_warps,
    )
    return out
