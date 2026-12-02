"""Triton GEMMs straight from GGUF quant blocks (dense and MoE), CUDA-graph safe.

`y[m, n] = sum_k x[m, k] * W[e(m), n, k]` with W dequantized on the fly, 64 K
values at a time, into bf16 tiles fed to `tl.dot` (fp32 accumulation). Decode
and prefill share the kernel: MoE rows come pre-sorted by expert
(`moe_align_block_size`), so a weight tile is read once per BLOCK_M rows.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .gguf_tensors import (
    BLOCK_ELEMS,
    T_IQ1_S,
    T_IQ2_XS,
    T_IQ2_XXS,
    T_IQ4_XS,
    T_Q2_0,
    T_Q4_K,
    QWeight,
    grid_tables,
)

KC = 64  # K values dequantized per step
GEMV_MAX_ROWS = 4  # dense rows handled by the GEMV kernel

_TABLES: dict = {}


def tables(device) -> dict[str, torch.Tensor]:
    key = str(device)
    if key not in _TABLES:
        _TABLES[key] = grid_tables(device)
    return _TABLES[key]


@triton.jit
def _bytes8(lo, hi):
    """[..., G] int32 lo/hi grid words -> [..., G, 8] byte values."""
    j = tl.arange(0, 8)
    w = tl.where((j < 4)[None, None, :], lo[:, :, None], hi[:, :, None])
    return (w >> (8 * (j % 4))[None, None, :]) & 255


@triton.jit
def _signs8(s):
    """[..., G] sign bytes -> [..., G, 8] +-1.0."""
    j = tl.arange(0, 8)
    return (1 - 2 * ((s[:, :, None] >> j[None, None, :]) & 1)).to(tl.float32)


@triton.jit
def _deq(
    KIND: tl.constexpr,
    P0, P1, P2, P3, P4,  # SoA parts (see gguf_tensors.repack_blocks)
    G_IQ2XXS, G_IQ2XS, G_IQ1S, KSIGNS, KVALUES,
    wrow,  # [BN] int64 global weight rows
    wmask,  # [BN] bool
    kc,  # K chunk index (KC=64 values)
    NB: tl.constexpr,  # blocks per row
):
    """fp32 tile [BN, 64] of rows `wrow`, columns [64*kc, 64*kc + 64).

    Codebook types are decoded per group of 8 weights (one grid lookup per
    group), then expanded to the 8 values with shifts."""
    BN: tl.constexpr = wrow.shape[0]
    m2 = wmask[:, None]
    if KIND == 3:  # Q2_0: block of 64 = one chunk, 16 bytes
        blk = wrow * NB + kc
        d = tl.load(P0 + blk, mask=wmask, other=0.0).to(tl.float32)
        b = tl.load(P1 + blk[:, None] * 16 + tl.arange(0, 16)[None, :], mask=m2, other=0).to(tl.int32)
        q = (b[:, :, None] >> (2 * tl.arange(0, 4))[None, None, :]) & 3
        return tl.reshape(d[:, None, None] * (q - 1).to(tl.float32), (BN, 64))
    b = kc // 4  # superblock of 256
    c = kc % 4  # 64-chunk inside it
    blk = wrow * NB + b
    d = tl.load(P0 + blk, mask=wmask, other=0.0).to(tl.float32)
    G = c * 8 + tl.arange(0, 8)  # groups of 8 weights inside the superblock
    ib = G // 4  # sub-block of 32
    l = G % 4
    if KIND == 1:  # IQ2_XXS
        aux0 = tl.load(P1 + blk[:, None] * 16 + (2 * ib)[None, :], mask=m2, other=0)
        aux1 = tl.load(P1 + blk[:, None] * 16 + (2 * ib + 1)[None, :], mask=m2, other=0)
        gi = (aux0 >> (8 * l)[None, :]) & 255
        gv = _bytes8(tl.load(G_IQ2XXS + 2 * gi), tl.load(G_IQ2XXS + 2 * gi + 1)).to(tl.float32)
        sg = _signs8(tl.load(KSIGNS + ((aux1 >> (7 * l)[None, :]) & 127)).to(tl.int32))
        db = d[:, None] * (0.5 + ((aux1 >> 28) & 15).to(tl.float32)) * 0.25
        return tl.reshape(db[:, :, None] * gv * sg, (BN, 64))
    elif KIND == 2:  # IQ2_XS
        q = tl.load(P1 + blk[:, None] * 32 + G[None, :], mask=m2, other=0).to(tl.int32) & 0xFFFF
        gi = q & 511
        gv = _bytes8(tl.load(G_IQ2XS + 2 * gi), tl.load(G_IQ2XS + 2 * gi + 1)).to(tl.float32)
        sg = _signs8(tl.load(KSIGNS + ((q >> 9) & 127)).to(tl.int32))
        sc = tl.load(P2 + blk[:, None] * 8 + ib[None, :], mask=m2, other=0).to(tl.int32)
        ls = (sc >> (4 * ((G // 2) % 2))[None, :]) & 15
        db = d[:, None] * (0.5 + ls.to(tl.float32)) * 0.25
        return tl.reshape(db[:, :, None] * gv * sg, (BN, 64))
    elif KIND == 0:  # IQ1_S
        qs = tl.load(P1 + blk[:, None] * 32 + G[None, :], mask=m2, other=0).to(tl.int32)
        qh = tl.load(P2 + blk[:, None] * 8 + ib[None, :], mask=m2, other=0).to(tl.int32) & 0xFFFF
        gi = qs | (((qh >> (3 * l)[None, :]) & 7) << 8)
        gv = _bytes8(tl.load(G_IQ1S + 2 * gi), tl.load(G_IQ1S + 2 * gi + 1)).to(tl.float32) - 1.0
        dl = d[:, None] * (2 * ((qh >> 12) & 7) + 1).to(tl.float32)
        delta = tl.where((qh & 0x8000) != 0, -0.125, 0.125)
        return tl.reshape(dl[:, :, None] * (gv + delta[:, :, None]), (BN, 64))
    elif KIND == 4:  # Q4_K: chunk c = sub-blocks 2c (low nibbles) and 2c+1 (high nibbles)
        dmin = tl.load(P1 + blk, mask=wmask, other=0.0).to(tl.float32)
        two = 2 * c + tl.arange(0, 2)
        sc = tl.load(P2 + blk[:, None] * 8 + two[None, :], mask=m2, other=0).to(tl.float32)
        mn = tl.load(P3 + blk[:, None] * 8 + two[None, :], mask=m2, other=0).to(tl.float32)
        byte = tl.load(P4 + blk[:, None] * 128 + c * 32 + tl.arange(0, 32)[None, :], mask=m2, other=0).to(tl.int32)
        q = (byte[:, None, :] >> (4 * tl.arange(0, 2))[None, :, None]) & 15  # [BN, 2, 32]
        v = (d[:, None] * sc)[:, :, None] * q.to(tl.float32) - (dmin[:, None] * mn)[:, :, None]
        return tl.reshape(v, (BN, 64))
    else:  # IQ4_XS: chunk c = sub-blocks 2c, 2c+1; each 16 bytes, low nibbles then high
        two = 2 * c + tl.arange(0, 2)
        ls = tl.load(P1 + blk[:, None] * 8 + two[None, :], mask=m2, other=0).to(tl.float32)
        byte = tl.load(
            P2 + blk[:, None, None] * 128 + (two[:, None] * 16 + tl.arange(0, 16)[None, :])[None, :, :],
            mask=wmask[:, None, None], other=0,
        ).to(tl.int32)  # [BN, 2, 16]
        q = (byte[:, :, None, :] >> (4 * tl.arange(0, 2))[None, None, :, None]) & 15  # [BN, 2, 2, 16]
        kv = tl.load(KVALUES + q)
        v = (d[:, None] * ls)[:, :, None, None] * kv
        return tl.reshape(v, (BN, 64))


@triton.jit
def _gguf_gemv_kernel(
    X, Out, EScale,
    P0, P1, P2, P3, P4,
    G_IQ2XXS, G_IQ2XS, G_IQ1S, KSIGNS, KVALUES,
    Ids,  # MoE: [rows] expert of each flat row (-1: skip)
    stride_x, stride_out, out_col0, row0,
    N: tl.constexpr, K: tl.constexpr, NB: tl.constexpr, NUM_W_ROWS: tl.constexpr,
    KIND: tl.constexpr, MOE: tl.constexpr, TOPK: tl.constexpr, GATHER: tl.constexpr,
    HAS_ESCALE: tl.constexpr, OUT_F32: tl.constexpr, BN: tl.constexpr,
):
    """One output row per program row: decode (few rows per weight)."""
    r = tl.program_id(0)
    pid_n = tl.program_id(1)
    if MOE:
        e = tl.load(Ids + r)
        if e < 0:
            return
        if GATHER:
            xr = r // TOPK
        else:
            xr = r
    else:
        e = 0
        xr = r
    cols = pid_n * BN + tl.arange(0, BN)
    cmask = cols < N
    wrow = (row0 + e.to(tl.int64) * NUM_W_ROWS + cols).to(tl.int64)
    acc = tl.zeros((BN,), dtype=tl.float32)
    xbase = X + xr.to(tl.int64) * stride_x
    kk = tl.arange(0, 64)
    for kc in range(K // 64):
        a = tl.load(xbase + kc * 64 + kk).to(tl.float32)
        w = _deq(KIND, P0, P1, P2, P3, P4, G_IQ2XXS, G_IQ2XS, G_IQ1S, KSIGNS, KVALUES, wrow, cmask, kc, NB)
        acc += tl.sum(w * a[None, :], axis=1)
    if HAS_ESCALE:
        acc = acc * tl.load(EScale + e)
    optr = Out + r.to(tl.int64) * stride_out + out_col0 + cols
    if OUT_F32:
        tl.store(optr, acc, mask=cmask)
    else:
        tl.store(optr, acc.to(tl.bfloat16), mask=cmask)


@triton.jit
def _gguf_mm_kernel(
    X, Out, EScale,
    P0, P1, P2, P3, P4,
    G_IQ2XXS, G_IQ2XS, G_IQ1S, KSIGNS, KVALUES,
    SortedIds, ExpertIds, NumPostPad,
    M,  # valid rows of X (dense) / of the flat routed rows (MoE: tokens * topk)
    stride_x, stride_out, out_col0,
    row0, E_LO, E_HI,  # E_LO/E_HI: expert range (MoE)
    # row0: first weight row (dense row ranges of a fused matrix)
    N: tl.constexpr, K: tl.constexpr, NB: tl.constexpr, NUM_W_ROWS: tl.constexpr,
    KIND: tl.constexpr, MOE: tl.constexpr, TOPK: tl.constexpr, GATHER: tl.constexpr,
    HAS_ESCALE: tl.constexpr, OUT_F32: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if MOE:
        if pid_m * BM >= tl.load(NumPostPad):
            return
        e = tl.load(ExpertIds + pid_m)
        if e < 0:
            return
        if (e < E_LO) | (e >= E_HI):  # expert range of this weight segment
            return
        e = e - E_LO
        rows = tl.load(SortedIds + pid_m * BM + tl.arange(0, BM))
        valid = rows < M
        if GATHER:
            xrows = rows // TOPK
        else:
            xrows = rows
    else:
        e = 0
        rows = pid_m * BM + tl.arange(0, BM)
        valid = rows < M
        xrows = rows
    xrows = tl.where(valid, xrows, 0).to(tl.int64)
    cols = pid_n * BN + tl.arange(0, BN)
    cmask = cols < N
    wrow = (row0 + e.to(tl.int64) * NUM_W_ROWS + cols).to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    kk = tl.arange(0, 64)
    for kc in range(K // 64):
        a = tl.load(X + xrows[:, None] * stride_x + (kc * 64 + kk)[None, :], mask=valid[:, None], other=0.0)
        w = _deq(KIND, P0, P1, P2, P3, P4, G_IQ2XXS, G_IQ2XS, G_IQ1S, KSIGNS, KVALUES, wrow, cmask, kc, NB)
        acc = tl.dot(a.to(tl.bfloat16), tl.trans(w.to(tl.bfloat16)), acc)
    if HAS_ESCALE:
        acc = acc * tl.load(EScale + e)
    optr = Out + rows.to(tl.int64)[:, None] * stride_out + out_col0 + cols[None, :]
    omask = valid[:, None] & cmask[None, :]
    if OUT_F32:
        tl.store(optr, acc, mask=omask)
    else:
        tl.store(optr, acc.to(tl.bfloat16), mask=omask)


def _parts(qw: QWeight) -> list[torch.Tensor]:
    p = qw.parts
    order = {
        T_IQ2_XXS: ("d", "qs"),
        T_IQ2_XS: ("d", "qs", "sc"),
        T_IQ1_S: ("d", "qs", "qh"),
        T_Q2_0: ("d", "qs"),
        T_Q4_K: ("d", "dmin", "sc", "mn", "qs"),
        T_IQ4_XS: ("d", "ls", "qs"),
    }[qw.kind]
    ts = [p[k] for k in order]
    while len(ts) < 5:
        ts.append(ts[0])
    return ts


def _pick_bm(m: int) -> int:
    return 16 if m <= 16 else (32 if m <= 32 else 64)


def gguf_linear(
    x: torch.Tensor,
    qw: QWeight,
    out: torch.Tensor | None = None,
    *,
    row0: int = 0,
    n: int | None = None,
    out_col0: int = 0,
    out_dtype: torch.dtype = torch.bfloat16,
    bn: int | None = None,
    nw: int | None = None,
    xq8=None,
) -> torch.Tensor:
    """Dense `x [M, K] @ W[row0 : row0 + n].T` (W from a single-expert QWeight)."""
    assert x.dim() == 2 and x.shape[1] == qw.k and x.stride(1) == 1
    m = x.shape[0]
    n = qw.n - row0 if n is None else n
    if out is None:
        out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    t = tables(x.device)
    if m <= GEMV_MAX_ROWS:
        from .dp4a import gemv_q8, quantize_q8

        return gemv_q8(xq8 if xq8 is not None else x, qw, out, rows=m,  # bf16: quantized in-kernel
                       row0=row0, n=n, out_col0=out_col0)
    if False:
        bn, nw = bn or 16, nw or 1
        _gguf_gemv_kernel[(m, triton.cdiv(n, bn))](
            x, out, x,
            *_parts(qw),
            t["iq2xxs"], t["iq2xs"], t["iq1s"], t["ksigns"], t["kvalues"],
            x,
            x.stride(0), out.stride(0), out_col0, row0,
            N=n, K=qw.k, NB=qw.nb, NUM_W_ROWS=qw.n,
            KIND=qw.kind, MOE=False, TOPK=1, GATHER=False,
            HAS_ESCALE=False, OUT_F32=out.dtype == torch.float32, BN=bn, num_warps=nw,
        )
        return out
    bm = _pick_bm(m)
    bn, nw = 64, 4
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    _gguf_mm_kernel[grid](
        x, out, x,
        *_parts(qw),
        t["iq2xxs"], t["iq2xs"], t["iq1s"], t["ksigns"], t["kvalues"],
        x, x, x,
        m, x.stride(0), out.stride(0), out_col0, row0, 0, 1073741824,
        N=n, K=qw.k, NB=qw.nb, NUM_W_ROWS=qw.n,
        KIND=qw.kind, MOE=False, TOPK=1, GATHER=False,
        HAS_ESCALE=False, OUT_F32=out.dtype == torch.float32,
        BM=bm, BN=bn, num_warps=nw,
    )
    return out


def gguf_moe(
    x: torch.Tensor,
    qw: QWeight,
    sorted_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_post_pad: torch.Tensor,
    num_rows: int,
    topk: int,
    gather: bool,
    bm: int,
    out: torch.Tensor | None = None,
    bn: int = 64,
    nw: int = 4,
    erange: tuple[int, int] = (0, 1073741824),
) -> torch.Tensor:
    """Routed rows: out[r] = x[r // topk if gather else r] @ W[expert(r)].T (bf16)."""
    if out is None:
        out = torch.empty((num_rows, qw.n), dtype=torch.bfloat16, device=x.device)
    t = tables(x.device)
    grid = (sorted_ids.shape[0] // bm, triton.cdiv(qw.n, bn))
    es = qw.expert_scale
    _gguf_mm_kernel[grid](
        x, out, es if es is not None else x,
        *_parts(qw),
        t["iq2xxs"], t["iq2xs"], t["iq1s"], t["ksigns"], t["kvalues"],
        sorted_ids, expert_ids, num_post_pad,
        num_rows, x.stride(0), out.stride(0), 0, 0, erange[0], erange[1],
        N=qw.n, K=qw.k, NB=qw.nb, NUM_W_ROWS=qw.n,
        KIND=qw.kind, MOE=True, TOPK=topk, GATHER=gather,
        HAS_ESCALE=es is not None, OUT_F32=False,
        BM=bm, BN=bn, num_warps=nw,
    )
    return out


def gguf_moe_gemv(
    x: torch.Tensor,
    qw: QWeight,
    flat_ids: torch.Tensor,
    topk: int,
    gather: bool,
    out: torch.Tensor | None = None,
    bn: int = 16,
    nw: int = 1,
) -> torch.Tensor:
    """Decode MoE: out[r] = x[r // topk if gather else r] @ W[flat_ids[r]].T, one program row per r."""
    rows = flat_ids.shape[0]
    if out is None:
        out = torch.empty((rows, qw.n), dtype=torch.bfloat16, device=x.device)
    t = tables(x.device)
    es = qw.expert_scale
    _gguf_gemv_kernel[(rows, triton.cdiv(qw.n, bn))](
        x, out, es if es is not None else x,
        *_parts(qw),
        t["iq2xxs"], t["iq2xs"], t["iq1s"], t["ksigns"], t["kvalues"],
        flat_ids,
        x.stride(0), out.stride(0), 0, 0,
        N=qw.n, K=qw.k, NB=qw.nb, NUM_W_ROWS=qw.n,
        KIND=qw.kind, MOE=True, TOPK=topk, GATHER=gather,
        HAS_ESCALE=es is not None, OUT_F32=False, BN=bn, num_warps=nw,
    )
    return out


@triton.jit
def _dequant_kernel(
    Out, P0, P1, P2, P3, P4, G_IQ2XXS, G_IQ2XS, G_IQ1S, KSIGNS, KVALUES,
    R, K: tl.constexpr, NB: tl.constexpr, KIND: tl.constexpr, BN: tl.constexpr,
):
    pid = tl.program_id(0)
    kc = tl.program_id(1)
    rows = pid * BN + tl.arange(0, BN)
    rmask = rows < R
    w = _deq(KIND, P0, P1, P2, P3, P4, G_IQ2XXS, G_IQ2XS, G_IQ1S, KSIGNS, KVALUES,
             rows.to(tl.int64), rmask, kc, NB)
    tl.store(Out + rows.to(tl.int64)[:, None] * K + kc * 64 + tl.arange(0, 64)[None, :], w, mask=rmask[:, None])


def dequantize(qw: QWeight) -> torch.Tensor:
    """fp32 [E * N, K] (testing / reference)."""
    rows = qw.num_experts * qw.n
    dev = qw.parts["d"].device
    out = torch.empty((rows, qw.k), dtype=torch.float32, device=dev)
    t = tables(dev)
    _dequant_kernel[(triton.cdiv(rows, 32), qw.k // 64)](
        out, *_parts(qw), t["iq2xxs"], t["iq2xs"], t["iq1s"], t["ksigns"], t["kvalues"],
        rows, K=qw.k, NB=qw.nb, KIND=qw.kind, BN=32,
    )
    return out


assert all(v % KC == 0 for v in BLOCK_ELEMS.values())


def dequantize_expert(qw: QWeight, e: int) -> torch.Tensor:
    """fp32 [N, K] of expert e (testing)."""
    sub = QWeight(qw.kind, 1, qw.n, qw.k, {k: v[e * qw.n : (e + 1) * qw.n] for k, v in qw.parts.items()})
    return dequantize(sub)
