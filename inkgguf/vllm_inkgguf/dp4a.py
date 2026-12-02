"""Decode GEMVs on GGUF blocks with int8 dot products (dp4a), the llama.cpp mmvq scheme.

Activations are quantized per 32 values to int8 (scale, and the quantized sum for
the types with an offset term: IQ1_S delta, Q2_0 "-1", Q4_K min). Weights are
decoded to packed int8 words (codebook bytes, signs applied with byte masks) and
multiplied 4 at a time with `dp4a.s32.s32`; block scales are applied per 32 (16
for IQ2_XS) in fp32.
"""

from __future__ import annotations

import numpy as np
import os

import torch
import triton
import triton.language as tl

from .gguf_tensors import T_IQ1_S, T_IQ2_XS, T_IQ2_XXS, T_IQ4_XS, T_Q2_0, T_Q4_K, QWeight, gq

_TAB: dict = {}


def dp4a_tables(device) -> dict[str, torch.Tensor]:
    key = str(device)
    if key in _TAB:
        return _TAB[key]
    out = {}
    for name, cls, signed in (("iq2xxs", gq.IQ2_XXS, False), ("iq2xs", gq.IQ2_XS, False), ("iq1s", gq.IQ1_S, True)):
        cls.init_grid()
        vals = np.rint(np.asarray(cls.grid).reshape(-1, 8)).astype(np.int64)
        b = (vals & 0xFF).astype(np.uint64)  # signed bytes for IQ1_S (-1 -> 0xFF)
        words = np.zeros(vals.shape[0], dtype=np.uint64)
        for j in range(8):
            words |= b[:, j] << np.uint64(8 * j)
        out[name] = torch.from_numpy(words.view(np.int32).copy()).to(device)  # [2N] lo, hi
    ks = np.frombuffer(gq.IQ2_XXS.ksigns, dtype=np.uint8)
    masks = np.zeros((128, 2), dtype=np.uint32)
    for i, s in enumerate(ks):
        for j in range(8):
            if (s >> j) & 1:
                masks[i, j // 4] |= np.uint32(0xFF) << np.uint32(8 * (j % 4))
    out["smask"] = torch.from_numpy(masks.reshape(-1).view(np.int32).copy()).to(device)
    kv = np.array(gq.IQ4_NL.kvalues, dtype=np.int64)
    t = np.array([(kv[b & 15] & 0xFF) | ((kv[b >> 4] & 0xFF) << 16) for b in range(256)], dtype=np.int64)
    out["kv2"] = torch.from_numpy(t.astype(np.int32)).to(device)
    for name in ("iq2xxs", "iq2xs", "iq1s"):
        out[name + "64"] = out[name].view(torch.int64)  # (lo, hi) pairs as one little-endian word
    _TAB[key] = out
    return out


@triton.jit
def _dp4a(a, b, c):
    return tl.inline_asm_elementwise(
        "dp4a.s32.s32 $0, $1, $2, $3;", "=r,r,r,r", [a, b, c], dtype=tl.int32, is_pure=True, pack=1
    )


# ----------------------------------------------------------------------------- activations
@triton.jit
def _q8_kernel(X, XQ, XS, XSUM, stride_x, K: tl.constexpr, BLOCKS: tl.constexpr):
    """Row-wise: int8 per 32 values, packed 4 per int32; scale and scale * sum(q)."""
    row = tl.program_id(0)
    pid = tl.program_id(1)
    blk = pid * BLOCKS + tl.arange(0, BLOCKS)
    bmask = blk < K // 32
    x = tl.load(X + row.to(tl.int64) * stride_x + blk[:, None] * 32 + tl.arange(0, 32)[None, :],
                mask=bmask[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    scale = amax / 127.0
    inv = tl.where(amax > 0, 127.0 / amax, 0.0)
    q = tl.extra.cuda.libdevice.rint(x * inv[:, None]).to(tl.int32)
    qsum = tl.sum(q, axis=1)
    q4 = tl.reshape(q & 255, (BLOCKS, 8, 4))
    sh = 8 * tl.arange(0, 4)
    words = tl.sum(q4 << sh[None, None, :], axis=2)  # disjoint byte fields: sum == or
    base = row.to(tl.int64) * (K // 32)
    tl.store(XQ + row.to(tl.int64) * (K // 4) + blk[:, None] * 8 + tl.arange(0, 8)[None, :], words, mask=bmask[:, None])
    tl.store(XS + base + blk, scale, mask=bmask)
    tl.store(XSUM + base + blk, scale * qsum.to(tl.float32), mask=bmask)


def quantize_q8(x: torch.Tensor):
    m, k = x.shape
    assert k % 32 == 0 and x.stride(1) == 1
    xq = torch.empty((m, k // 4), dtype=torch.int32, device=x.device)
    xs = torch.empty((m, k // 32), dtype=torch.float32, device=x.device)
    xsum = torch.empty((m, k // 32), dtype=torch.float32, device=x.device)
    blocks = 8
    _q8_kernel[(m, triton.cdiv(k // 32, blocks))](x, xq, xs, xsum, x.stride(0), K=k, BLOCKS=blocks, num_warps=1)
    return xq, xs, xsum


# ----------------------------------------------------------------------------- weights
@triton.jit
def _sb_dot(
    KIND: tl.constexpr,
    P0, P1, P2, P3, P4,
    G_IQ2XXS, G_IQ2XS, G_IQ1S, SMASK, KV2,
    wrow, wmask, b,  # superblock (or Q2_0 block) index
    xw, xs, xsum,  # activation words / scales / sums of this (super)block
    NB: tl.constexpr,
):
    """fp32 [BN] partial dot of rows `wrow` with one superblock of activations."""
    BN: tl.constexpr = wrow.shape[0]
    blk = wrow * NB + b
    m2 = wmask[:, None]
    d = tl.load(P0 + blk, mask=wmask, other=0.0).to(tl.float32)
    if KIND == 3:  # Q2_0, block of 64: codes 0..3 (value = code - 1)
        byt = tl.load(P1 + blk[:, None] * 16 + tl.arange(0, 16)[None, :], mask=m2, other=0).to(tl.int32)
        w = (byt & 3) | ((byt & 0xC) << 6) | ((byt & 0x30) << 12) | ((byt & 0xC0) << 18)
        dp = tl.sum(tl.reshape(_dp4a(w, xw[None, :], tl.zeros_like(w)), (BN, 2, 8)), axis=2)
        return d * tl.sum(dp.to(tl.float32) * xs[None, :] - xsum[None, :], axis=1)
    else:
        l = tl.arange(0, 4)
        if KIND == 1 or KIND == 2 or KIND == 0:
            xw3 = tl.reshape(xw, (8, 4, 2))
            xlo, xhi = tl.split(xw3)
            if KIND == 1:  # IQ2_XXS
                aux = tl.load(P1 + blk[:, None] * 16 + tl.arange(0, 16)[None, :], mask=m2, other=0)
                aux0, aux1 = tl.split(tl.reshape(aux, (BN, 8, 2)))
                gi = (aux0[:, :, None] >> (8 * l)[None, None, :]) & 255
                si = (aux1[:, :, None] >> (7 * l)[None, None, :]) & 127
                G = G_IQ2XXS
            elif KIND == 2:  # IQ2_XS
                q = tl.load(P1 + blk[:, None] * 32 + tl.arange(0, 32)[None, :], mask=m2, other=0).to(tl.int32) & 0xFFFF
                q = tl.reshape(q, (BN, 8, 4))
                gi = q & 511
                si = q >> 9
                G = G_IQ2XS
            else:  # IQ1_S
                qs = tl.load(P1 + blk[:, None] * 32 + tl.arange(0, 32)[None, :], mask=m2, other=0).to(tl.int32)
                qh = tl.load(P2 + blk[:, None] * 8 + tl.arange(0, 8)[None, :], mask=m2, other=0).to(tl.int32) & 0xFFFF
                gi = tl.reshape(qs, (BN, 8, 4)) | (((qh[:, :, None] >> (3 * l)[None, None, :]) & 7) << 8)
                G = G_IQ1S
            if G.dtype.element_ty == tl.int64:
                # one 8-byte codebook load per 8 weights; sign masks computed, not looked up
                w64 = tl.load(G + gi)
                wlo = w64.to(tl.int32)
                whi = (w64 >> 32).to(tl.int32)
                if KIND != 0:
                    par = si ^ (si >> 4)
                    par = par ^ (par >> 2)
                    par = par ^ (par >> 1)
                    s8 = si | ((par & 1) << 7)  # ksigns_iq2xs: bit 7 = parity of bits 0-6
                    mlo = ((s8 & 15) * 0x204081 & 0x01010101) * 255
                    mhi = (((s8 >> 4) & 15) * 0x204081 & 0x01010101) * 255
                    wlo = (wlo ^ mlo) + (mlo & 0x01010101)
                    whi = (whi ^ mhi) + (mhi & 0x01010101)
            else:
                wlo = tl.load(G + 2 * gi)
                whi = tl.load(G + 2 * gi + 1)
                if KIND != 0:
                    mlo = tl.load(SMASK + 2 * si)
                    mhi = tl.load(SMASK + 2 * si + 1)
                    wlo = (wlo ^ mlo) + (mlo & 0x01010101)
                    whi = (whi ^ mhi) + (mhi & 0x01010101)
            dp = _dp4a(whi, xhi[None, :, :], _dp4a(wlo, xlo[None, :, :], tl.zeros_like(wlo)))  # [BN, 8, 4]
            if KIND == 1:
                db = d[:, None] * (0.5 + ((aux1 >> 28) & 15).to(tl.float32)) * 0.25
                return tl.sum(db * tl.sum(dp, axis=2).to(tl.float32) * xs[None, :], axis=1)
            elif KIND == 2:
                sc = tl.load(P2 + blk[:, None] * 8 + tl.arange(0, 8)[None, :], mask=m2, other=0).to(tl.int32)
                db = d[:, None, None] * (0.5 + tl.join(sc & 15, (sc >> 4) & 15).to(tl.float32)) * 0.25  # [BN, 8, 2]
                dp2 = tl.sum(tl.reshape(dp, (BN, 8, 2, 2)), axis=3).to(tl.float32)
                return tl.sum(tl.sum(db * dp2, axis=2) * xs[None, :], axis=1)
            else:
                dl = d[:, None] * (2 * ((qh >> 12) & 7) + 1).to(tl.float32)
                delta = tl.where((qh & 0x8000) != 0, -0.125, 0.125)
                return tl.sum(dl * (tl.sum(dp, axis=2).to(tl.float32) * xs[None, :] + delta * xsum[None, :]), axis=1)
        elif KIND == 4:  # Q4_K: qs as int32 words [R, nb, 32]
            dmin = tl.load(P1 + blk, mask=wmask, other=0.0).to(tl.float32)
            sc = tl.load(P2 + blk[:, None] * 8 + tl.arange(0, 8)[None, :], mask=m2, other=0).to(tl.float32)
            mn = tl.load(P3 + blk[:, None] * 8 + tl.arange(0, 8)[None, :], mask=m2, other=0).to(tl.float32)
            w = tl.reshape(tl.load(P4 + blk[:, None] * 32 + tl.arange(0, 32)[None, :], mask=m2, other=0), (BN, 4, 8))
            lo = w & 0x0F0F0F0F
            hi = (w >> 4) & 0x0F0F0F0F
            w8 = tl.reshape(tl.permute(tl.join(lo, hi), (0, 1, 3, 2)), (BN, 8, 8))  # [BN, sub, word]
            x8 = tl.reshape(xw, (8, 8))
            dp = tl.sum(_dp4a(w8, x8[None, :, :], tl.zeros_like(w8)), axis=2).to(tl.float32)
            return tl.sum(d[:, None] * sc * dp * xs[None, :] - dmin[:, None] * mn * xsum[None, :], axis=1)
        else:  # IQ4_XS: per sub 16 bytes, low nibbles = values 0..15, high = 16..31
            ls = tl.load(P1 + blk[:, None] * 8 + tl.arange(0, 8)[None, :], mask=m2, other=0).to(tl.float32)
            byt = tl.load(P2 + blk[:, None] * 128 + tl.arange(0, 128)[None, :], mask=m2, other=0).to(tl.int32)
            t = tl.reshape(tl.load(KV2 + byt), (BN, 8, 4, 4))  # [BN, sub, word, byte]
            sh = (8 * tl.arange(0, 4))[None, None, None, :]
            lo = tl.sum((t & 255) << sh, axis=3)
            hi = tl.sum(((t >> 16) & 255) << sh, axis=3)
            xlo, xhi = tl.split(tl.permute(tl.reshape(xw, (8, 2, 4)), (0, 2, 1)))
            dp = tl.sum(_dp4a(hi, xhi[None, :, :], _dp4a(lo, xlo[None, :, :], tl.zeros_like(lo))), axis=2)
            return tl.sum(d[:, None] * ls * dp.to(tl.float32) * xs[None, :], axis=1)


@triton.jit
def _xblk16(X, stride_x, r, b, KIND: tl.constexpr):
    """q8 words, scales and scaled sums of (super)block b of bf16 row r, computed in registers
    with exactly the operations of `_q8_kernel` (bit-identical activations)."""
    if KIND == 3:
        NG: tl.constexpr = 2
    else:
        NG: tl.constexpr = 8
    g = tl.arange(0, NG)
    x = tl.load(X + r.to(tl.int64) * stride_x + (b * NG + g)[:, None] * 32 + tl.arange(0, 32)[None, :]).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    scale = amax / 127.0
    inv = tl.where(amax > 0, 127.0 / amax, 0.0)
    q = tl.extra.cuda.libdevice.rint(x * inv[:, None]).to(tl.int32)
    qsum = tl.sum(q, axis=1)
    q4 = tl.reshape(q & 255, (NG, 8, 4))
    sh = 8 * tl.arange(0, 4)
    words = tl.reshape(tl.sum(q4 << sh[None, None, :], axis=2), (NG * 8,))
    return words, scale, scale * qsum.to(tl.float32)


@triton.jit
def _gemv_q8_kernel(
    XQ, XS, XSUM, Out, EScale,
    P0, P1, P2, P3, P4,
    G_IQ2XXS, G_IQ2XS, G_IQ1S, SMASK, KV2,
    Ids,
    stride_out, out_col0, row0, E_LO, E_HI,
    N: tl.constexpr, K: tl.constexpr, NB: tl.constexpr, NUM_W_ROWS: tl.constexpr,
    KIND: tl.constexpr, MOE: tl.constexpr, TOPK: tl.constexpr, GATHER: tl.constexpr,
    HAS_ESCALE: tl.constexpr, OUT_F32: tl.constexpr, BN: tl.constexpr,
    FUSE_Q8: tl.constexpr = False, XSTRIDE: tl.constexpr = 0, GAP_ROW: tl.constexpr = 1 << 30,
    GAP: tl.constexpr = 0,
):
    r = tl.program_id(0)
    pid_n = tl.program_id(1)
    if MOE:
        e = tl.load(Ids + r)
        if e < 0:
            return
        if (e < E_LO) | (e >= E_HI):  # expert range of this weight segment
            return
        e = e - E_LO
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
    xr = xr.to(tl.int64)
    acc = tl.zeros((BN,), dtype=tl.float32)
    if FUSE_Q8:
        for b in range(NB):
            xw, xs, xsum = _xblk16(XQ, XSTRIDE, xr, b, KIND)
            acc += _sb_dot(KIND, P0, P1, P2, P3, P4, G_IQ2XXS, G_IQ2XS, G_IQ1S, SMASK, KV2,
                           wrow, cmask, b, xw, xs, xsum, NB)
    elif KIND == 3:
        for b in range(NB):  # blocks of 64
            xw = tl.load(XQ + xr * (K // 4) + b * 16 + tl.arange(0, 16))
            xs = tl.load(XS + xr * (K // 32) + b * 2 + tl.arange(0, 2))
            xsum = tl.load(XSUM + xr * (K // 32) + b * 2 + tl.arange(0, 2))
            acc += _sb_dot(KIND, P0, P1, P2, P3, P4, G_IQ2XXS, G_IQ2XS, G_IQ1S, SMASK, KV2,
                           wrow, cmask, b, xw, xs, xsum, NB)
    else:
        for b in range(NB):  # superblocks of 256
            xw = tl.load(XQ + xr * (K // 4) + b * 64 + tl.arange(0, 64))
            xs = tl.load(XS + xr * (K // 32) + b * 8 + tl.arange(0, 8))
            xsum = tl.load(XSUM + xr * (K // 32) + b * 8 + tl.arange(0, 8))
            acc += _sb_dot(KIND, P0, P1, P2, P3, P4, G_IQ2XXS, G_IQ2XS, G_IQ1S, SMASK, KV2,
                           wrow, cmask, b, xw, xs, xsum, NB)
    if HAS_ESCALE:
        acc = acc * tl.load(EScale + e)
    optr = Out + r.to(tl.int64) * stride_out + out_col0 + cols + tl.where(cols >= GAP_ROW, GAP, 0)
    if OUT_F32:
        tl.store(optr, acc, mask=cmask)
    else:
        tl.store(optr, acc.to(tl.bfloat16), mask=cmask)


@triton.jit
def _xblk(XQ, XS, XSUM, r: tl.constexpr, b, K: tl.constexpr, KIND: tl.constexpr):
    if KIND == 3:
        xw = tl.load(XQ + r * (K // 4) + b * 16 + tl.arange(0, 16))
        xs = tl.load(XS + r * (K // 32) + b * 2 + tl.arange(0, 2))
        xsum = tl.load(XSUM + r * (K // 32) + b * 2 + tl.arange(0, 2))
    else:
        xw = tl.load(XQ + r * (K // 4) + b * 64 + tl.arange(0, 64))
        xs = tl.load(XS + r * (K // 32) + b * 8 + tl.arange(0, 8))
        xsum = tl.load(XSUM + r * (K // 32) + b * 8 + tl.arange(0, 8))
    return xw, xs, xsum


@triton.jit
def _gemv_q8_rows_kernel(
    XQ, XS, XSUM, Out,
    P0, P1, P2, P3, P4,
    G_IQ2XXS, G_IQ2XS, G_IQ1S, SMASK, KV2,
    stride_out, out_col0, row0,
    N: tl.constexpr, K: tl.constexpr, NB: tl.constexpr, KIND: tl.constexpr, M: tl.constexpr,
    OUT_F32: tl.constexpr, BN: tl.constexpr,
):
    """Dense GEMV for M (2..4) activation rows: each weight tile is read from DRAM once
    and dotted with every row (the re-reads hit L1)."""
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    cmask = cols < N
    wrow = (row0 + cols).to(tl.int64)
    a0 = tl.zeros((BN,), dtype=tl.float32)
    a1 = tl.zeros((BN,), dtype=tl.float32)
    a2 = tl.zeros((BN,), dtype=tl.float32)
    a3 = tl.zeros((BN,), dtype=tl.float32)
    for b in range(NB):
        xw, xs, xsum = _xblk(XQ, XS, XSUM, 0, b, K, KIND)
        a0 += _sb_dot(KIND, P0, P1, P2, P3, P4, G_IQ2XXS, G_IQ2XS, G_IQ1S, SMASK, KV2,
                      wrow, cmask, b, xw, xs, xsum, NB)
        xw, xs, xsum = _xblk(XQ, XS, XSUM, 1, b, K, KIND)
        a1 += _sb_dot(KIND, P0, P1, P2, P3, P4, G_IQ2XXS, G_IQ2XS, G_IQ1S, SMASK, KV2,
                      wrow, cmask, b, xw, xs, xsum, NB)
        if M > 2:
            xw, xs, xsum = _xblk(XQ, XS, XSUM, 2, b, K, KIND)
            a2 += _sb_dot(KIND, P0, P1, P2, P3, P4, G_IQ2XXS, G_IQ2XS, G_IQ1S, SMASK, KV2,
                          wrow, cmask, b, xw, xs, xsum, NB)
        if M > 3:
            xw, xs, xsum = _xblk(XQ, XS, XSUM, 3, b, K, KIND)
            a3 += _sb_dot(KIND, P0, P1, P2, P3, P4, G_IQ2XXS, G_IQ2XS, G_IQ1S, SMASK, KV2,
                          wrow, cmask, b, xw, xs, xsum, NB)
    optr = Out + out_col0 + cols
    if OUT_F32:
        tl.store(optr, a0, mask=cmask)
        tl.store(optr + stride_out, a1, mask=cmask)
        if M > 2:
            tl.store(optr + 2 * stride_out, a2, mask=cmask)
        if M > 3:
            tl.store(optr + 3 * stride_out, a3, mask=cmask)
    else:
        tl.store(optr, a0.to(tl.bfloat16), mask=cmask)
        tl.store(optr + stride_out, a1.to(tl.bfloat16), mask=cmask)
        if M > 2:
            tl.store(optr + 2 * stride_out, a2.to(tl.bfloat16), mask=cmask)
        if M > 3:
            tl.store(optr + 3 * stride_out, a3.to(tl.bfloat16), mask=cmask)


def _parts(qw: QWeight) -> list[torch.Tensor]:
    p = qw.parts
    if qw.kind == T_Q4_K and "qs32" not in p:
        p["qs32"] = p["qs"].view(torch.int32) if p["qs"].is_contiguous() else p["qs"].contiguous().view(torch.int32)
    order = {
        T_IQ2_XXS: ("d", "qs"),
        T_IQ2_XS: ("d", "qs", "sc"),
        T_IQ1_S: ("d", "qs", "qh"),
        T_Q2_0: ("d", "qs"),
        T_Q4_K: ("d", "dmin", "sc", "mn", "qs32"),
        T_IQ4_XS: ("d", "ls", "qs"),
    }[qw.kind]
    ts = [p[k] for k in order]
    while len(ts) < 5:
        ts.append(ts[0])
    return ts


DEFAULT_CFG = {  # (BN, num_warps) per kind, tuned on RTX 5060 Ti (sm_120)
    T_IQ1_S: (32, 1), T_IQ2_XXS: (16, 1), T_IQ2_XS: (16, 1), T_Q2_0: (64, 1), T_Q4_K: (16, 2), T_IQ4_XS: (64, 2),
}


FAST_DECODE = os.environ.get("VLLM_INKGGUF_FAST_DECODE", "1") == "1"
MULTI_ROW = os.environ.get("VLLM_INKGGUF_MULTIROW", "1") == "1"
# Matrices that fit in L2 (32 MB) are faster per row (re-reads hit L2, more programs).
MULTI_ROW_MIN_BYTES = 24 << 20
ROWS_CFG = {  # (BN, num_warps) for the 2..4-row dense GEMV (tests/sweep_rows.py)
    T_Q4_K: (16, 2), T_IQ4_XS: (64, 8),
}


HOST_CFG = {  # weights in pinned host RAM: more warps keep more PCIe reads in flight
    T_IQ1_S: (16, 8), T_IQ2_XXS: (16, 8), T_IQ2_XS: (16, 8), T_Q2_0: (64, 8), T_Q4_K: (16, 8), T_IQ4_XS: (64, 8),
}


def gemv_q8(
    xq8, qw: QWeight, out: torch.Tensor, *, rows: int, ids: torch.Tensor | None = None,
    topk: int = 1, gather: bool = False, row0: int = 0, n: int | None = None, out_col0: int = 0,
    bn: int | None = None, nw: int | None = None,
    erange: tuple[int, int] = (0, 1073741824), gap: tuple[int, int] | None = None, ns: int | None = None,
) -> torch.Tensor:
    fuse = isinstance(xq8, torch.Tensor)  # bf16 activations: quantized inside the kernel
    if fuse and ids is None and 2 <= rows <= 4 and MULTI_ROW and qw.nbytes() > MULTI_ROW_MIN_BYTES:
        xq8 = quantize_q8(xq8)  # the multi-row kernel takes q8 activations
        fuse = False
    if fuse:
        assert xq8.dtype == torch.bfloat16 and xq8.stride(1) == 1
        xq = xs = xsum = xq8
        xstride = xq8.stride(0)
    else:
        xq, xs, xsum = xq8
        xstride = 0
    n = qw.n - row0 if n is None else n
    cbn, cnw = (HOST_CFG if qw.on_host else DEFAULT_CFG)[qw.kind]
    if qw.kind == T_Q4_K and ids is None and not qw.on_host:
        cbn, cnw = (64, 8) if n > 4096 else (8, 1)
    bn, nw = bn or cbn, nw or cnw
    t = dp4a_tables(out.device)
    gv = "64" if FAST_DECODE else ""
    if ids is None and 2 <= rows <= 4 and MULTI_ROW and qw.nbytes() > MULTI_ROW_MIN_BYTES:
        rbn, rnw = ROWS_CFG.get(qw.kind, (bn, nw))
        _gemv_q8_rows_kernel[(triton.cdiv(n, rbn),)](
            xq, xs, xsum, out, *_parts(qw),
            t["iq2xxs" + gv], t["iq2xs" + gv], t["iq1s" + gv], t["smask"], t["kv2"],
            out.stride(0), out_col0, row0,
            N=n, K=qw.k, NB=qw.nb, KIND=qw.kind, M=rows,
            OUT_F32=out.dtype == torch.float32, BN=rbn, num_warps=rnw,
        )
        return out
    es = qw.expert_scale if ids is not None else None
    _gemv_q8_kernel[(rows, triton.cdiv(n, bn))](
        xq, xs, xsum, out, es if es is not None else xs,
        *_parts(qw),
        t["iq2xxs" + gv], t["iq2xs" + gv], t["iq1s" + gv], t["smask"], t["kv2"],
        ids if ids is not None else xq,
        out.stride(0), out_col0, row0, erange[0], erange[1],
        N=n, K=qw.k, NB=qw.nb, NUM_W_ROWS=qw.n,
        KIND=qw.kind, MOE=ids is not None, TOPK=topk, GATHER=gather,
        HAS_ESCALE=es is not None, OUT_F32=out.dtype == torch.float32, BN=bn, num_warps=nw,
        FUSE_Q8=fuse, XSTRIDE=xstride,
        GAP_ROW=gap[0] if gap else 1 << 30, GAP=gap[1] if gap else 0,
        **({"num_stages": ns} if ns else {}),
    )
    return out


# ============================================================================= prefill (int8 MMA)
@triton.jit
def _words_to_i8(wlo, whi):
    """[BN, 4] lo/hi int32 words of the 4 groups of a sub-block -> int8 [BN, 32]."""
    BN: tl.constexpr = wlo.shape[0]
    j = (8 * tl.arange(0, 4))[None, None, :]
    blo = (wlo[:, :, None] >> j) & 255
    bhi = (whi[:, :, None] >> j) & 255
    b = tl.reshape(tl.permute(tl.join(blo, bhi), (0, 1, 3, 2)), (BN, 32))  # [l, half, byte]
    return b.to(tl.int8)


@triton.jit
def _mma_q8_kernel(
    XQ8, XS, XSUM, Out, EScale,
    P0, P1, P2, P3, P4,
    G_IQ2XXS, G_IQ2XS, G_IQ1S, SMASK, KV8,
    SortedIds, ExpertIds, NumPostPad,
    M, stride_out, out_col0, row0,
    N: tl.constexpr, K: tl.constexpr, NB: tl.constexpr, NUM_W_ROWS: tl.constexpr,
    KIND: tl.constexpr, MOE: tl.constexpr, TOPK: tl.constexpr, GATHER: tl.constexpr,
    HAS_ESCALE: tl.constexpr, OUT_F32: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if MOE:
        if pid_m * BM >= tl.load(NumPostPad):
            return
        e = tl.load(ExpertIds + pid_m)
        if e < 0:
            return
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
    m2 = cmask[:, None]
    l = tl.arange(0, 4)
    k32 = tl.arange(0, 32)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for s in range(K // 32):
        a = tl.load(XQ8 + xrows[:, None] * K + s * 32 + k32[None, :], mask=valid[:, None], other=0)
        xs = tl.load(XS + xrows * (K // 32) + s, mask=valid, other=0.0)
        if KIND == 3:  # Q2_0: block s // 2, 8 bytes per sub-block
            blk = wrow * NB + s // 2
            d = tl.load(P0 + blk, mask=cmask, other=0.0).to(tl.float32)
            byt = tl.load(P1 + blk[:, None] * 16 + (s % 2) * 8 + tl.arange(0, 8)[None, :], mask=m2, other=0).to(tl.int32)
            w = tl.reshape((byt[:, :, None] >> (2 * l)[None, None, :]) & 3, (BN, 32)).to(tl.int8)
            dot = tl.dot(a, tl.trans(w), out_dtype=tl.int32).to(tl.float32)
            xsum = tl.load(XSUM + xrows * (K // 32) + s, mask=valid, other=0.0)
            acc += d[None, :] * (dot * xs[:, None] - xsum[:, None])
        else:
            b = s // 8
            ib = s % 8
            blk = wrow * NB + b
            d = tl.load(P0 + blk, mask=cmask, other=0.0).to(tl.float32)
            if KIND == 1:  # IQ2_XXS
                aux0 = tl.load(P1 + blk * 16 + 2 * ib, mask=cmask, other=0)
                aux1 = tl.load(P1 + blk * 16 + 2 * ib + 1, mask=cmask, other=0)
                gi = (aux0[:, None] >> (8 * l)[None, :]) & 255
                si = (aux1[:, None] >> (7 * l)[None, :]) & 127
                mlo = tl.load(SMASK + 2 * si)
                mhi = tl.load(SMASK + 2 * si + 1)
                wlo = (tl.load(G_IQ2XXS + 2 * gi) ^ mlo) + (mlo & 0x01010101)
                whi = (tl.load(G_IQ2XXS + 2 * gi + 1) ^ mhi) + (mhi & 0x01010101)
                w = _words_to_i8(wlo, whi)
                ws = d * (0.5 + ((aux1 >> 28) & 15).to(tl.float32)) * 0.25
                dot = tl.dot(a, tl.trans(w), out_dtype=tl.int32).to(tl.float32)
                acc += dot * xs[:, None] * ws[None, :]
            elif KIND == 2:  # IQ2_XS: scales per 16 -> two masked dots
                q = tl.load(P1 + blk[:, None] * 32 + ib * 4 + l[None, :], mask=m2, other=0).to(tl.int32) & 0xFFFF
                gi = q & 511
                si = q >> 9
                mlo = tl.load(SMASK + 2 * si)
                mhi = tl.load(SMASK + 2 * si + 1)
                wlo = (tl.load(G_IQ2XS + 2 * gi) ^ mlo) + (mlo & 0x01010101)
                whi = (tl.load(G_IQ2XS + 2 * gi + 1) ^ mhi) + (mhi & 0x01010101)
                first = (l < 2)[None, :]
                w0 = _words_to_i8(tl.where(first, wlo, 0), tl.where(first, whi, 0))
                w1 = _words_to_i8(tl.where(first, 0, wlo), tl.where(first, 0, whi))
                sc = tl.load(P2 + blk * 8 + ib, mask=cmask, other=0).to(tl.int32)
                ws0 = d * (0.5 + (sc & 15).to(tl.float32)) * 0.25
                ws1 = d * (0.5 + ((sc >> 4) & 15).to(tl.float32)) * 0.25
                dot0 = tl.dot(a, tl.trans(w0), out_dtype=tl.int32).to(tl.float32)
                dot1 = tl.dot(a, tl.trans(w1), out_dtype=tl.int32).to(tl.float32)
                acc += (dot0 * ws0[None, :] + dot1 * ws1[None, :]) * xs[:, None]
            elif KIND == 0:  # IQ1_S
                qs = tl.load(P1 + blk[:, None] * 32 + ib * 4 + l[None, :], mask=m2, other=0).to(tl.int32)
                qh = tl.load(P2 + blk * 8 + ib, mask=cmask, other=0).to(tl.int32) & 0xFFFF
                gi = qs | (((qh[:, None] >> (3 * l)[None, :]) & 7) << 8)
                w = _words_to_i8(tl.load(G_IQ1S + 2 * gi), tl.load(G_IQ1S + 2 * gi + 1))
                dl = d * (2 * ((qh >> 12) & 7) + 1).to(tl.float32)
                delta = tl.where((qh & 0x8000) != 0, -0.125, 0.125)
                dot = tl.dot(a, tl.trans(w), out_dtype=tl.int32).to(tl.float32)
                xsum = tl.load(XSUM + xrows * (K // 32) + s, mask=valid, other=0.0)
                acc += dot * xs[:, None] * dl[None, :] + xsum[:, None] * (dl * delta)[None, :]
            elif KIND == 4:  # Q4_K (P4 = qs uint8 [R, nb, 128])
                dmin = tl.load(P1 + blk, mask=cmask, other=0.0).to(tl.float32)
                sc = tl.load(P2 + blk * 8 + ib, mask=cmask, other=0).to(tl.float32)
                mn = tl.load(P3 + blk * 8 + ib, mask=cmask, other=0).to(tl.float32)
                byt = tl.load(P4 + blk[:, None] * 128 + (ib // 2) * 32 + k32[None, :], mask=m2, other=0).to(tl.int32)
                w = ((byt >> (4 * (ib % 2))) & 15).to(tl.int8)
                dot = tl.dot(a, tl.trans(w), out_dtype=tl.int32).to(tl.float32)
                xsum = tl.load(XSUM + xrows * (K // 32) + s, mask=valid, other=0.0)
                acc += dot * xs[:, None] * (d * sc)[None, :] - xsum[:, None] * (dmin * mn)[None, :]
            else:  # IQ4_XS (KV8: int8 kvalues table)
                ls = tl.load(P1 + blk * 8 + ib, mask=cmask, other=0).to(tl.float32)
                byt = tl.load(P2 + blk[:, None] * 128 + ib * 16 + tl.arange(0, 16)[None, :], mask=m2, other=0).to(tl.int32)
                q = tl.reshape(tl.permute(tl.join(byt & 15, byt >> 4), (0, 2, 1)), (BN, 32))
                w = tl.load(KV8 + q)
                dot = tl.dot(a, tl.trans(w), out_dtype=tl.int32).to(tl.float32)
                acc += dot * xs[:, None] * (d * ls)[None, :]
    if HAS_ESCALE:
        acc = acc * tl.load(EScale + e)
    optr = Out + rows.to(tl.int64)[:, None] * stride_out + out_col0 + cols[None, :]
    omask = valid[:, None] & cmask[None, :]
    if OUT_F32:
        tl.store(optr, acc, mask=omask)
    else:
        tl.store(optr, acc.to(tl.bfloat16), mask=omask)


def _parts_mma(qw: QWeight) -> list[torch.Tensor]:
    p = qw.parts
    order = {
        T_IQ2_XXS: ("d", "qs"), T_IQ2_XS: ("d", "qs", "sc"), T_IQ1_S: ("d", "qs", "qh"),
        T_Q2_0: ("d", "qs"), T_Q4_K: ("d", "dmin", "sc", "mn", "qs"), T_IQ4_XS: ("d", "ls", "qs"),
    }[qw.kind]
    ts = [p[k] for k in order]
    while len(ts) < 5:
        ts.append(ts[0])
    return ts


def _kv8(device):
    t = dp4a_tables(device)
    if "kv8" not in t:
        t["kv8"] = torch.tensor(gq.IQ4_NL.kvalues, dtype=torch.int8, device=device)
    return t["kv8"]


def mma_q8(
    xq8, qw: QWeight, out: torch.Tensor, *, m: int, moe=None, topk: int = 1, gather: bool = False,
    row0: int = 0, n: int | None = None, out_col0: int = 0, bm: int = 32, bn: int = 64, nw: int = 4,
) -> torch.Tensor:
    """Prefill GEMM on int8 tensor cores. `moe` = (sorted_ids, expert_ids, num_post_pad) from
    moe_align_block_size(block=bm); then `m` is the number of flat routed rows."""
    xq, xs, xsum = xq8
    k = qw.k
    x8 = xq.view(torch.int8)
    n = qw.n - row0 if n is None else n
    t = dp4a_tables(out.device)
    if moe is not None:
        sid, eid, npp = moe
        grid = (sid.shape[0] // bm, triton.cdiv(n, bn))
        es = qw.expert_scale
    else:
        sid = eid = npp = xs
        grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
        es = None
    _mma_q8_kernel[grid](
        x8, xs, xsum, out, es if es is not None else xs,
        *_parts_mma(qw),
        t["iq2xxs"], t["iq2xs"], t["iq1s"], t["smask"], _kv8(out.device),
        sid, eid, npp,
        m, out.stride(0), out_col0, row0,
        N=n, K=k, NB=qw.nb, NUM_W_ROWS=qw.n,
        KIND=qw.kind, MOE=moe is not None, TOPK=topk, GATHER=gather,
        HAS_ESCALE=es is not None, OUT_F32=out.dtype == torch.float32, BM=bm, BN=bn, num_warps=nw,
    )
    return out


# ============================================================================= prefill (multi-row dp4a)
@triton.jit
def _sb_dot_rows(
    KIND: tl.constexpr,
    P0, P1, P2, P3, P4,
    G_IQ2XXS, G_IQ2XS, G_IQ1S, SMASK, KV2,
    wrow, wmask, b,
    xw, xs, xsum,  # [BM, 64 | 16], [BM, 8 | 2], [BM, 8 | 2]
    NB: tl.constexpr,
):
    """fp32 [BM, BN]: rows of `xw` dotted with weight rows `wrow` over one superblock.
    The weight words are decoded once and reused by every activation row."""
    BN: tl.constexpr = wrow.shape[0]
    BM: tl.constexpr = xw.shape[0]
    blk = wrow * NB + b
    m2 = wmask[:, None]
    d = tl.load(P0 + blk, mask=wmask, other=0.0).to(tl.float32)
    if KIND == 3:  # Q2_0
        byt = tl.load(P1 + blk[:, None] * 16 + tl.arange(0, 16)[None, :], mask=m2, other=0).to(tl.int32)
        w = (byt & 3) | ((byt & 0xC) << 6) | ((byt & 0x30) << 12) | ((byt & 0xC0) << 18)
        dp = _dp4a(w[None, :, :], xw[:, None, :], tl.zeros((BM, BN, 16), dtype=tl.int32))
        dp = tl.sum(tl.reshape(dp, (BM, BN, 2, 8)), axis=3).to(tl.float32)
        return d[None, :] * tl.sum(dp * xs[:, None, :] - xsum[:, None, :], axis=2)
    else:
        l = tl.arange(0, 4)
        if KIND == 4:  # Q4_K
            dmin = tl.load(P1 + blk, mask=wmask, other=0.0).to(tl.float32)
            sc = tl.load(P2 + blk[:, None] * 8 + tl.arange(0, 8)[None, :], mask=m2, other=0).to(tl.float32)
            mn = tl.load(P3 + blk[:, None] * 8 + tl.arange(0, 8)[None, :], mask=m2, other=0).to(tl.float32)
            w = tl.reshape(tl.load(P4 + blk[:, None] * 32 + tl.arange(0, 32)[None, :], mask=m2, other=0), (BN, 4, 8))
            w8 = tl.reshape(tl.permute(tl.join(w & 0x0F0F0F0F, (w >> 4) & 0x0F0F0F0F), (0, 1, 3, 2)), (BN, 8, 8))
            x8 = tl.reshape(xw, (BM, 8, 8))
            dp = tl.sum(_dp4a(w8[None], x8[:, None], tl.zeros((BM, BN, 8, 8), dtype=tl.int32)), axis=3).to(tl.float32)
            return tl.sum((d[:, None] * sc)[None] * dp * xs[:, None, :] - (dmin[:, None] * mn)[None] * xsum[:, None, :], axis=2)
        else:
            if KIND == 5:  # IQ4_XS
                ls = tl.load(P1 + blk[:, None] * 8 + tl.arange(0, 8)[None, :], mask=m2, other=0).to(tl.float32)
                byt = tl.load(P2 + blk[:, None] * 128 + tl.arange(0, 128)[None, :], mask=m2, other=0).to(tl.int32)
                t = tl.reshape(tl.load(KV2 + byt), (BN, 8, 4, 4))
                sh = (8 * tl.arange(0, 4))[None, None, None, :]
                wlo = tl.sum((t & 255) << sh, axis=3)
                whi = tl.sum(((t >> 16) & 255) << sh, axis=3)
                xlo, xhi = tl.split(tl.permute(tl.reshape(xw, (BM, 8, 2, 4)), (0, 1, 3, 2)))
            else:
                xlo, xhi = tl.split(tl.reshape(xw, (BM, 8, 4, 2)))
                if KIND == 1:  # IQ2_XXS
                    aux = tl.load(P1 + blk[:, None] * 16 + tl.arange(0, 16)[None, :], mask=m2, other=0)
                    aux0, aux1 = tl.split(tl.reshape(aux, (BN, 8, 2)))
                    gi = (aux0[:, :, None] >> (8 * l)[None, None, :]) & 255
                    si = (aux1[:, :, None] >> (7 * l)[None, None, :]) & 127
                    G = G_IQ2XXS
                elif KIND == 2:  # IQ2_XS
                    q = tl.load(P1 + blk[:, None] * 32 + tl.arange(0, 32)[None, :], mask=m2, other=0).to(tl.int32) & 0xFFFF
                    q = tl.reshape(q, (BN, 8, 4))
                    gi = q & 511
                    si = q >> 9
                    G = G_IQ2XS
                else:  # IQ1_S
                    qs = tl.load(P1 + blk[:, None] * 32 + tl.arange(0, 32)[None, :], mask=m2, other=0).to(tl.int32)
                    qh = tl.load(P2 + blk[:, None] * 8 + tl.arange(0, 8)[None, :], mask=m2, other=0).to(tl.int32) & 0xFFFF
                    gi = tl.reshape(qs, (BN, 8, 4)) | (((qh[:, :, None] >> (3 * l)[None, None, :]) & 7) << 8)
                    si = gi
                    G = G_IQ1S
                wlo = tl.load(G + 2 * gi)
                whi = tl.load(G + 2 * gi + 1)
                if KIND != 0:
                    mlo = tl.load(SMASK + 2 * si)
                    mhi = tl.load(SMASK + 2 * si + 1)
                    wlo = (wlo ^ mlo) + (mlo & 0x01010101)
                    whi = (whi ^ mhi) + (mhi & 0x01010101)
            z = tl.zeros((BM, BN, 8, 4), dtype=tl.int32)
            dp = _dp4a(whi[None], xhi[:, None], _dp4a(wlo[None], xlo[:, None], z))  # [BM, BN, 8, 4]
            if KIND == 2:
                sc = tl.load(P2 + blk[:, None] * 8 + tl.arange(0, 8)[None, :], mask=m2, other=0).to(tl.int32)
                db = d[:, None, None] * (0.5 + tl.join(sc & 15, (sc >> 4) & 15).to(tl.float32)) * 0.25
                dp2 = tl.sum(tl.reshape(dp, (BM, BN, 8, 2, 2)), axis=4).to(tl.float32)
                return tl.sum(tl.sum(db[None] * dp2, axis=3) * xs[:, None, :], axis=2)
            else:
                dps = tl.sum(dp, axis=3).to(tl.float32)  # [BM, BN, 8]
                if KIND == 1:
                    db = d[:, None] * (0.5 + ((aux1 >> 28) & 15).to(tl.float32)) * 0.25
                    return tl.sum(db[None] * dps * xs[:, None, :], axis=2)
                elif KIND == 0:
                    dl = d[:, None] * (2 * ((qh >> 12) & 7) + 1).to(tl.float32)
                    delta = tl.where((qh & 0x8000) != 0, -0.125, 0.125)
                    return tl.sum(dl[None] * (dps * xs[:, None, :] + (delta[None]) * xsum[:, None, :]), axis=2)
                else:
                    return tl.sum((d[:, None] * ls)[None] * dps * xs[:, None, :], axis=2)


@triton.jit
def _grouped_q8_kernel(
    XQ, XS, XSUM, Out, EScale,
    P0, P1, P2, P3, P4,
    G_IQ2XXS, G_IQ2XS, G_IQ1S, SMASK, KV2,
    SortedIds, ExpertIds, NumPostPad,
    M, stride_out, out_col0, row0, E_LO, E_HI,
    N: tl.constexpr, K: tl.constexpr, NB: tl.constexpr, NUM_W_ROWS: tl.constexpr,
    KIND: tl.constexpr, MOE: tl.constexpr, TOPK: tl.constexpr, GATHER: tl.constexpr,
    HAS_ESCALE: tl.constexpr, OUT_F32: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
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
    vm = valid[:, None]
    if KIND == 3:
        for b in range(NB):
            xw = tl.load(XQ + xrows[:, None] * (K // 4) + b * 16 + tl.arange(0, 16)[None, :], mask=vm, other=0)
            xs = tl.load(XS + xrows[:, None] * (K // 32) + b * 2 + tl.arange(0, 2)[None, :], mask=vm, other=0.0)
            xsum = tl.load(XSUM + xrows[:, None] * (K // 32) + b * 2 + tl.arange(0, 2)[None, :], mask=vm, other=0.0)
            acc += _sb_dot_rows(KIND, P0, P1, P2, P3, P4, G_IQ2XXS, G_IQ2XS, G_IQ1S, SMASK, KV2,
                                wrow, cmask, b, xw, xs, xsum, NB)
    else:
        for b in range(NB):
            xw = tl.load(XQ + xrows[:, None] * (K // 4) + b * 64 + tl.arange(0, 64)[None, :], mask=vm, other=0)
            xs = tl.load(XS + xrows[:, None] * (K // 32) + b * 8 + tl.arange(0, 8)[None, :], mask=vm, other=0.0)
            xsum = tl.load(XSUM + xrows[:, None] * (K // 32) + b * 8 + tl.arange(0, 8)[None, :], mask=vm, other=0.0)
            acc += _sb_dot_rows(KIND, P0, P1, P2, P3, P4, G_IQ2XXS, G_IQ2XS, G_IQ1S, SMASK, KV2,
                                wrow, cmask, b, xw, xs, xsum, NB)
    if HAS_ESCALE:
        acc = acc * tl.load(EScale + e)
    optr = Out + rows.to(tl.int64)[:, None] * stride_out + out_col0 + cols[None, :]
    omask = valid[:, None] & cmask[None, :]
    if OUT_F32:
        tl.store(optr, acc, mask=omask)
    else:
        tl.store(optr, acc.to(tl.bfloat16), mask=omask)


def grouped_q8(
    xq8, qw: QWeight, out: torch.Tensor, *, m: int, moe=None, topk: int = 1, gather: bool = False,
    row0: int = 0, n: int | None = None, out_col0: int = 0, bm: int = 8, bn: int = 16, nw: int = 4,
    erange: tuple[int, int] = (0, 1073741824),
) -> torch.Tensor:
    """Several activation rows per decoded weight tile (prefill / batched decode)."""
    xq, xs, xsum = xq8
    n = qw.n - row0 if n is None else n
    t = dp4a_tables(out.device)
    if moe is not None:
        sid, eid, npp = moe
        grid = (sid.shape[0] // bm, triton.cdiv(n, bn))
        es = qw.expert_scale
    else:
        sid = eid = npp = xs
        grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
        es = None
    _grouped_q8_kernel[grid](
        xq, xs, xsum, out, es if es is not None else xs,
        *_parts(qw),
        t["iq2xxs"], t["iq2xs"], t["iq1s"], t["smask"], t["kv2"],
        sid, eid, npp,
        m, out.stride(0), out_col0, row0, erange[0], erange[1],
        N=n, K=qw.k, NB=qw.nb, NUM_W_ROWS=qw.n,
        KIND=qw.kind, MOE=moe is not None, TOPK=topk, GATHER=gather,
        HAS_ESCALE=es is not None, OUT_F32=out.dtype == torch.float32, BM=bm, BN=bn, num_warps=nw,
    )
    return out
