"""Triton split-KV decode attention over vLLM/FlashInfer's NVFP4 paged KV cache.

Cache format (FlashInfer `nvfp4_quantize_append_paged_kv_cache_with_slot_mapping`,
checked against flashinfer/data/csrc/fp4_kv_dequantization.cu):
  * per (page, kv_head, token): D/2 bytes of packed E2M1, low nibble = even element;
  * per (page, kv_head, token): D/16 FP8-E4M3 block scales, one per 16 elements;
  * value = e2m1 * block_scale * global_scale, where the per-layer global K/V scales
    are already folded into vLLM's XQA bmm1_scale (sm_scale * k_scale) and
    bmm2_scale (v_scale), which this kernel takes as-is.

Dequant is branch-free bit placement: an E2M1 code `s e1 e0 m` shifted to bits 15 and
11..9 of an FP16 word is the right value times 2^-14, and an E4M3 byte's low 7 bits
shifted left by 7 (plus the sign) is the right value times 2^-8. Both constants are
folded into the per-block scale, so each element costs a few integer ops, a bitcast
and one multiply.

Decode is flash-decoding: grid (request, kv_head, split). Each program owns all
query rows of one KV head (GQA group x MTP query tokens, padded to BLOCK_M = 16 for
tl.dot) and one contiguous slice of the KV sequence, and writes an un-normalised
partial (acc, running max, running sum). A second kernel merges the splits. The split
count depends only on the batch size, and the split ranges are computed on the device
from seq_lens, so the launch is CUDA-graph safe.
"""
from __future__ import annotations

import functools
import os

import torch
import triton
import triton.language as tl

_LOG2E = 1.4426950408889634
# Triton's CPU interpreter multiplies bf16 bit patterns as integers in tl.dot, so tests
# under TRITON_INTERPRET=1 use fp32 dots; on the GPU the dots are bf16 x bf16 -> fp32.
_INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
# 2^14 (E2M1-in-FP16 placement) * 2^8 (E4M3-in-FP16 placement)
_FP4_FP8_PLACEMENT = float(2**22)


@triton.jit
def _dequant_nvfp4(data, scale_bytes, BLOCK_N: tl.constexpr, D: tl.constexpr, OUT_DT: tl.constexpr):
    """data: uint8 [BLOCK_N, D/2]; scale_bytes: uint8 [BLOCK_N, D/16] -> OUT_DT [BLOCK_N, D]."""
    sb = scale_bytes.to(tl.int32)
    sf = (((sb & 0x80) << 8) | ((sb & 0x7F) << 7)).to(tl.int16).to(tl.float16, bitcast=True)
    sf = sf.to(tl.float32) * 4194304.0  # 2^22, see _FP4_FP8_PLACEMENT
    sf = tl.reshape(tl.broadcast_to(sf[:, :, None], (BLOCK_N, D // 16, 8)), (BLOCK_N, D // 2))

    x = data.to(tl.int32)
    lo = x & 0xF
    hi = (x >> 4) & 0xF
    lo = (((lo & 8) << 12) | ((lo & 7) << 9)).to(tl.int16).to(tl.float16, bitcast=True)
    hi = (((hi & 8) << 12) | ((hi & 7) << 9)).to(tl.int16).to(tl.float16, bitcast=True)
    lo = lo.to(tl.float32) * sf
    hi = hi.to(tl.float32) * sf
    return tl.reshape(tl.join(lo, hi), (BLOCK_N, D)).to(OUT_DT)


@triton.jit
def _fp4_decode_split_kernel(
    Q, stride_qt, stride_qh,
    KD, VD, KS, VS,
    stride_dp, stride_dh, stride_dt,
    stride_sp, stride_sh, stride_st,
    BT, stride_bt,
    SL,
    WS_ACC, WS_ML,
    qk_scale_log2,
    PAGE: tl.constexpr,
    D: tl.constexpr, G: tl.constexpr, QLEN: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, NUM_SPLITS: tl.constexpr,
    DOT_DT: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.program_id(2)
    num_kv_heads = tl.num_programs(1)

    seq_len = tl.load(SL + b)
    per_split = tl.cdiv(tl.cdiv(seq_len, NUM_SPLITS), BLOCK_N) * BLOCK_N
    start = s * per_split
    end = tl.minimum(start + per_split, seq_len)

    rows = tl.arange(0, BLOCK_M)
    g = rows // QLEN
    qi = rows % QLEN
    row_ok = rows < G * QLEN
    row_limit = seq_len - QLEN + qi  # last KV position (inclusive) this query token sees

    d = tl.arange(0, D)
    q_ptrs = Q + (b * QLEN + qi)[:, None] * stride_qt + (h * G + g)[:, None] * stride_qh + d[None, :]
    q = tl.load(q_ptrs, mask=row_ok[:, None], other=0.0).to(DOT_DT)

    m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)

    dh = tl.arange(0, D // 2)
    ds = tl.arange(0, D // 16)
    for n0 in range(start, end, BLOCK_N):
        pos = n0 + tl.arange(0, BLOCK_N)
        p_ok = pos < end
        blk = tl.load(BT + b * stride_bt + pos // PAGE, mask=p_ok, other=0).to(tl.int64)
        slot = (pos % PAGE).to(tl.int64)
        dbase = blk * stride_dp + h * stride_dh + slot * stride_dt
        sbase = blk * stride_sp + h * stride_sh + slot * stride_st

        kd = tl.load(KD + dbase[:, None] + dh[None, :], mask=p_ok[:, None], other=0)
        ks = tl.load(KS + sbase[:, None] + ds[None, :], mask=p_ok[:, None], other=0)
        k = _dequant_nvfp4(kd, ks, BLOCK_N, D, DOT_DT)

        qk = tl.dot(q, tl.trans(k)) * qk_scale_log2
        visible = p_ok[None, :] & (pos[None, :] <= row_limit[:, None])
        qk = tl.where(visible, qk, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(qk, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(qk - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)

        vd = tl.load(VD + dbase[:, None] + dh[None, :], mask=p_ok[:, None], other=0)
        vs = tl.load(VS + sbase[:, None] + ds[None, :], mask=p_ok[:, None], other=0)
        v = _dequant_nvfp4(vd, vs, BLOCK_N, D, DOT_DT)
        acc = acc * alpha[:, None] + tl.dot(p.to(DOT_DT), v)
        m_i = m_new

    slot_id = (b * num_kv_heads + h) * NUM_SPLITS + s
    tl.store(WS_ACC + (slot_id * BLOCK_M + rows)[:, None] * D + d[None, :], acc)
    tl.store(WS_ML + (slot_id * BLOCK_M + rows) * 2, m_i)
    tl.store(WS_ML + (slot_id * BLOCK_M + rows) * 2 + 1, l_i)


@triton.jit
def _fp4_decode_combine_kernel(
    WS_ACC, WS_ML,
    O, stride_ot, stride_oh,
    v_scale,
    D: tl.constexpr, G: tl.constexpr, QLEN: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_D: tl.constexpr, NUM_SPLITS: tl.constexpr,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    dblk = tl.program_id(2)
    num_kv_heads = tl.num_programs(1)

    rows = tl.arange(0, BLOCK_M)
    g = rows // QLEN
    qi = rows % QLEN
    row_ok = rows < G * QLEN
    d = dblk * BLOCK_D + tl.arange(0, BLOCK_D)

    base = (b * num_kv_heads + h) * NUM_SPLITS
    m_max = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    for s in range(NUM_SPLITS):
        m_max = tl.maximum(m_max, tl.load(WS_ML + ((base + s) * BLOCK_M + rows) * 2))
    m_safe = tl.where(m_max == float("-inf"), 0.0, m_max)

    l_tot = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), tl.float32)
    for s in range(NUM_SPLITS):
        idx = (base + s) * BLOCK_M + rows
        w = tl.exp2(tl.load(WS_ML + idx * 2) - m_safe)
        l_tot += w * tl.load(WS_ML + idx * 2 + 1)
        acc += w[:, None] * tl.load(WS_ACC + idx[:, None] * D + d[None, :])

    out = acc * (v_scale / tl.where(l_tot > 0.0, l_tot, 1.0))[:, None]
    o_ptrs = O + (b * QLEN + qi)[:, None] * stride_ot + (h * G + g)[:, None] * stride_oh + d[None, :]
    tl.store(o_ptrs, out.to(O.dtype.element_ty), mask=row_ok[:, None])


@functools.cache
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def pick_num_splits(batch: int, num_kv_heads: int, device: torch.device) -> int:
    """Enough programs to cover every SM about twice; depends only on the batch shape."""
    sms = _num_sms(device.index or 0) if device.type == "cuda" else 36
    want = max(1, (2 * sms + batch * num_kv_heads - 1) // (batch * num_kv_heads))
    return int(min(64, max(4, triton.next_power_of_2(want))))


def nvfp4_paged_decode(
    query: torch.Tensor,
    kv_data: tuple[torch.Tensor, torch.Tensor],
    kv_scales: tuple[torch.Tensor, torch.Tensor],
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    bmm1_scale: float,
    bmm2_scale: float,
    out: torch.Tensor,
    kv_layout: str = "HND",
    q_len_per_req: int = 1,
    num_splits: int | None = None,
    block_n: int = 32,
    num_warps: int = 4,
) -> torch.Tensor:
    """Causal decode attention for `q_len_per_req` query tokens per request.

    query/out: [num_reqs * q_len_per_req (+ padding), num_qo_heads, D] (bf16/fp16)
    kv_data:   (K, V) uint8, [pages, H, page, D/2] (HND) or [pages, page, H, D/2] (NHD)
    kv_scales: (K, V) float8_e4m3fn (or uint8), same layout with D/16
    block_tables: int32 [num_reqs, max_pages]; seq_lens: int32 [num_reqs], KV length
    including the query tokens (their K/V are already in the cache).
    """
    k_data, v_data = kv_data
    k_sf, v_sf = (t.view(torch.uint8) for t in kv_scales)
    if kv_layout == "HND":
        _, num_kv_heads, page_size, half_d = k_data.shape
        dp, dh, dt = k_data.stride(0), k_data.stride(1), k_data.stride(2)
        sp, sh, st = k_sf.stride(0), k_sf.stride(1), k_sf.stride(2)
    elif kv_layout == "NHD":
        _, page_size, num_kv_heads, half_d = k_data.shape
        dp, dh, dt = k_data.stride(0), k_data.stride(2), k_data.stride(1)
        sp, sh, st = k_sf.stride(0), k_sf.stride(2), k_sf.stride(1)
    else:
        raise ValueError(f"unknown kv_layout {kv_layout!r}")
    if v_data.stride() != k_data.stride() or v_sf.stride() != k_sf.stride():
        raise ValueError("K and V caches must share strides")
    if k_data.stride(-1) != 1 or k_sf.stride(-1) != 1:
        raise ValueError("innermost KV dim must be contiguous")

    num_reqs = seq_lens.shape[0]
    rows = num_reqs * q_len_per_req
    if query.shape[0] < rows or out.shape[0] < rows or out.shape[1:] != query.shape[1:]:
        raise ValueError(f"query/out rows {query.shape[0]}/{out.shape[0]} < {num_reqs} reqs x {q_len_per_req}")
    if query.stride(-1) != 1 or out.stride(-1) != 1:
        raise ValueError("query/out head_dim must be contiguous")
    if block_n < 16 or block_n & (block_n - 1) or num_warps not in (1, 2, 4, 8, 16):
        raise ValueError(f"block_n must be a power of two >= 16 and num_warps 1-16, got {block_n}/{num_warps}")
    head_dim = query.shape[-1]
    num_qo_heads = query.shape[1]
    group = num_qo_heads // num_kv_heads
    if half_d * 2 != head_dim or head_dim % 16 or num_qo_heads % num_kv_heads:
        raise ValueError("unsupported head geometry")
    block_m = max(16, triton.next_power_of_2(group * q_len_per_req))
    if num_splits is None:
        num_splits = pick_num_splits(num_reqs, num_kv_heads, query.device)
    if num_reqs == 0:
        return out

    ws_acc = torch.empty(
        (num_reqs, num_kv_heads, num_splits, block_m, head_dim), dtype=torch.float32, device=query.device
    )
    ws_ml = torch.empty((num_reqs, num_kv_heads, num_splits, block_m, 2), dtype=torch.float32, device=query.device)

    _fp4_decode_split_kernel[(num_reqs, num_kv_heads, num_splits)](
        query, query.stride(0), query.stride(1),
        k_data, v_data, k_sf, v_sf,
        dp, dh, dt,
        sp, sh, st,
        block_tables, block_tables.stride(0),
        seq_lens,
        ws_acc, ws_ml,
        float(bmm1_scale) * _LOG2E,  # dequant already undoes the 2^-22 placement
        PAGE=page_size,
        D=head_dim, G=group, QLEN=q_len_per_req,
        BLOCK_M=block_m, BLOCK_N=block_n, NUM_SPLITS=num_splits,
        DOT_DT=tl.float32 if _INTERPRET else tl.bfloat16,
        num_warps=num_warps,
    )
    block_d = min(64, head_dim)
    _fp4_decode_combine_kernel[(num_reqs, num_kv_heads, head_dim // block_d)](
        ws_acc, ws_ml,
        out, out.stride(0), out.stride(1),
        float(bmm2_scale),
        D=head_dim, G=group, QLEN=q_len_per_req,
        BLOCK_M=block_m, BLOCK_D=block_d, NUM_SPLITS=num_splits,
        num_warps=4,
    )
    return out
