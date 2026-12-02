"""4-bit paged KV cache for Inkling 2 attention (SM12x Triton path).

Each (token, KV head) entry takes 144 bytes in place of 256 (fp8):

    [0, 64)    K, 4-bit, two per byte (element 2j in the low nibble)
    [64, 128)  V, same packing
    [128, 136) K scales, fp16, one per 32 elements
    [136, 144) V scales

Values are Q4_0-style: `x = (q - 8) * d` with `d = extreme / -8` per group of 32,
so the group's largest-magnitude element is exact. With `VLLM_INKGGUF_KV_ROT=1`
(the default) K and V are multiplied by a 128x128 Hadamard matrix before
quantization, which spreads outlier channels over the whole head. q is rotated
by the same matrix inside the attention kernel (so q.k is unchanged), and the
output is rotated back (H is symmetric and orthogonal).

A cache page (block) holds PAGE tokens for all KV heads, head-major:
`page * blk_stride + head * PAGE * ROW + slot * ROW`. The page is padded by vLLM
to the conv-state page size (131072 bytes = 8 heads x 112 tokens x 144 + 2048).

vLLM's prologue (short conv, K clip, V RMS norm, q/r clip, relative logits) is
kept as is: it writes K/V for the step's tokens to a bf16 staging buffer, and
`kv4_store` quantizes that buffer into the cache.
"""

import os

import torch

from vllm.triton_utils import tl, triton

D = 128
GROUP = 32
ROW = 144
PAGE = 112
ROT = os.environ.get("VLLM_INKGGUF_KV_ROT", "1") == "1"
_INV_SQRT_D = 0.08838834764831845  # 1 / sqrt(128)

MODE_OUT_LSE = 0
MODE_GATED = 1
MODE_PARTIAL = 2
_SHEAR_TILE = tl.constexpr(128)

_HM: dict = {}
_SCRATCH: dict = {}


def hadamard(dev) -> torch.Tensor:
    """Unnormalized 128x128 Sylvester Hadamard matrix (+-1, exact in bf16)."""
    key = str(dev)
    if key not in _HM:
        i = torch.arange(D)
        bits = i[:, None] & i[None, :]
        pc = torch.zeros_like(bits)
        for b in range(7):
            pc += (bits >> b) & 1
        _HM[key] = (1 - 2 * (pc % 2)).to(torch.bfloat16).to(dev).contiguous()
    return _HM[key]


def scratch(n: int, num_kv_heads: int, dev):
    """Staging buffer `(n, 1, H, 2D)` bf16 and staging slots `arange(n)` (reused)."""
    key = (str(dev), num_kv_heads)
    have = _SCRATCH.get(key)
    if have is None or have[0].shape[0] < n:
        cap = max(n, 256)
        have = (
            torch.empty((cap, 1, num_kv_heads, 2 * D), dtype=torch.bfloat16, device=dev),
            torch.arange(cap, dtype=torch.int64, device=dev),
        )
        _SCRATCH[key] = have
    return have[0][:n], have[1][:n]


@triton.jit
def _quant_store(x, base, mask, OFF: tl.constexpr, SOFF: tl.constexpr, BT: tl.constexpr,
                 D: tl.constexpr, GROUP: tl.constexpr):
    NG: tl.constexpr = D // GROUP
    xg = tl.reshape(x, (BT, NG, GROUP))
    mx = tl.max(xg, 2)
    mn = tl.min(xg, 2)
    ext = tl.where(-mn > mx, mn, mx)
    d16 = (ext * -0.125).to(tl.float16)
    dd = d16.to(tl.float32)
    inv = tl.where(dd == 0.0, 0.0, 1.0 / dd)
    q = tl.floor(xg * inv[:, :, None] + 0.5) + 8.0
    q = tl.minimum(tl.maximum(q, 0.0), 15.0).to(tl.int32)
    q = tl.reshape(q, (BT, D // 2, 2))
    lo, hi = tl.split(q)
    byte = (lo | (hi << 4)).to(tl.uint8)
    j = tl.arange(0, D // 2)
    tl.store(base[:, None] + OFF + j[None, :], byte, mask=mask[:, None])
    g = tl.arange(0, NG)
    sp = (base + SOFF).to(tl.pointer_type(tl.float16))
    tl.store(sp[:, None] + g[None, :], d16, mask=mask[:, None])


@triton.jit
def _kv4_store_kernel(Stage, Slots, Cache, Hm, T, stride_st, stride_sh, blk_stride,
                      D: tl.constexpr, GROUP: tl.constexpr, PAGE: tl.constexpr,
                      ROW: tl.constexpr, BT: tl.constexpr, ROT: tl.constexpr):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    h = tl.program_id(1)
    tm = t < T
    slot = tl.load(Slots + t, mask=tm, other=-1).to(tl.int64)
    ok = tm & (slot >= 0)
    safe = tl.maximum(slot, 0)
    base = (Cache.to(tl.pointer_type(tl.uint8)) + (safe // PAGE) * blk_stride
            + h * (PAGE * ROW) + (safe % PAGE) * ROW)
    d = tl.arange(0, D)
    src = Stage + t.to(tl.int64)[:, None] * stride_st + h * stride_sh + d[None, :]
    k = tl.load(src, mask=tm[:, None], other=0.0)
    v = tl.load(src + D, mask=tm[:, None], other=0.0)
    if ROT:
        hm = tl.load(Hm + d[:, None] * D + d[None, :])
        kf = tl.dot(k, hm) * 0.08838834764831845
        vf = tl.dot(v, hm) * 0.08838834764831845
    else:
        kf = k.to(tl.float32)
        vf = v.to(tl.float32)
    _quant_store(kf, base, ok, 0, 2 * D // 2, BT, D, GROUP)
    _quant_store(vf, base, ok, D // 2, 2 * D // 2 + 2 * (D // GROUP), BT, D, GROUP)


def kv4_store(stage: torch.Tensor, slots: torch.Tensor, kv_cache: torch.Tensor) -> None:
    """Quantize staging rows `(n, 1, H, 2D)` into the cache at `slots` (< 0: skip)."""
    n, _, h, _ = stage.shape
    if n == 0:
        return
    bt = 16
    _kv4_store_kernel[(triton.cdiv(n, bt), h)](
        stage, slots, kv_cache, hadamard(stage.device), n, stage.stride(0), stage.stride(2),
        kv_cache.stride(0) * kv_cache.element_size(),
        D=D, GROUP=GROUP, PAGE=PAGE, ROW=ROW, BT=bt, ROT=ROT, num_warps=4,
    )


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp2(-x * 1.4426950408889634))


@triton.jit
def _load4(row, valid, OFF: tl.constexpr, SOFF: tl.constexpr, BLOCK_N: tl.constexpr,
           D: tl.constexpr, GROUP: tl.constexpr):
    NG: tl.constexpr = D // GROUP
    j = tl.arange(0, D // 2)
    b = tl.load(row[:, None] + OFF + j[None, :], mask=valid[:, None], other=136).to(tl.int32)
    lo = (b & 15) - 8
    hi = (b >> 4) - 8
    x = tl.interleave(lo, hi).to(tl.float32)
    sp = (row + SOFF).to(tl.pointer_type(tl.float16))
    s = tl.load(sp[:, None] + tl.arange(0, NG)[None, :], mask=valid[:, None], other=0.0)
    x = tl.reshape(x, (BLOCK_N, NG, GROUP)) * s.to(tl.float32)[:, :, None]
    return tl.reshape(x, (BLOCK_N, D))


@triton.jit(do_not_specialize_on_alignment=["SeqLens", "num_tokens", "stride_lse_h"])
def _rel_attention4_kernel(
    Q, Cache, Hm, Rel, BlockTable, SeqLens, CuSeqlensQ, Out, Lse, Gate, Sink,
    softmax_scale, num_tokens, num_splits, blk_stride,
    stride_q_t, stride_q_h, stride_rel_t, stride_bt,
    stride_out_t, stride_out_h, stride_lse_h, stride_lse_t, stride_gate, stride_sink,
    H: tl.constexpr, G: tl.constexpr, D: tl.constexpr, E: tl.constexpr,
    PAGE: tl.constexpr, ROW: tl.constexpr, GROUP: tl.constexpr, WINDOW: tl.constexpr,
    MODE: tl.constexpr, ROT: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
):
    """`_rel_attention_kernel` of vLLM's attention_sm90.py reading the 4-bit cache."""
    TOKENS: tl.constexpr = BLOCK_M // G
    E_PAD: tl.constexpr = E + 256
    LOG2E: tl.constexpr = 1.4426950408889634
    m_tile = tl.program_id(0)
    kv_head = tl.program_id(1) // num_splits
    split = tl.program_id(1) % num_splits
    req = tl.program_id(2)
    q_start = tl.load(CuSeqlensQ + req)
    q_len = tl.load(CuSeqlensQ + req + 1) - q_start
    first_tok = m_tile * TOKENS
    if first_tok >= q_len:
        return
    seqlen_k = tl.load(SeqLens + req)
    past = seqlen_k - q_len

    rows = tl.arange(0, BLOCK_M)
    tok = first_tok + rows // G
    row_valid = (rows < TOKENS * G) & (tok < q_len)
    head = kv_head * G + rows % G
    token = (q_start + tok).to(tl.int64)
    pos = past + tok
    pos_lo = past + first_tok
    pos_hi = past + tl.minimum(first_tok + TOKENS, q_len) - 1
    n_lo = 0
    if WINDOW > 0:
        n_lo = tl.maximum(pos_lo - (WINDOW - 1), 0) // BLOCK_N
    n_hi = tl.minimum(pos_hi + 1, seqlen_k)
    n_hi = (n_hi + BLOCK_N - 1) // BLOCK_N
    num_iters = tl.maximum(n_hi - n_lo - split + num_splits - 1, 0) // num_splits

    offs_d = tl.arange(0, D)
    q = tl.load(
        Q + token[:, None] * stride_q_t + head[:, None] * stride_q_h + offs_d[None, :],
        mask=row_valid[:, None],
        other=0.0,
    )
    if ROT:
        hm = tl.load(Hm + offs_d[:, None] * D + offs_d[None, :])
        q = (tl.dot(q, hm) * 0.08838834764831845).to(Q.dtype.element_ty)
    tile_end = tl.minimum((tok // _SHEAR_TILE + 1) * _SHEAR_TILE, q_len)
    rel_base = (past + tile_end + 127) // 128 * 128 - E_PAD
    rel_row = Rel + token * stride_rel_t + head * E_PAD - rel_base

    qk_scale = softmax_scale * LOG2E
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, D], tl.float32)
    block_table = BlockTable + req.to(tl.int64) * stride_bt
    cache = Cache.to(tl.pointer_type(tl.uint8)) + kv_head * (PAGE * ROW)
    for i in range(num_iters):
        n = n_lo + split + i * num_splits
        keys = n * BLOCK_N + tl.arange(0, BLOCK_N)
        key_valid = keys < seqlen_k
        page = tl.load(block_table + keys // PAGE, mask=key_valid, other=0)
        row = cache + page.to(tl.int64) * blk_stride + (keys % PAGE) * ROW
        k = _load4(row, key_valid, 0, D, BLOCK_N, D, GROUP).to(q.dtype)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        dist = pos[:, None] - keys[None, :]
        visible = (dist >= 0) & key_valid[None, :]
        if WINDOW > 0:
            visible &= dist < WINDOW
        in_extent = visible & (dist < E) & row_valid[:, None]
        bias = tl.load(rel_row[:, None] + keys[None, :], mask=in_extent, other=0.0)
        s += bias.to(tl.float32) * LOG2E
        s = tl.where(visible, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - m_safe)
        p = tl.exp2(s - m_safe[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        v = _load4(row, key_valid, D // 2, D + 2 * (D // GROUP), BLOCK_N, D, GROUP).to(q.dtype)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    empty = l_i == 0.0
    o = acc / tl.where(empty, 1.0, l_i)[:, None]
    if ROT:
        # bf16 hi + lo halves keep ~16 mantissa bits through the +-1 matrix.
        o_hi = o.to(tl.bfloat16)
        o_lo = (o - o_hi.to(tl.float32)).to(tl.bfloat16)
        o = (tl.dot(o_hi, hm) + tl.dot(o_lo, hm)) * 0.08838834764831845
    lse2 = tl.where(empty, float("-inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))
    if MODE == 0:
        tl.store(
            Out + token[:, None] * stride_out_t + head[:, None] * stride_out_h + offs_d[None, :],
            o,
            mask=row_valid[:, None],
        )
        tl.store(Lse + head * stride_lse_h + token * stride_lse_t, lse2 * 0.6931471805599453,
                 mask=row_valid)
    elif MODE == 1:
        cols = head[:, None] * D + offs_d[None, :]
        gate = tl.load(Gate + token[:, None] * stride_gate + cols, mask=row_valid[:, None], other=0.0)
        sink = tl.load(Sink + token * stride_sink + head, mask=row_valid, other=0.0)
        o = o * _sigmoid(gate.to(tl.float32))
        o = o * _sigmoid(lse2 * 0.6931471805599453 - sink.to(tl.float32))[:, None]
        tl.store(Out + token[:, None] * stride_out_t + cols, o.to(Out.dtype.element_ty),
                 mask=row_valid[:, None])
    else:
        part = (split * num_tokens + token) * H + head
        tl.store(Lse + part, lse2, mask=row_valid)
        tl.store(Out + part[:, None] * D + offs_d[None, :], o, mask=row_valid[:, None])


def _block_m(max_query_len: int, group: int) -> int:
    rows = max_query_len * group
    return 16 if rows <= 16 else 32 if rows <= 32 else 64 if rows <= 64 else 128


def rel_attention4(q, kv_cache, out, lse, rel_logits, gate=None, sinks=None, *, num_kv_heads,
                   block_table, cache_seqlens, cu_seqlens_q, max_query_len, softmax_scale,
                   window, num_splits, mode) -> None:
    """Same contract as vLLM's `rel_attention` (non-draft), on the 4-bit cache."""
    num_tokens, num_heads, head_dim = q.shape
    assert head_dim == D and q.stride(2) == 1
    group = num_heads // num_kv_heads
    extent = rel_logits.shape[2] - 256
    assert rel_logits.stride(1) == rel_logits.shape[2] and rel_logits.stride(2) == 1
    gate = q if gate is None else gate
    sinks = q if sinks is None else sinks
    if lse is None:
        lse = out
    block_m = _block_m(max_query_len, group)
    grid = (triton.cdiv(max_query_len, block_m // group), num_kv_heads * num_splits,
            cache_seqlens.shape[0])
    if mode == MODE_OUT_LSE:
        out_strides = (out.stride(0), out.stride(1), lse.stride(0), lse.stride(1))
    elif mode == MODE_GATED:
        out_strides = (out.stride(0), 0, 0, 0)
    else:
        out_strides = (0, 0, 0, 0)
    _rel_attention4_kernel[grid](
        q, kv_cache, hadamard(q.device), rel_logits, block_table, cache_seqlens, cu_seqlens_q,
        out, lse, gate, sinks, softmax_scale, num_tokens, num_splits,
        kv_cache.stride(0) * kv_cache.element_size(),
        q.stride(0), q.stride(1), rel_logits.stride(0), block_table.stride(0),
        *out_strides, gate.stride(0), sinks.stride(0),
        H=num_heads, G=group, D=D, E=extent, PAGE=PAGE, ROW=ROW, GROUP=GROUP, WINDOW=window,
        MODE=mode, ROT=ROT, BLOCK_M=block_m,
        BLOCK_N=64 if block_m >= 128 else 128 if block_m <= 32 else 64,
        num_warps=8 if block_m >= 128 else 4,
        num_stages=2,
    )


def decode_attention4(q, kv_cache, rel_logits, gate, sinks, out, *, num_kv_heads, block_table,
                      cache_seqlens, cu_seqlens_q, max_query_len, num_actual_tokens,
                      softmax_scale, is_local, num_splits) -> None:
    """vLLM's `rel_decode_attention` (SM12x branch) on the 4-bit cache."""
    from vllm.models.inkling2.nvidia.ops.attention import _rel_decode_combine_kernel
    from vllm.platforms import current_platform

    num_tokens, num_heads, head_dim = q.shape
    extent = rel_logits.shape[2] - 256
    fuse_gate = num_splits == 1
    o_part = q.new_empty((0 if fuse_gate else num_splits, *q.shape), dtype=torch.float32)
    lse_part = q.new_empty((0 if fuse_gate else num_splits, num_tokens, num_heads),
                           dtype=torch.float32)
    rel_attention4(
        q, kv_cache, out if fuse_gate else o_part, None if fuse_gate else lse_part, rel_logits,
        gate, sinks, num_kv_heads=num_kv_heads, block_table=block_table,
        cache_seqlens=cache_seqlens, cu_seqlens_q=cu_seqlens_q, max_query_len=max_query_len,
        softmax_scale=softmax_scale, window=extent if is_local else 0, num_splits=num_splits,
        mode=MODE_GATED if fuse_gate else MODE_PARTIAL,
    )
    if fuse_gate:
        out[num_actual_tokens:].zero_()
        return
    if num_tokens * num_heads >= 512:
        block_d, num_warps = head_dim, 2 if num_splits > 32 else 1
    else:
        block_d, num_warps = 32, 4
    _rel_decode_combine_kernel[(num_tokens, num_heads, head_dim // block_d)](
        o_part, lse_part, gate, sinks, out, num_tokens, num_actual_tokens,
        gate.stride(0), sinks.stride(0),
        H=num_heads, D=head_dim, NUM_SPLITS=num_splits,
        BLOCK_S=triton.next_power_of_2(num_splits), BLOCK_D=block_d, GATED=True,
        num_warps=num_warps, launch_pdl=current_platform.is_arch_support_pdl(),
    )


def dequant_ref(kv_cache: torch.Tensor, slots: torch.Tensor, num_kv_heads: int):
    """Python reference: K, V `(n, H, D)` fp32 at `slots` (un-rotated)."""
    blk = kv_cache.stride(0) * kv_cache.element_size()
    base = kv_cache.data_ptr()
    nbytes = (kv_cache.shape[0] - 1) * blk + num_kv_heads * PAGE * ROW
    u8 = torch.empty(0, dtype=torch.uint8, device=kv_cache.device)
    u8.set_(kv_cache.untyped_storage(), kv_cache.storage_offset() * kv_cache.element_size(),
            (nbytes,), (1,))
    assert u8.data_ptr() == base
    out_k, out_v = [], []
    hm = hadamard(kv_cache.device).float() * _INV_SQRT_D
    for s in slots.tolist():
        ks, vs = [], []
        for h in range(num_kv_heads):
            o = (s // PAGE) * blk + h * PAGE * ROW + (s % PAGE) * ROW
            e = u8[o:o + ROW]
            def un(nib, sc):
                lo = (nib & 15).int() - 8
                hi = (nib >> 4).int() - 8
                x = torch.stack([lo, hi], -1).reshape(D).float()
                d = sc.view(torch.float16).float()
                return (x.view(D // GROUP, GROUP) * d[:, None]).reshape(D)
            k = un(e[:64], e[128:136].clone())
            v = un(e[64:128], e[136:144].clone())
            if ROT:
                k, v = k @ hm, v @ hm
            ks.append(k)
            vs.append(v)
        out_k.append(torch.stack(ks))
        out_v.append(torch.stack(vs))
    return torch.stack(out_k), torch.stack(out_v)


# --------------------------------------------------------------------------- vLLM integration
def _kv_cache_layer_config4(vllm_config, num_kv_heads, head_dim, sliding_window):
    """PAGE-token pages of ROW-byte entries (vLLM pads them to the conv-state page)."""
    from vllm.models.inkling2.nvidia import attention as A

    assert head_dim == D, head_dim
    spec = A.AttentionSpec(block_size=PAGE, num_kv_heads=num_kv_heads, head_size=ROW // 2,
                           dtype=torch.uint8)
    if sliding_window is not None:
        return A.SlidingWindowManager.layer_config(spec, sliding_window=sliding_window)
    return A.FullAttentionManager.layer_config(spec)


def _attention4(self, positions, q, r, gate, sinks, k, v, k_dynamic, v_dynamic, tau, output,
                pass_idx: int = 0) -> None:
    """`Inkling2Attention._attention` (SM12x path) on the 4-bit cache."""
    from vllm.forward_context import get_forward_context
    from vllm.models.inkling2.nvidia.ops.attention import gate_sink
    from vllm.models.inkling2.nvidia.ops.sconv import attention_prologue
    from vllm.models.inkling2.nvidia.sconv import conv_metadata

    num_tokens = q.shape[0]
    q = q.view(num_tokens, self.num_heads, self.head_dim)
    attn_metadata = get_forward_context().attn_metadata
    layer_name, kv_cache = self._pass_cache(pass_idx)
    conv_state = self.conv_states[pass_idx]
    md = None
    if isinstance(attn_metadata, dict) and kv_cache.numel() > 0:
        md = attn_metadata[layer_name]
    num_decodes, num_decode_tokens, decode_splits = 0, 0, 0
    if md is not None:
        num_decodes, num_decode_tokens, decode_splits = self._plan_decode(md, num_tokens)
    clipped_q = q.new_empty(q.shape)
    rel_logits = q.new_empty((num_tokens + 128, self.num_heads, self.rel_extent + 256))
    if md is not None:
        conv_md = conv_metadata(conv_state)
        slots = md.slot_mapping
        stage, stage_slots = scratch(slots.shape[0], self.num_kv_heads, q.device)
        attention_prologue(
            q, r.view(num_tokens, self.num_heads, self.d_rel), k, v,
            self.q_scale, self.r_scale, tau, self.rel_proj_shifted,
            self.k_sconv.conv_weight, self.v_sconv.conv_weight, k_dynamic, v_dynamic,
            conv_state.kv_cache, positions, conv_md.block_table, conv_md.seq_idx,
            conv_md.slot_mapping, conv_md.query_start,
            stage[..., :D], stage[..., D:], stage_slots,
            clipped_q, rel_logits, md.query_start_loc, md.seq_lens,
            clip_threshold=self.qk_clip, rel_threshold=self.rel_clip, norm_eps=self.eps,
        )
        kv4_store(stage, slots, kv_cache)
    if decode_splits:
        mixed = num_decodes < md.seq_lens.shape[0]
        nt = md.num_decode_tokens if mixed else md.num_actual_tokens
        max_query_len = md.max_query_len
        if mixed:
            max_query_len = min(self.max_decode_query_len, nt - num_decodes + 1)
        decode_attention4(
            clipped_q[:num_decode_tokens], kv_cache, rel_logits, gate[:num_decode_tokens],
            sinks[:num_decode_tokens], output[:num_decode_tokens],
            num_kv_heads=self.num_kv_heads, block_table=md.block_table[:num_decodes],
            cache_seqlens=md.seq_lens[:num_decodes],
            cu_seqlens_q=md.query_start_loc[: num_decodes + 1], max_query_len=max_query_len,
            num_actual_tokens=nt, softmax_scale=self.scaling, is_local=self.is_local,
            num_splits=decode_splits,
        )
    if num_decode_tokens < num_tokens:
        out = q.new_empty((num_tokens - num_decode_tokens, self.num_heads, self.head_dim),
                          dtype=torch.float32)
        lse = q.new_empty((self.num_heads, out.shape[0]), dtype=torch.float32)
        if md is not None:
            nt = md.num_actual_tokens - (md.num_decode_tokens if num_decodes else 0)
            cu = md.query_start_loc[num_decodes:]
            if num_decodes:
                cu = cu - md.num_decode_tokens
            rel_attention4(
                clipped_q[num_decode_tokens:][:nt], kv_cache, out, lse,
                rel_logits[num_decode_tokens:], num_kv_heads=self.num_kv_heads,
                block_table=md.block_table[num_decodes:], cache_seqlens=md.seq_lens[num_decodes:],
                cu_seqlens_q=cu, max_query_len=md.max_query_len, softmax_scale=self.scaling,
                window=self.sliding_window if self.is_local else 0, num_splits=1,
                mode=MODE_OUT_LSE,
            )
            out[nt:].zero_()
            lse[:, nt:].zero_()
        else:
            out.zero_()
            lse.zero_()
        gate_sink(out, gate[num_decode_tokens:], lse.t(), sinks[num_decode_tokens:],
                  output[num_decode_tokens:])


_CONV_CFG_ORIG = None


def _conv_kv_cache_config(self, vllm_config):
    """Grow the conv-state block until its page is at least the 4-bit attention page, so
    the attention page is padded (1.6 %) rather than the conv page (~2x, per sequence)."""
    from dataclasses import replace

    cfg = _CONV_CFG_ORIG(self, vllm_config)
    attn_page = self.num_kv_heads * PAGE * ROW
    f = 1
    while cfg.spec.page_size_bytes * f < attn_page:
        f *= 2
    if f == 1:
        return cfg
    return replace(cfg, spec=replace(cfg.spec, block_size=cfg.spec.block_size * f))


def install() -> None:
    global _CONV_CFG_ORIG
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture
    from vllm.models.inkling.nvidia.sconv_swa_attn import InklingConvState
    from vllm.models.inkling2.nvidia import attention as A

    A._kv_cache_layer_config = _kv_cache_layer_config4
    _CONV_CFG_ORIG = InklingConvState.get_kv_cache_config
    InklingConvState.get_kv_cache_config = _conv_kv_cache_config
    A.Inkling2Attention._attention = eager_break_during_capture(_attention4)
