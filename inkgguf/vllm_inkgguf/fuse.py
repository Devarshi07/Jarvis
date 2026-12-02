"""Decode fusions of vLLM's small Inkling2 kernels (sm_120 has no native conv_mix).

On sm_120 vLLM runs each sublayer's hidden-stream short conv (`_sconv_kernel`) and the next
AttnRes mix (`_attn_res_row_kernel`) as two launches (96 + 96 per decode step). For small
batches, `_conv_mix_row_kernel` does both in one program per token: the conv row (written to
the conv-state cache and `conv_out` exactly like `_sconv_kernel`) stays in registers and is
the last mix source. Same arithmetic in the same order as the two vLLM kernels (bit-identical
outputs; checked by tests/test_fuse_small.py).

Only single-query mixes are fused: with several queries one program per (query, token) would
read `residual` while another overwrites it (`residual` may alias `conv_out`).
"""

import os

import torch

from vllm.models.inkling2.nvidia.ops.norm import rsqrt
from vllm.models.inkling2.nvidia.ops.sconv import _conv
from vllm.platforms import current_platform
from vllm.triton_utils import tl, tldevice, triton

ENABLED = os.environ.get("VLLM_INKGGUF_FUSE", "0") == "1"  # off: slower than vLLM's two PDL-overlapped kernels (6.9 vs 5.4 us)
MAX_TOKENS = 8


@triton.jit
def _conv_half(x_ptr, stride_x, cache_ptr, stride_c_blk, stride_c_h, stride_c_n, N, weight_ptr,
               stride_w0, stride_w1, pos_ptr, seq_idx_ptr, slot_ptr, block_table_ptr, stride_bt,
               max_blocks, qstart_ptr, scale, res_ptr, addend_ptr, conv_out_ptr, toff, coff, t_mask,
               c_mask, W: tl.constexpr, OFF: tl.constexpr, WS: tl.constexpr, H: tl.constexpr,
               C: tl.constexpr, HAS_RES: tl.constexpr, HAS_ADDEND: tl.constexpr,
               launch_pdl: tl.constexpr):
    # == _sconv_kernel's decode tile (BT=1, CACHE_FIRST) on channels `coff`
    y = _conv(
        x_ptr, stride_x, cache_ptr, tl.minimum(coff // WS, H - 1) * stride_c_h + OFF + coff % WS,
        stride_c_blk, stride_c_n, N, weight_ptr, stride_w0, stride_w1, pos_ptr, seq_idx_ptr,
        slot_ptr, block_table_ptr, stride_bt, max_blocks, qstart_ptr, scale, toff, coff, t_mask,
        c_mask, W, SKIP_IDLE_CACHE=False, CACHE_FIRST=True, tile_reads_cache=True,
        launch_pdl=launch_pdl,
    ).to(conv_out_ptr.dtype.element_ty)
    offs = toff[:, None] * C + coff[None, :]
    mask = t_mask[:, None] & c_mask[None, :]
    if HAS_ADDEND:
        acc = tl.load(addend_ptr + offs, mask, other=0).to(tl.float32)
        if HAS_RES:
            acc = tl.load(res_ptr + offs, mask, other=0).to(tl.float32) + acc
        y = (acc + y.to(tl.float32)).to(conv_out_ptr.dtype.element_ty)
    tl.store(conv_out_ptr + offs, y, mask=mask)
    return y


@triton.jit
def _src(Stack, stride_s, Last, conv, row_off, offs, mask, n, N_STACK: tl.constexpr,
         HAS_LAST: tl.constexpr):
    # == attn_res._load_source with Last = (last, addend = conv_out) or (conv_out, None)
    if n < N_STACK:
        x = tl.load(Stack + n * stride_s + row_off + offs, mask, other=0).to(tl.float32)
    else:
        if HAS_LAST:
            x = tl.load(Last + row_off + offs, mask, other=0).to(tl.float32)
            x = x + conv.to(tl.float32)
        else:
            x = conv.to(tl.float32)
    return x


@triton.jit
def _conv_mix_row_kernel(
    x_ptr, stride_x, cache_ptr, stride_c_blk, stride_c_h, stride_c_n, N, weight_ptr, stride_w0,
    stride_w1, pos_ptr, seq_idx_ptr, slot_ptr, block_table_ptr, stride_bt, max_blocks, qstart_ptr,
    scale, res_ptr, addend_ptr, conv_out_ptr,
    Stack, stride_s, Last, Queries, NormW, Out, T, eps, norm_eps,
    W: tl.constexpr, OFF: tl.constexpr, WS: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
    HAS_RES: tl.constexpr, HAS_ADDEND: tl.constexpr, HAS_LAST: tl.constexpr,
    N_STACK: tl.constexpr, NORMALIZE: tl.constexpr, APPLY_NORM: tl.constexpr,
    BLOCK_N: tl.constexpr, BLOCK_A: tl.constexpr, BLOCK_B: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    t = tl.program_id(0)
    toff = t + tl.arange(0, 1)
    t_mask = toff < T
    da = tl.arange(0, BLOCK_A)
    db = BLOCK_A + tl.arange(0, BLOCK_B)
    mask_a = da < D
    mask_b = db < D
    cargs = (x_ptr, stride_x, cache_ptr, stride_c_blk, stride_c_h, stride_c_n, N, weight_ptr,
             stride_w0, stride_w1, pos_ptr, seq_idx_ptr, slot_ptr, block_table_ptr, stride_bt,
             max_blocks, qstart_ptr, scale, res_ptr, addend_ptr, conv_out_ptr, toff)
    ca = _conv_half(*cargs, da, t_mask, mask_a, W, OFF, WS, H, D, HAS_RES, HAS_ADDEND, launch_pdl)
    cb = _conv_half(*cargs, db, t_mask, mask_b, W, OFF, WS, H, D, HAS_RES, HAS_ADDEND, False)
    ca = tl.reshape(ca, (BLOCK_A,))
    cb = tl.reshape(cb, (BLOCK_B,))

    # == _attn_res_row_kernel for query 0, token t
    row_off = t.to(tl.int64) * D
    n_idx = tl.arange(0, BLOCK_N)
    qa = tl.load(Queries + da, mask_a, other=0)
    qb = tl.load(Queries + db, mask_b, other=0)
    logits = tl.full((BLOCK_N,), float("-inf"), tl.float32)
    inv_rms = tl.zeros((BLOCK_N,), tl.float32)
    for n in tl.static_range(N_STACK + 1):
        xa = _src(Stack, stride_s, Last, ca, row_off, da, mask_a, n, N_STACK, HAS_LAST)
        xb = _src(Stack, stride_s, Last, cb, row_off, db, mask_b, n, N_STACK, HAS_LAST)
        rstd = rsqrt(tl.fma(tl.sum(xa * xa) + tl.sum(xb * xb), 1.0 / D, eps))
        inv_rms = tl.where(n_idx == n, rstd, inv_rms)
        dot = tl.sum(qa * xa) + tl.sum(qb * xb)
        logits = tl.where(n_idx == n, dot * rstd, logits)
    probs = tldevice.exp(logits - tl.max(logits))
    inv_sum = tl.div_rn(1.0, tl.sum(probs))
    if NORMALIZE:
        probs = probs * inv_rms
    acc_a = tl.zeros((BLOCK_A,), tl.float32)
    acc_b = tl.zeros((BLOCK_B,), tl.float32)
    for n in tl.static_range(N_STACK + 1):
        p = tl.sum(tl.where(n_idx == n, probs, 0.0))
        xa = _src(Stack, stride_s, Last, ca, row_off, da, mask_a, n, N_STACK, HAS_LAST)
        xb = _src(Stack, stride_s, Last, cb, row_off, db, mask_b, n, N_STACK, HAS_LAST)
        acc_a = tl.fma(p, xa, acc_a)
        acc_b = tl.fma(p, xb, acc_b)
    acc_a = acc_a * inv_sum
    acc_b = acc_b * inv_sum
    out = Out + row_off
    if APPLY_NORM:
        sum_sq = tl.sum(acc_a * acc_a) + tl.sum(acc_b * acc_b)
        out_rstd = rsqrt(tl.div_rn(sum_sq, D) + norm_eps)
        wa = tl.load(NormW + da, mask_a, other=0).to(tl.float32)
        wb = tl.load(NormW + db, mask_b, other=0).to(tl.float32)
        acc_a = acc_a * out_rstd * wa
        acc_b = acc_b * out_rstd * wb
    tl.store(out + da, acc_a.to(Out.dtype.element_ty), mask_a)
    tl.store(out + db, acc_b.to(Out.dtype.element_ty), mask_b)


def conv_mix_usable(conv_out, queries, sp) -> bool:
    return sp is None and queries.shape[0] == 1 and conv_out.shape[0] <= MAX_TOKENS


def conv_mix_fused(x, conv_weight, cache, positions, block_table, seq_idx, slot_mapping,
                   query_start, stream_offset, stream_width, conv_out, residual, addend, stack,
                   last, queries, norm_weight, norm_eps, eps=1e-6):
    """`short_conv` + `attn_res` of vllm's `conv_mix` fallback in one launch (see module doc)."""
    num_tokens, d = conv_out.shape
    assert x.stride(1) == 1 and cache.stride(3) == 1 and conv_out.is_contiguous()
    assert stack.stride(1) == d and stack.stride(2) == 1 and queries.is_contiguous()
    num_heads = cache.shape[1]
    width = conv_weight.shape[1]
    apply_norm = norm_weight is not None
    out = conv_out.new_empty((1, num_tokens, d), dtype=conv_out.dtype if apply_norm else torch.float32)
    block_a = triton.next_power_of_2(d + 1) // 2
    block_b = max(triton.next_power_of_2(d - block_a), 16)
    n_stack = stack.shape[0]
    _conv_mix_row_kernel[(num_tokens,)](
        x, x.stride(0), cache, cache.stride(0), cache.stride(1), cache.stride(2), cache.shape[2],
        conv_weight, conv_weight.stride(0), conv_weight.stride(1), positions, seq_idx,
        slot_mapping, block_table, block_table.stride(0), block_table.shape[1], query_start,
        (width + 1) ** -0.5, residual, addend, conv_out,
        stack, stack.stride(0), last, queries, norm_weight if apply_norm else queries, out,
        num_tokens, eps, norm_eps,
        W=width, OFF=stream_offset, WS=stream_width, H=num_heads, D=d,
        HAS_RES=residual is not None, HAS_ADDEND=addend is not None, HAS_LAST=last is not None,
        N_STACK=n_stack, NORMALIZE=True, APPLY_NORM=apply_norm,
        BLOCK_N=triton.next_power_of_2(n_stack + 1), BLOCK_A=block_a, BLOCK_B=block_b,
        launch_pdl=current_platform.is_arch_support_pdl(), num_warps=8, enable_fp_fusion=False,
    )
    return out


def install() -> None:
    import vllm.models.inkling2.nvidia.sconv as SC

    ref = SC.fused_conv_mix

    def conv_mix(x, conv_weight, cache, positions, block_table, seq_idx, slot_mapping, query_start,
                 stream_offset, stream_width, conv_out, residual, addend, stack, last, queries,
                 norm_weight, norm_eps, eps=1e-6, sp=None, halo=0, prefix_align=0):
        if conv_mix_usable(conv_out, queries, sp) and halo == 0 and x.dim() == 2:
            return conv_mix_fused(x, conv_weight, cache, positions, block_table, seq_idx,
                                  slot_mapping, query_start, stream_offset, stream_width, conv_out,
                                  residual, addend, stack, last, queries, norm_weight, norm_eps, eps)
        return ref(x, conv_weight, cache, positions, block_table, seq_idx, slot_mapping,
                   query_start, stream_offset, stream_width, conv_out, residual, addend, stack,
                   last, queries, norm_weight, norm_eps, eps, sp=sp, halo=halo,
                   prefix_align=prefix_align)

    conv_mix.reference = ref
    SC.fused_conv_mix = conv_mix
