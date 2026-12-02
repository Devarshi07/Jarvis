"""Correctness test for the NVFP4 decode kernel against a plain PyTorch reference.

Runs on the CPU through Triton's interpreter, so it never touches the GPU:
    TRITON_INTERPRET=1 envs/vllm/bin/python plugins/vllm_fp4attn/tests/test_kernel.py
On a free GPU (not while production is serving), drop TRITON_INTERPRET and pass --cuda.

The cache is built exactly like vLLM's FlashInfer backend lays it out
(`kv_cache[num_blocks, 2*H, page, full_dim]`, K heads then V heads, each side
`[data | scales]`), split with vLLM's own `nvfp4_split_data_scale`, and with a page
stride larger than the payload, as the hybrid (Mamba + attention) allocator produces.
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vllm_fp4attn.kernel import nvfp4_paged_decode  # noqa: E402

try:
    from vllm.utils.torch_utils import nvfp4_split_data_scale
except Exception:  # pragma: no cover - same logic as vLLM 0.34
    def nvfp4_split_data_scale(kv_side):
        n, d1, d2, full = kv_side.shape
        data_dim = full * 8 // 9
        scale_dim = full - data_dim
        base = kv_side.storage_offset()
        data = torch.as_strided(
            kv_side, (n, d1, d2, data_dim),
            (kv_side.stride(0), kv_side.stride(1) * data_dim // full, kv_side.stride(2) * data_dim // full, 1),
            base,
        )
        scale = torch.as_strided(
            kv_side, (n, d1, d2, scale_dim),
            (kv_side.stride(0), kv_side.stride(1) * scale_dim // full, kv_side.stride(2) * scale_dim // full, 1),
            base + d1 * d2 * data_dim,
        ).view(torch.float8_e4m3fn)
        return data, scale

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0])


def quantize_nvfp4(x: torch.Tensor, global_scale: float):
    """RTN NVFP4: x [..., D] -> (packed uint8 [..., D/2], fp8 scales [..., D/16])."""
    *lead, d = x.shape
    blocks = x.float().reshape(*lead, d // 16, 16)
    amax = blocks.abs().amax(-1)
    sf = (amax / (6.0 * global_scale)).clamp(max=448.0).to(torch.float8_e4m3fn)
    denom = sf.float().unsqueeze(-1) * global_scale
    y = torch.where(denom > 0, blocks / denom, torch.zeros_like(blocks))
    codes = (y.unsqueeze(-1) - E2M1).abs().argmin(-1).reshape(*lead, d).to(torch.uint8)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return packed, sf


def dequantize_nvfp4(packed: torch.Tensor, sf: torch.Tensor) -> torch.Tensor:
    """Without the global scale (vLLM folds it into bmm1/bmm2)."""
    codes = torch.stack([packed & 0xF, packed >> 4], -1).flatten(-2).long()
    vals = E2M1[codes]
    *lead, d = vals.shape
    return (vals.reshape(*lead, d // 16, 16) * sf.float().unsqueeze(-1)).reshape(*lead, d)


def build_case(layout, num_reqs, q_len, seq_lens, page, hkv=4, group=4, d=256, device="cpu", seed=0):
    g = torch.Generator().manual_seed(seed)
    max_pages_per_req = max(1, max((s + page - 1) // page for s in seq_lens))
    num_pages = num_reqs * max_pages_per_req + 3
    full = d // 2 + d // 16
    payload = 2 * hkv * page * full
    page_stride = payload + 4096  # hybrid allocator pads attention pages
    raw = torch.zeros(num_pages * page_stride, dtype=torch.uint8, device=device)
    if layout == "HND":
        cache = raw.as_strided((num_pages, 2 * hkv, page, full), (page_stride, page * full, full, 1))
        dims = (hkv, page)
    else:
        cache = raw.as_strided((num_pages, 2 * hkv, page, full), (page_stride, full, 2 * hkv * full, 1))
        dims = (page, hkv)
    side = hkv * page * full
    views = []
    for s in range(2):
        v = cache.as_strided((num_pages, *dims, full), (page_stride, dims[1] * full, full, 1), s * side)
        views.append(nvfp4_split_data_scale(v))
    (k_data, k_sf), (v_data, v_sf) = views

    k_scale, v_scale, sm_scale = 0.013, 0.021, d ** -0.5
    perm = torch.randperm(num_pages, generator=g)
    block_tables = torch.zeros(num_reqs, max_pages_per_req, dtype=torch.int32)
    q = torch.randn(num_reqs * q_len, hkv * group, d, generator=g).to(torch.bfloat16)
    k_ref, v_ref = [], []
    for b, sl in enumerate(seq_lens):
        pages = perm[b * max_pages_per_req:(b + 1) * max_pages_per_req]
        block_tables[b] = pages.to(torch.int32)
        k = torch.randn(sl, hkv, d, generator=g) * 2.0
        v = torch.randn(sl, hkv, d, generator=g)
        kq, ks = quantize_nvfp4(k, k_scale)
        vq, vs = quantize_nvfp4(v, v_scale)
        for t in range(sl):
            p, slot = int(pages[t // page]), t % page
            for tgt, src in ((k_data, kq), (v_data, vq)):
                (tgt[p, :, slot] if layout == "HND" else tgt[p, slot]).copy_(src[t].to(device))
            for tgt, src in ((k_sf, ks), (v_sf, vs)):
                (tgt[p, :, slot] if layout == "HND" else tgt[p, slot]).view(torch.uint8).copy_(src[t].view(torch.uint8).to(device))
        k_ref.append(dequantize_nvfp4(kq, ks) * k_scale)
        v_ref.append(dequantize_nvfp4(vq, vs) * v_scale)

    out_ref = torch.zeros(num_reqs * q_len, hkv * group, d)
    for b, sl in enumerate(seq_lens):
        if sl == 0:
            continue
        for qi in range(q_len):
            limit = sl - q_len + qi + 1
            for hq in range(hkv * group):
                h = hq // group
                logits = (k_ref[b][:limit, h] @ q[b * q_len + qi, hq].float()) * sm_scale
                out_ref[b * q_len + qi, hq] = torch.softmax(logits, 0) @ v_ref[b][:limit, h]

    to = lambda t: t.to(device)  # noqa: E731
    args = dict(
        query=to(q),
        kv_data=(k_data, v_data),
        kv_scales=(k_sf, v_sf),
        block_tables=to(block_tables),
        seq_lens=to(torch.tensor(seq_lens, dtype=torch.int32)),
        bmm1_scale=sm_scale * k_scale,
        bmm2_scale=v_scale,
        kv_layout=layout,
        q_len_per_req=q_len,
    )
    return args, out_ref


def run(device: str) -> int:
    fails = 0
    cases = [
        # layout, q_len, page, seq_lens, num_splits
        ("HND", 1, 16, [37], 4),
        ("HND", 2, 16, [37, 1, 130], 8),
        ("NHD", 2, 64, [200, 2], 4),
        ("HND", 1, 64, [300, 0, 65], 16),  # 0 = CUDA-graph padding row
        ("NHD", 1, 16, [5], 4),
        ("HND", 2, 64, [513], None),
        ("NHD", 3, 64, [300, 3, 129], 8),   # MTP k=2: 3 query tokens per request
        ("NHD", 1, 64, [2, 1], 64),          # 64 splits, almost all empty
    ]
    # fp32 output: the kernel's own error is ~1e-6 (fp32 dots under the interpreter), so a
    # one-position masking slip can't hide behind bf16 output rounding. On the GPU the dots are
    # bf16 x bf16 -> fp32 (P rounded to bf16), so the tolerance there is ~0.5%.
    tol = 1e-2 if device == "cuda" else 1e-4
    for layout, q_len, page, seq_lens, splits in cases:
        args, ref = build_case(layout, len(seq_lens), q_len, seq_lens, page, device=device)
        out = torch.full(args["query"].shape, float("nan"), dtype=torch.float32, device=device)
        nvfp4_paged_decode(**args, out=out, num_splits=splits)
        got = out.float().cpu()
        live = torch.tensor([sl > 0 for sl in seq_lens]).repeat_interleave(q_len)
        err = (got[live] - ref[live]).abs().max().item()
        rel = err / ref[live].abs().max().item()
        dead_zero = bool((got[~live] == 0).all()) if (~live).any() else True
        ok = rel < tol and torch.isfinite(got[live]).all() and dead_zero
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} layout={layout} q_len={q_len} page={page} seq_lens={seq_lens} "
              f"splits={splits}: max|err|={err:.2e} rel={rel:.2e}")
    # GQA group 8 (BLOCK_M 16 with q_len 2) and block_n 16/64 variants
    for group, q_len, bn in ((8, 2, 16), (4, 2, 64)):
        args, ref = build_case("NHD", 2, q_len, [150, 77], 16, hkv=2, group=group, device=device)
        out = torch.zeros(args["query"].shape, dtype=torch.float32, device=device)
        nvfp4_paged_decode(**args, out=out, num_splits=4, block_n=bn)
        rel = ((out.float().cpu() - ref).abs().max() / ref.abs().max()).item()
        ok = rel < tol
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} group={group} q_len={q_len} block_n={bn}: rel={rel:.2e}")
    return fails


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuda", action="store_true", help="run on the GPU (only when production is stopped)")
    a = ap.parse_args()
    sys.exit(1 if run("cuda" if a.cuda else "cpu") else 0)
