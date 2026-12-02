"""GPU benchmark: Triton NVFP4 decode vs vLLM's XQA on the same cache.

ONLY RUN WHILE PRODUCTION (llm-vllm) IS STOPPED: it allocates ~0.9 GiB of VRAM (FlashInfer's
394 MiB workspace outside serve.sh, plus ~0.45 GiB of KV at 3 x 131072 tokens).

    envs/vllm/bin/python plugins/vllm_fp4attn/bench.py                 # defaults below
    envs/vllm/bin/python plugins/vllm_fp4attn/bench.py --lens 65536 131072 --batch 1 3

Each case is one attention layer of the production model (16 query heads, 4 KV heads,
head_dim 256, MTP k=1, so 2 query tokens per request), NHD layout and 64-token pages, which
is what vLLM hands XQA here (the hybrid allocator's 1024-token block is viewed as 64-token
kernel pages). Both kernels are timed inside CUDA graphs, as in serving; the report shows
microseconds per call and effective KV bandwidth. Multiply by 8 (full-attention layers) for
the per-step cost.

Agreement is checked separately on REAL quantized K/V with peaked attention (the test's
`build_case`), because on random bytes softmax is nearly uniform and a masking slip would only
move the output by ~1/L. The draft mask is built exactly like vLLM's: one causal mask per
request, [batch, q_len, words].
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vllm_fp4attn.kernel import nvfp4_paged_decode, pick_num_splits  # noqa: E402

HQ, HKV, D = 16, 4, 256


def make_cache(num_reqs: int, seq_len: int, page: int, layout: str, gen: torch.Generator):
    pages_per_req = (seq_len + page - 1) // page
    num_pages = num_reqs * pages_per_req
    shape = (num_pages, HKV, page) if layout == "HND" else (num_pages, page, HKV)
    data = [torch.randint(0, 256, (*shape, D // 2), dtype=torch.uint8, device="cuda", generator=gen) for _ in range(2)]
    # scales in a realistic E4M3 range (~0.5 .. 8)
    scales = [
        (torch.rand((*shape, D // 16), device="cuda", generator=gen) * 7.5 + 0.5).to(torch.float8_e4m3fn)
        for _ in range(2)
    ]
    perm = torch.randperm(num_pages, device="cuda", generator=gen).to(torch.int32)
    block_tables = perm.view(num_reqs, pages_per_req).contiguous()
    return tuple(data), tuple(scales), block_tables


def graph_time(fn, iters: int) -> float:
    fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    g.replay()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        g.replay()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000 / iters  # us


def agreement(xqa, ws, vllm_mask, a) -> None:
    """Triton vs XQA on real NVFP4-quantized K/V (peaked attention) and vs the fp32 reference."""
    sys.path.insert(0, str(Path(__file__).resolve().parent / "tests"))
    from test_kernel import build_case

    for batch, lens in ((1, [700]), (3, [700, 2, 1900])):
        args, ref = build_case(a.layout, batch, a.q_len, lens, a.page, device="cuda")
        o_x = torch.zeros(args["query"].shape, dtype=torch.bfloat16, device="cuda")
        o_t = torch.zeros_like(o_x)
        xqa(query=args["query"], kv_cache=args["kv_data"], kv_cache_sf=args["kv_scales"], workspace_buffer=ws,
            block_tables=args["block_tables"], seq_lens=args["seq_lens"], max_seq_len=max(lens),
            bmm1_scale=args["bmm1_scale"], bmm2_scale=args["bmm2_scale"], window_left=-1, out=o_x,
            sinks=None, kv_layout=a.layout, q_len_per_req=a.q_len, mask=vllm_mask(batch), q_cu_seq_lens=None)
        nvfp4_paged_decode(**args, out=o_t)
        torch.cuda.synchronize()
        scale = ref.abs().max().item()
        d_tx = (o_t.float() - o_x.float()).abs().max().item() / scale
        d_tr = (o_t.float().cpu() - ref).abs().max().item() / scale
        d_xr = (o_x.float().cpu() - ref).abs().max().item() / scale
        ok = d_tx < 2e-2 and d_tr < 2e-2
        print(f"{'PASS' if ok else 'FAIL'} agreement batch={batch} lens={lens}: "
              f"|triton-xqa|={d_tx:.1e}  |triton-ref|={d_tr:.1e}  |xqa-ref|={d_xr:.1e} (relative to max|ref|)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lens", type=int, nargs="+", default=[4096, 32768, 65536, 131072])
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--q-len", type=int, default=2)
    ap.add_argument("--page", type=int, default=64, help="attention block size vLLM picked (see startup log)")
    ap.add_argument("--layout", default="NHD", choices=["HND", "NHD"])
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--splits", type=int, nargs="*", default=[], help="extra split counts to sweep")
    ap.add_argument("--block-n", type=int, nargs="+", default=[32, 64])
    ap.add_argument("--warps", type=int, nargs="+", default=[4])
    a = ap.parse_args()

    from vllm.v1.attention.backends.flashinfer import (
        _get_trtllm_workspace_buffer,
        _make_xqa_draft_block_mask,
        flashinfer_xqa_batch_decode_with_kv_cache as xqa,
    )

    def vllm_mask(batch: int):
        if a.q_len <= 1:
            return None
        per_req = _make_xqa_draft_block_mask(a.q_len, True, torch.device("cuda"))
        return per_req.unsqueeze(0).expand(batch, -1, -1).contiguous()

    agreement(xqa, _get_trtllm_workspace_buffer(), vllm_mask, a)
    gen = torch.Generator(device="cuda").manual_seed(0)
    sm_scale, k_scale, v_scale = D ** -0.5, 0.01, 0.02
    bmm1, bmm2 = sm_scale * k_scale, v_scale
    print(f"{'batch':>5} {'ctx':>7} {'kernel':<28} {'us/call':>9} {'GB/s':>7} {'max|diff|':>10}")
    for batch in a.batch:
        for seq_len in a.lens:
            data, scales, bt = make_cache(batch, seq_len, a.page, a.layout, gen)
            seq_lens = torch.full((batch,), seq_len, dtype=torch.int32, device="cuda")
            q = torch.randn(batch * a.q_len, HQ, D, dtype=torch.bfloat16, device="cuda", generator=gen)
            out_x = torch.empty_like(q)
            out_t = torch.empty_like(q)
            mask = vllm_mask(batch)
            ws = _get_trtllm_workspace_buffer()
            kv_bytes = batch * seq_len * HKV * 2 * (D // 2 + D // 16)

            def run_xqa():
                xqa(query=q, kv_cache=data, kv_cache_sf=scales, workspace_buffer=ws, block_tables=bt,
                    seq_lens=seq_lens, max_seq_len=seq_len, bmm1_scale=bmm1, bmm2_scale=bmm2,
                    window_left=-1, out=out_x, sinks=None, kv_layout=a.layout,
                    q_len_per_req=a.q_len, mask=mask, q_cu_seq_lens=None)

            us = graph_time(run_xqa, a.iters)
            print(f"{batch:>5} {seq_len:>7} {'xqa (vLLM)':<28} {us:>9.1f} {kv_bytes / us / 1e3:>7.0f} {'-':>10}")
            auto = pick_num_splits(batch, HKV, q.device)
            for splits in [auto, *a.splits]:
                for block_n in a.block_n:
                    for warps in a.warps:
                        def run_tri(s=splits, bn=block_n, w=warps):
                            nvfp4_paged_decode(q, data, scales, bt, seq_lens, bmm1, bmm2, out_t,
                                               kv_layout=a.layout, q_len_per_req=a.q_len,
                                               num_splits=s, block_n=bn, num_warps=w)
                        us = graph_time(run_tri, a.iters)
                        diff = (out_t.float() - out_x.float()).abs().max().item()
                        name = f"triton s={splits} n={block_n} w={warps}"
                        print(f"{batch:>5} {seq_len:>7} {name:<28} {us:>9.1f} {kv_bytes / us / 1e3:>7.0f} {diff:>10.2e}")
            del data, scales, bt
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
