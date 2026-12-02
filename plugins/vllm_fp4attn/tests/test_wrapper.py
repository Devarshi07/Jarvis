"""CPU tests of the plugin wrapper's routing (Triton interpreter, no GPU):
    TRITON_INTERPRET=1 CUDA_VISIBLE_DEVICES="" envs/vllm/bin/python plugins/vllm_fp4attn/tests/test_wrapper.py

Checks that the NVFP4 path is used only when it is safe, and that XQA is used otherwise:
non-NVFP4 KV, ragged batches, sinks, row-count mismatch, a NON-causal draft mask (built with
vLLM's own `_make_xqa_draft_block_mask`), and a Triton failure (bad knob), which must fall back
to XQA for the rest of the process instead of raising.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import vllm_fp4attn as P  # noqa: E402
from test_kernel import build_case  # noqa: E402

logging.basicConfig(level=logging.WARNING)


def main() -> int:
    from vllm.v1.attention.backends.flashinfer import _make_xqa_draft_block_mask as mk

    fails = 0
    args, ref = build_case("NHD", 2, 2, [40, 70], 16)
    causal = mk(2, True, torch.device("cpu")).unsqueeze(0).expand(8, -1, -1).contiguous()[:2]
    noncausal = mk(2, False, torch.device("cpu")).unsqueeze(0).expand(8, -1, -1).contiguous()[:2]

    def kw(**over):
        out = torch.zeros(args["query"].shape, dtype=torch.bfloat16)
        base = dict(query=args["query"], kv_cache=args["kv_data"], kv_cache_sf=args["kv_scales"],
                    workspace_buffer=None, block_tables=args["block_tables"], seq_lens=args["seq_lens"],
                    max_seq_len=70, bmm1_scale=args["bmm1_scale"], bmm2_scale=args["bmm2_scale"],
                    window_left=-1, out=out, sinks=None, kv_layout="NHD", q_len_per_req=2,
                    mask=causal, q_cu_seq_lens=None)
        base.update(over)
        return base

    def check(name, wrapper, calls, k, expect_xqa: bool):
        nonlocal fails
        before = len(calls)
        wrapper(**k)
        used_xqa = len(calls) > before
        ok = used_xqa == expect_xqa
        if not expect_xqa:
            err = (k["out"].float() - ref).abs().max().item()
            ok = ok and err < 0.05
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} {name}: {'XQA' if used_xqa else 'Triton'}")

    calls: list = []
    w = P._make_wrapper(lambda **k: calls.append(1), mk)
    check("causal MTP batch", w, calls, kw(), expect_xqa=False)
    check("non-causal draft mask", w, calls, kw(mask=noncausal), expect_xqa=True)
    check("non-NVFP4 KV", w, calls, kw(kv_cache_sf=None), expect_xqa=True)
    check("ragged batch", w, calls, kw(q_cu_seq_lens=torch.tensor([0, 2, 4])), expect_xqa=True)
    check("attention sinks", w, calls, kw(sinks=torch.zeros(16)), expect_xqa=True)
    check("too few query rows", w, calls, kw(query=args["query"][:3]), expect_xqa=True)

    os.environ["VLLM_FP4ATTN_BLOCK_N"] = "24"  # not a power of two -> ValueError in the launcher
    calls2: list = []
    w2 = P._make_wrapper(lambda **k: calls2.append(1), mk)
    del os.environ["VLLM_FP4ATTN_BLOCK_N"]
    check("bad knob falls back (no crash)", w2, calls2, kw(), expect_xqa=True)
    check("stays on XQA after a failure", w2, calls2, kw(), expect_xqa=True)

    os.environ["VLLM_FP4ATTN"] = "1"
    P.register()
    from vllm.v1.attention.backends import flashinfer as fi
    ok = hasattr(fi.flashinfer_xqa_batch_decode_with_kv_cache, "__wrapped__")
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} register() patched vLLM's XQA entry point")
    return fails


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
