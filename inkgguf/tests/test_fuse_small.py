"""Bit-exactness of vllm_inkgguf.fuse against vLLM's kernels, inside a real eager decode run.

Each wrapped call runs vLLM's reference on cloned state and the fused kernel on the real state,
then compares every output (mix, conv_out, conv-state cache) bit for bit.
"""
import collections
import os
import sys

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_INKGGUF_FUSE"] = "0"  # the plugin keeps vLLM's path; this test wraps it
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch  # noqa: E402

import vllm.models.inkling2.nvidia.sconv as SC  # noqa: E402
from vllm_inkgguf import fuse  # noqa: E402

STATS = collections.Counter()
ref = SC.fused_conv_mix


def conv_mix(x, conv_weight, cache, positions, block_table, seq_idx, slot_mapping, query_start, so, sw,
             conv_out, residual, addend, stack, last, queries, norm_weight, norm_eps, eps=1e-6, sp=None, halo=0,
             prefix_align=0):
    if not fuse.conv_mix_usable(conv_out, queries, sp):
        STATS["skipped"] += 1
        return ref(x, conv_weight, cache, positions, block_table, seq_idx, slot_mapping, query_start, so, sw,
                   conv_out, residual, addend, stack, last, queries, norm_weight, norm_eps, eps, sp=sp, halo=halo,
                   prefix_align=prefix_align)
    alias = residual is not None and residual.data_ptr() == conv_out.data_ptr()
    c2, o2 = cache.clone(), conv_out.clone()
    r2 = o2 if alias else residual
    # the stack may hold conv_out (stack[num_blocks] aliasing): clone it consistently
    out_ref = ref(x, conv_weight, c2, positions, block_table, seq_idx, slot_mapping, query_start, so, sw, o2, r2,
                  addend, stack, last, queries, norm_weight, norm_eps, eps)
    out = fuse.conv_mix_fused(x, conv_weight, cache, positions, block_table, seq_idx, slot_mapping, query_start,
                              so, sw, conv_out, residual, addend, stack, last, queries, norm_weight, norm_eps, eps)
    ok = torch.equal(out, out_ref) and torch.equal(o2, conv_out) and torch.equal(c2.view(torch.int16), cache.view(torch.int16))
    STATS["ok" if ok else "bad"] += 1
    if not ok and STATS["bad"] <= 5:
        print("MISMATCH T", conv_out.shape[0], "mix", (out.float() - out_ref.float()).abs().max().item(),
              "conv", (o2.float() - conv_out.float()).abs().max().item(), "cache", torch.equal(c2.view(torch.int16), cache.view(torch.int16)),
              "alias", alias, "last", last is not None, "norm", norm_weight is not None, flush=True)
        dif = (c2 != cache).nonzero()
        print("  cache", tuple(cache.shape), cache.stride(), cache.dtype, "ndiff", dif.shape[0], "first", dif[:3].tolist(),
              "last", dif[-3:].tolist(), "slots", slot_mapping.tolist(), "so/sw", so, sw, "nan?",
              torch.isnan(cache.float()).any().item(), flush=True)
    return out


SC.fused_conv_mix = conv_mix
from vllm import LLM, SamplingParams  # noqa: E402

llm = LLM(model=os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-inkgguf")),
          max_model_len=4096, max_num_batched_tokens=128, max_num_seqs=3, gpu_memory_utilization=0.86,
          kv_cache_dtype="fp8", limit_mm_per_prompt={"image": 0}, enable_extensible_kv_cache=False,
          enforce_eager=True)
outs = llm.generate(["The capital of France is", "def fib(n):", "Once upon a time"],
                    SamplingParams(max_tokens=12, temperature=0.0, ignore_eos=True))
print("RESULT", dict(STATS), [o.outputs[0].text[:40] for o in outs])
