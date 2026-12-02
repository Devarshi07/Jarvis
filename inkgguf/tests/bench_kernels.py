"""Decode-shape timings of the GGUF kernels (one layer visit) + achieved bandwidth."""
import os, sys
import torch, triton
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm_inkgguf.gguf_tensors import GGUFFile
from vllm_inkgguf import kernels as K
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

GG = os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf")
f = GGUFFile(GG)
dev = "cuda"
def bench(fn):
    return triton.testing.do_bench(fn, warmup=20, rep=100)
bn = int(os.environ.get("BN", "64"))
for name in ["blk.0.ffn_gate_up_exps.weight", "blk.9.ffn_gate_up_exps.weight", "blk.15.ffn_gate_up_exps.weight", "blk.3.ffn_down_exps.weight"]:
    qw = f.qweight(name).to(dev)
    T, topk = 1, 8
    ids = torch.randperm(128, device=dev)[:8].view(1, 8).int()
    x = torch.randn(T, qw.k, device=dev, dtype=torch.bfloat16)
    sid, eid, npp = moe_align_block_size(ids, 16, 128, ignore_invalid_experts=True)[:3]
    ms = bench(lambda: K.gguf_moe(x, qw, sid, eid, npp, 8, topk, True, 16, bn=bn))
    flat = ids.view(-1)
    ms2 = bench(lambda: K.gguf_moe_gemv(x, qw, flat, topk, True, bn=bn))
    print(f"   gemv: {ms2*1e3:7.1f} us -> {8*qw.nbytes()/128/ms2/1e6:6.1f} GB/s")
    per_expert = qw.nbytes() / 128
    print(f"{name:32s} kind={qw.kind} 8 experts: {ms*1e3:7.1f} us  -> {8*per_expert/ms/1e6:6.1f} GB/s")
for name in ["blk.4.attn_q.weight", "output.weight"]:
    qw = f.qweight(name).to(dev)
    x = torch.randn(1, qw.k, device=dev, dtype=torch.bfloat16)
    ms = bench(lambda: K.gguf_linear(x, qw, bn=bn))
    print(f"{name:32s} kind={qw.kind} M=1: {ms*1e3:7.1f} us -> {qw.nbytes()/ms/1e6:6.1f} GB/s")
