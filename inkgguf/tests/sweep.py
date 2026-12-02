import os, sys, itertools
import torch, triton
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm_inkgguf.gguf_tensors import GGUFFile
from vllm_inkgguf import kernels as K
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
GG = os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf")
f = GGUFFile(GG); dev = "cuda"
b = lambda fn: triton.testing.do_bench(fn, warmup=10, rep=50)
q = f.qweight("blk.4.attn_q.weight"); g = f.qweight("blk.4.attn_gate.weight")
q.parts = {k: torch.cat([q.parts[k], g.parts[k]]) for k in q.parts}; q.n += g.n; q.to(dev)
x = torch.randn(1, 2304, device=dev, dtype=torch.bfloat16)
print("dense Q4_K N=6144 M=1 (11.0 MB):")
for bn, nw in itertools.product((8, 16, 32, 64), (1, 2, 4, 8)):
    ms = b(lambda: K.gguf_linear(x, q, bn=bn, nw=nw)); print(f"  bn={bn:3d} nw={nw}: {ms*1e3:6.1f} us {q.nbytes()/ms/1e6:6.1f} GB/s")
o = f.qweight("output.weight").to(dev)
print("lm_head IQ4_XS M=1:")
for bn, nw in itertools.product((32, 64, 128), (2, 4, 8)):
    ms = b(lambda: K.gguf_linear(x, o, bn=bn, nw=nw, out_dtype=torch.float32)); print(f"  bn={bn:3d} nw={nw}: {ms*1e3:7.1f} us {o.nbytes()/ms/1e6:6.1f} GB/s")
for name in ["blk.15.ffn_gate_up_exps.weight", "blk.9.ffn_gate_up_exps.weight"]:
    w = f.qweight(name).to(dev)
    ids = torch.randperm(128, device=dev)[:8].view(1, 8).int(); flat = ids.view(-1)
    sid, eid, npp = moe_align_block_size(ids, 16, 128, ignore_invalid_experts=True)[:3]
    by = 8 * w.nbytes() / 128
    print(name)
    for bn, nw in itertools.product((16, 32, 64), (1, 2, 4, 8)):
        ms = b(lambda: K.gguf_moe_gemv(x, w, flat, 8, True, bn=bn, nw=nw))
        ms2 = b(lambda: K.gguf_moe(x, w, sid, eid, npp, 8, 8, True, 16, bn=bn, nw=nw))
        print(f"  bn={bn:3d} nw={nw}: gemv {ms*1e3:6.1f} us ({by/ms/1e6:5.1f} GB/s)  mma {ms2*1e3:6.1f} us ({by/ms2/1e6:5.1f} GB/s)")
