import os, sys, itertools
import torch, triton
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm_inkgguf.gguf_tensors import GGUFFile
from vllm_inkgguf import kernels as K, dp4a as D
GG = os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf")
f = GGUFFile(GG); dev = "cuda"
b = lambda fn: triton.testing.do_bench(fn, warmup=10, rep=50)
sweep = "--sweep" in sys.argv
for name in ["blk.0.ffn_gate_up_exps.weight", "blk.9.ffn_gate_up_exps.weight", "blk.15.ffn_gate_up_exps.weight",
             "blk.3.ffn_down_exps.weight", "blk.4.attn_q.weight", "output.weight"]:
    w = f.qweight(name).to(dev)
    torch.manual_seed(0)
    x = torch.randn(1, w.k, device=dev, dtype=torch.bfloat16)
    xq8 = D.quantize_q8(x)
    if w.num_experts > 1:
        ids = torch.randperm(128, device=dev)[:8].int()
        out = torch.empty(8, w.n, device=dev, dtype=torch.float32)
        D.gemv_q8(xq8, w, out, rows=8, ids=ids, topk=8, gather=True)
        ref = torch.stack([(K.dequantize_expert(w, int(e)) @ x[0].float()) * (w.expert_scale[e] if w.expert_scale is not None else 1) for e in ids])
        by = 8 * w.nbytes() / 128
        fn = lambda bn=None, nw=None: D.gemv_q8(xq8, w, out, rows=8, ids=ids, topk=8, gather=True, bn=bn, nw=nw)
    else:
        out = torch.empty(1, w.n, device=dev, dtype=torch.float32)
        D.gemv_q8(xq8, w, out, rows=1)
        ref = (K.dequantize(w) @ x[0].float())[None]
        by = w.nbytes()
        fn = lambda bn=None, nw=None: D.gemv_q8(xq8, w, out, rows=1, bn=bn, nw=nw)
    rel = ((out - ref).norm() / ref.norm()).item()
    ms = b(fn)
    print(f"{name:32s} kind={w.kind} rel err {rel:.2e}  {ms*1e3:7.1f} us  {by/ms/1e6:6.1f} GB/s")
    if sweep:
        for bn, nw in itertools.product((8, 16, 32, 64), (1, 2, 4)):
            try:
                ms = b(lambda: fn(bn, nw)); print(f"     bn={bn:3d} nw={nw}: {ms*1e3:7.1f} us {by/ms/1e6:6.1f} GB/s")
            except Exception as ex:
                print(f"     bn={bn} nw={nw}: {type(ex).__name__}")
