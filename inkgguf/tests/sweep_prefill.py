import os, sys, itertools
import torch, triton
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm_inkgguf.gguf_tensors import GGUFFile
from vllm_inkgguf import kernels as K, dp4a as D
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
GG = os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf")
f = GGUFFile(GG); dev = "cuda"
bench = lambda fn: triton.testing.do_bench(fn, warmup=3, rep=15)
T = int(os.environ.get("T", "128"))
for name in ["blk.0.ffn_gate_up_exps.weight", "blk.9.ffn_gate_up_exps.weight", "blk.15.ffn_gate_up_exps.weight", "blk.3.ffn_down_exps.weight"]:
    w = f.qweight(name).to(dev)
    x = torch.randn(T, w.k, device=dev, dtype=torch.bfloat16)
    ids = torch.stack([torch.randperm(128, device=dev)[:8] for _ in range(T)]).int()
    rows = T * 8
    out = torch.empty(rows, w.n, device=dev, dtype=torch.bfloat16)
    res = []
    for bm, bn, nw in itertools.product((16, 32), (32, 64, 128), (2, 4, 8)):
        moe = moe_align_block_size(ids, bm, 128, ignore_invalid_experts=True)[:3]
        try:
            res.append((bench(lambda: K.gguf_moe(x, w, *moe, rows, 8, True, bm, out=out, bn=bn, nw=nw)) * 1e3, "bf16", bm, bn, nw))
        except Exception as ex:
            pass
    for bm, bn, nw in itertools.product((4, 8), (32, 64), (2, 4)):
        moe = moe_align_block_size(ids, bm, 128, ignore_invalid_experts=True)[:3]
        xq = D.quantize_q8(x)
        try:
            res.append((bench(lambda: D.grouped_q8(xq, w, out, m=rows, moe=moe, topk=8, gather=True, bm=bm, bn=bn, nw=nw)) * 1e3, "dp4a", bm, bn, nw))
        except Exception:
            pass
    res.sort()
    print(f"{name:32s} kind={w.kind} best: " + " | ".join(f"{r[0]:.0f}us {r[1]} bm={r[2]} bn={r[3]} nw={r[4]}" for r in res[:3]))
