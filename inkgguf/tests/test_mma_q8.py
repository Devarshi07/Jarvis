import os, sys, itertools
import torch, triton
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm_inkgguf.gguf_tensors import GGUFFile
from vllm_inkgguf import kernels as K, dp4a as D
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
GG = os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf")
f = GGUFFile(GG); dev = "cuda"
bench = lambda fn: triton.testing.do_bench(fn, warmup=5, rep=30)
T = int(os.environ.get("T", "128"))
sweep = "--sweep" in sys.argv
for name in ["blk.0.ffn_gate_up_exps.weight", "blk.9.ffn_gate_up_exps.weight", "blk.15.ffn_gate_up_exps.weight",
             "blk.3.ffn_down_exps.weight", "blk.4.attn_q.weight", "output.weight"]:
    w = f.qweight(name).to(dev)
    torch.manual_seed(0)
    if w.num_experts > 1:
        x = torch.randn(T, w.k, device=dev, dtype=torch.bfloat16)
        ids = torch.stack([torch.randperm(128, device=dev)[:8] for _ in range(T)]).int()
        rows = T * 8
        def run(bm=8, bn=16, nw=4, use_q8=True):
            moe = moe_align_block_size(ids, bm if use_q8 else 32, 128, ignore_invalid_experts=True)[:3]
            out = torch.empty(rows, w.n, device=dev, dtype=torch.bfloat16)
            if use_q8:
                return D.grouped_q8(D.quantize_q8(x), w, out, m=rows, moe=moe, topk=8, gather=True, bm=bm, bn=bn, nw=nw)
            return K.gguf_moe(x, w, *moe, rows, 8, True, 32, out=out)
        out = run().float()
        # reference on a few rows
        chk = list(range(0, rows, rows // 16))
        ref = torch.stack([(K.dequantize_expert(w, int(ids.view(-1)[r])) @ x[r // 8].float()) * (w.expert_scale[ids.view(-1)[r]] if w.expert_scale is not None else 1) for r in chk])
        rel = ((out[chk] - ref).norm() / ref.norm()).item()
        by = w.nbytes()
    else:
        x = torch.randn(T, w.k, device=dev, dtype=torch.bfloat16)
        def run(bm=8, bn=16, nw=4, use_q8=True):
            out = torch.empty(T, w.n, device=dev, dtype=torch.float32)
            if use_q8:
                return D.grouped_q8(D.quantize_q8(x), w, out, m=T, bm=bm, bn=bn, nw=nw)
            return K.gguf_linear(x, w, out)
        out = run()
        ref = x.float() @ K.dequantize(w).T
        rel = ((out - ref).norm() / ref.norm()).item()
        by = w.nbytes()
    t_old = bench(lambda: run(use_q8=False)); t_new = bench(lambda: run())
    print(f"{name:32s} kind={w.kind} T={T} rel err {rel:.2e}  bf16-dequant {t_old*1e3:8.1f} us  grouped-dp4a {t_new*1e3:8.1f} us  ({t_old/t_new:.2f}x)")
    if sweep:
        res = []
        for bm, bn, nw in itertools.product((4, 8, 16), (16, 32), (2, 4, 8)):
            try: res.append((bench(lambda: run(bm, bn, nw)) * 1e3, bm, bn, nw))
            except Exception as ex: pass
        res.sort(); print("    best:", [f"{r[0]:.0f}us bm={r[1]} bn={r[2]} nw={r[3]}" for r in res[:3]])
