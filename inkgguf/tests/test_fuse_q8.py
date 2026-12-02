"""In-kernel activation quantization must be bit-identical to quantize_q8 + GEMV."""
import os, sys
import torch, triton
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm_inkgguf import dp4a as D  # noqa: E402
from vllm_inkgguf.gguf_tensors import GGUFFile  # noqa: E402
f = GGUFFile(os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf"))
dev = "cuda"
ok = True
for name, moe in [("blk.9.ffn_gate_up_exps.weight", True), ("blk.9.ffn_down_exps.weight", True),
                  ("blk.2.ffn_gate_up_exps.weight", True), ("blk.20.ffn_gate_up_exps.weight", True),
                  ("blk.11.attn_q.weight", False), ("blk.11.attn_output.weight", False), ("output.weight", False)]:
    w = f.qweight(name).to(dev)
    for tokens in (1, 3):
        x = torch.randn(tokens, w.k, device=dev, dtype=torch.bfloat16) * 3
        if moe:
            rows = tokens * 8
            ids = torch.randint(0, w.num_experts, (rows,), device=dev, dtype=torch.int32)
            kw = dict(rows=rows, ids=ids, topk=8, gather=True)
        else:
            rows = tokens
            kw = dict(rows=rows)
        a = torch.empty(rows, w.n, device=dev, dtype=torch.bfloat16)
        b = torch.empty_like(a)
        D.gemv_q8(D.quantize_q8(x), w, a, **kw)
        D.gemv_q8(x, w, b, **kw)
        same = torch.equal(a, b)
        t1 = triton.testing.do_bench(lambda: D.gemv_q8(D.quantize_q8(x), w, a, **kw), warmup=5, rep=30) * 1e3
        t2 = triton.testing.do_bench(lambda: D.gemv_q8(x, w, b, **kw), warmup=5, rep=30) * 1e3
        ok &= same
        print(f"{name:32s} tokens={tokens}: identical={same}  q8+gemv {t1:6.1f} us -> fused {t2:6.1f} us")
print("PASS" if ok else "FAIL")
