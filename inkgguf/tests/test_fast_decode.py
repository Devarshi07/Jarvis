"""Fast decode path (8-byte codebook loads, computed sign masks) must be bit-identical."""
import os
import sys

import torch
import triton

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm_inkgguf import dp4a as D  # noqa: E402
from vllm_inkgguf.gguf_tensors import GGUFFile  # noqa: E402

f = GGUFFile(os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf"))
dev = "cuda"
flush = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
ok = True
for name in ["blk.9.ffn_gate_up_exps.weight", "blk.2.ffn_gate_up_exps.weight", "blk.20.ffn_gate_up_exps.weight",
             "blk.9.ffn_down_exps.weight"]:
    w = f.qweight(name).to(dev)
    ids = torch.randperm(w.num_experts, device=dev)[:8].int()
    xq = D.quantize_q8(torch.randn(1, w.k, device=dev, dtype=torch.bfloat16))
    outs, times = [], []
    for fast in (False, True):
        D.FAST_DECODE = fast
        o = torch.empty(8, w.n, device=dev, dtype=torch.bfloat16)
        fn = lambda: D.gemv_q8(xq, w, o, rows=8, ids=ids, topk=8, gather=True)  # noqa: E731
        fn()
        outs.append(o.clone())
        tf = triton.testing.do_bench(lambda: flush.zero_(), warmup=5, rep=40)
        times.append((triton.testing.do_bench(lambda: (flush.zero_(), fn()), warmup=5, rep=40) - tf) * 1e3)
    same = torch.equal(outs[0], outs[1])
    ok &= same
    print(f"{name} kind {w.kind}: identical={same}  {times[0]:.1f} us -> {times[1]:.1f} us")
print("PASS" if ok else "FAIL")
