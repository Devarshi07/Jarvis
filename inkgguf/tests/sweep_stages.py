import itertools, os, sys
import torch, triton
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm_inkgguf import dp4a as D  # noqa: E402
from vllm_inkgguf.gguf_tensors import GGUFFile  # noqa: E402
f = GGUFFile(os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf"))
dev = "cuda"
flush = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
tf = triton.testing.do_bench(lambda: flush.zero_(), warmup=5, rep=40)
for name in ["blk.9.ffn_gate_up_exps.weight", "blk.9.ffn_down_exps.weight", "blk.4.ffn_gate_up_exps.weight"]:
    w = f.qweight(name).to(dev)
    ids = torch.randperm(128, device=dev)[:8].int()
    x = torch.randn(1, w.k, device=dev, dtype=torch.bfloat16)
    o = torch.empty(8, w.n, device=dev, dtype=torch.bfloat16)
    res = []
    for bn, nw, ns in itertools.product((8, 16, 32, 64), (1, 2, 4), (1, 2, 3, 4, 6)):
        fn = lambda: D.gemv_q8(x, w, o, rows=8, ids=ids, topk=8, gather=True, bn=bn, nw=nw, ns=ns)
        try: fn()
        except Exception: continue
        res.append(((triton.testing.do_bench(lambda: (flush.zero_(), fn()), warmup=5, rep=30) - tf) * 1e3, bn, nw, ns))
    res.sort()
    by = 8 * w.nbytes() / 128
    print(f"{name} kind {w.kind}: best " + ", ".join(f"{r[0]:.1f}us ({by/r[0]/1e3:.0f} GB/s) bn={r[1]} nw={r[2]} ns={r[3]}" for r in res[:3]))
