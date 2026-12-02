"""Tile sweep for dense decode GEMVs (attention Q4_K, lm_head IQ4_XS) with a cold L2."""
import itertools, os, sys
import torch, triton
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm_inkgguf import dp4a as D  # noqa: E402
from vllm_inkgguf.gguf_tensors import GGUFFile  # noqa: E402
f = GGUFFile(os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf"))
dev = "cuda"
flush = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
tf = triton.testing.do_bench(lambda: flush.zero_(), warmup=5, rep=40)
q = [f.qweight(f"blk.11.attn_{n}.weight") for n in ("q", "rel", "gate", "k", "v")]
fused = q[0]
for p in q[1:]:
    fused.parts = {k: torch.cat([fused.parts[k], p.parts[k]]) for k in fused.parts}; fused.n += p.n
for name, w in (("qkvr fused", fused.to(dev)), ("attn_output", f.qweight("blk.11.attn_output.weight").to(dev))):
    xq = D.quantize_q8(torch.randn(1, w.k, device=dev, dtype=torch.bfloat16))
    o = torch.empty(1, w.n, device=dev, dtype=torch.bfloat16)
    res = []
    for bn, nw in itertools.product((4, 8, 16, 32, 64), (1, 2, 4, 8)):
        fn = lambda: D.gemv_q8(xq, w, o, rows=1, bn=bn, nw=nw)
        try: fn()
        except Exception: continue
        res.append(((triton.testing.do_bench(lambda: (flush.zero_(), fn()), warmup=5, rep=40) - tf) * 1e3, bn, nw))
    res.sort()
    cur = [r for r in res if (r[1], r[2]) == D.DEFAULT_CFG[w.kind]][0]
    print(f"{name}: {w.nbytes()/2**20:.1f} MiB n={w.n} | best {res[0][0]:.1f} us ({w.nbytes()/res[0][0]/1e3:.0f} GB/s) bn={res[0][1]} nw={res[0][2]} | current {cur[0]:.1f} us ({w.nbytes()/cur[0]/1e3:.0f} GB/s)")
