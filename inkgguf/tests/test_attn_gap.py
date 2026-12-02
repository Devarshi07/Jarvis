"""Merged local-attention projection (one launch with a column gap) equals the two-launch path."""
import os, sys
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm_inkgguf import dp4a as D  # noqa: E402
from vllm_inkgguf.gguf_tensors import GGUFFile  # noqa: E402
f = GGUFFile(os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf"))
q = [f.qweight(f"blk.0.attn_{n}.weight") for n in ("q", "rel", "gate", "k", "v")]
g = q[0]
for p in q[1:]:
    g.parts = {k: torch.cat([g.parts[k], p.parts[k]]) for k in g.parts}; g.n += p.n
g.to("cuda")
q_side = q[0].n + q[1].n + q[2].n if False else None
sizes = [f.qweight(f"blk.0.attn_{n}.weight").n for n in ("q", "rel", "gate", "k", "v")]
q_side, kv, sink = sizes[0] + sizes[1] + sizes[2], sizes[3], 24
ok = True
for t in (1, 3):
    x = torch.randn(t, g.k, device="cuda", dtype=torch.bfloat16)
    a = torch.zeros(t, q_side + sink + 2 * kv, device="cuda", dtype=torch.bfloat16)
    b = torch.zeros_like(a)
    D.gemv_q8(D.quantize_q8(x), g, a, rows=t, row0=0, n=q_side, out_col0=0)
    D.gemv_q8(D.quantize_q8(x), g, a, rows=t, row0=q_side, n=2 * kv, out_col0=q_side + sink)
    D.gemv_q8(x, g, b, rows=t, row0=0, n=q_side + 2 * kv, out_col0=0, gap=(q_side, sink))
    err = ((a.float() - b.float()).abs().max() / a.float().abs().max()).item()
    print(f"t={t}: max rel diff {err:.1e}, sink columns untouched: {bool((b[:, q_side:q_side + sink] == 0).all())}")
    ok &= err < 1e-2 and bool((b[:, q_side:q_side + sink] == 0).all())
print("PASS" if ok else "FAIL")
