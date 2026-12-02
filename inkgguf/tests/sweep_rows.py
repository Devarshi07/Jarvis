"""Multi-row dense GEMV: correctness vs the per-row kernel, and speed for 1..4 rows."""
import itertools
import os
import sys

import torch
import triton

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm_inkgguf import dp4a as D  # noqa: E402
from vllm_inkgguf.gguf_tensors import GGUFFile  # noqa: E402

GG = os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf")
f = GGUFFile(GG)
dev = "cuda"


def bench(fn):
    return triton.testing.do_bench(fn, warmup=10, rep=60) * 1e3


for name in ["blk.11.attn_q.weight", "output.weight"]:
    try:
        w = f.qweight(name)
    except Exception:  # noqa: BLE001
        print("missing", name, [t for t in f.tensors if t.startswith("blk.11.")][:12])
        continue
    for k_, v in w.parts.items():
        w.parts[k_] = v.to(dev)
    print(f"== {name}: kind {w.kind}, n {w.n}, k {w.k}, {w.nbytes() / 2**20:.1f} MiB")
    for m in (2, 3, 4):
        x = torch.randn(m, w.k, device=dev, dtype=torch.bfloat16)
        xq = D.quantize_q8(x)
        ref = torch.empty(m, w.n, device=dev, dtype=torch.float32)
        D.MULTI_ROW = False
        D.gemv_q8(xq, w, ref, rows=m)
        t_row = bench(lambda: D.gemv_q8(xq, w, ref, rows=m))
        D.MULTI_ROW = True
        out = torch.empty_like(ref)
        best = None
        for bn, nw in itertools.product((16, 32, 64, 128), (1, 2, 4, 8)):
            D.ROWS_CFG[w.kind] = (bn, nw)
            try:
                D.gemv_q8(xq, w, out, rows=m)
                err = ((out - ref).abs().max() / ref.abs().max()).item()
                t = bench(lambda: D.gemv_q8(xq, w, out, rows=m))
            except Exception as ex:  # noqa: BLE001
                print("  skip", bn, nw, type(ex).__name__)
                continue
            assert err < 1e-4, (bn, nw, err)
            if best is None or t < best[0]:
                best = (t, bn, nw)
        print(f"  rows={m}: per-row kernel {t_row:7.1f} us | multi-row best {best[0]:7.1f} us "
              f"(bn={best[1]} nw={best[2]}) -> {t_row / best[0]:.2f}x")
    x1 = D.quantize_q8(torch.randn(1, w.k, device=dev, dtype=torch.bfloat16))
    o1 = torch.empty(1, w.n, device=dev)
    print(f"  rows=1: {bench(lambda: D.gemv_q8(x1, w, o1, rows=1)):7.1f} us")
