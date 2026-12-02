"""Host-RAM expert segment: GEMV time vs number of rows actually routed to it."""
import itertools
import os
import sys

import torch
import triton

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm_inkgguf import dp4a as D  # noqa: E402
from vllm_inkgguf.gguf_tensors import GGUFFile  # noqa: E402
from vllm_inkgguf.patches import _split_experts, _to_host_uva  # noqa: E402

GG = os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf")
f = GGUFFile(GG)
dev = torch.device("cuda")
ng = 48
for name in ["blk.20.ffn_gate_up_exps.weight", "blk.20.ffn_down_exps.weight"]:
    w = f.qweight(name)
    g, h = _split_experts(w, torch.arange(w.num_experts), ng)
    keep = _to_host_uva(h, dev)
    per_expert = h.nbytes() / h.num_experts
    x = torch.randn(1, w.k, device=dev, dtype=torch.bfloat16)
    xq = D.quantize_q8(x)
    out = torch.empty(8, w.n, device=dev, dtype=torch.bfloat16)
    print(f"== {name}: {per_expert / 2**20:.2f} MiB per expert")
    for active in (0, 1, 2, 8):
        ids = torch.cat([torch.arange(ng, ng + active), torch.arange(0, 8 - active)]).int().to(dev)
        res = []
        for bn, nw in itertools.product((8, 16, 32, 64), (1, 2, 4, 8)):
            try:
                fn = lambda: D.gemv_q8(xq, h, out, rows=8, ids=ids, topk=8, gather=True, bn=bn, nw=nw,  # noqa: E731
                                       erange=(ng, w.num_experts))
                fn()
                res.append((triton.testing.do_bench(fn, warmup=5, rep=40) * 1e3, bn, nw))
            except Exception as ex:  # noqa: BLE001
                pass
        res.sort()
        dflt = [r for r in res if (r[1], r[2]) == D.HOST_CFG[w.kind]]
        gbs = active * per_expert / (res[0][0] * 1e-6) / 1e9 if active else 0
        print(f"  {active} host rows: best {res[0][0]:6.1f} us (bn={res[0][1]} nw={res[0][2]}, {gbs:4.1f} GB/s) "
              f"| current cfg {dflt[0][0] if dflt else float('nan'):6.1f} us")
