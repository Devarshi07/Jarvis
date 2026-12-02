"""Tile sweep for the decode GEMV (8 routed experts, batch 1), VRAM and host-RAM weights."""
import itertools
import os
import sys

import torch
import triton

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm_inkgguf import dp4a as D  # noqa: E402
from vllm_inkgguf.gguf_tensors import GGUFFile  # noqa: E402
from vllm_inkgguf.patches import _to_host_uva  # noqa: E402

f = GGUFFile(os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf"))
dev = torch.device("cuda")
flush = torch.empty(64 << 20, dtype=torch.uint8, device=dev)
t_flush = triton.testing.do_bench(lambda: flush.zero_(), warmup=5, rep=40)
for name, where in [("blk.9.ffn_gate_up_exps.weight", "vram"), ("blk.2.ffn_gate_up_exps.weight", "vram"),
                    ("blk.9.ffn_down_exps.weight", "vram"), ("blk.20.ffn_gate_up_exps.weight", "host"),
                    ("blk.20.ffn_down_exps.weight", "host"), ("blk.0.ffn_gate_up_exps.weight", "host"),
                    ("blk.0.ffn_down_exps.weight", "host")]:
    w = f.qweight(name)
    keep = _to_host_uva(w, dev) if where == "host" else w.to(dev)
    ids = torch.randperm(w.num_experts, device=dev)[:8].int()
    xq = D.quantize_q8(torch.randn(1, w.k, device=dev, dtype=torch.bfloat16))
    o = torch.empty(8, w.n, device=dev, dtype=torch.bfloat16)
    res = []
    for bn, nw in itertools.product((8, 16, 32, 64, 128), (1, 2, 4, 8)):
        fn = lambda: D.gemv_q8(xq, w, o, rows=8, ids=ids, topk=8, gather=True, bn=bn, nw=nw)  # noqa: E731
        try:
            fn()
        except Exception:  # noqa: BLE001
            continue
        res.append(((triton.testing.do_bench(lambda: (flush.zero_(), fn()), warmup=5, rep=30) - t_flush) * 1e3, bn, nw))
    res.sort()
    cur = (D.HOST_CFG if where == "host" else D.DEFAULT_CFG)[w.kind]
    now = [r[0] for r in res if (r[1], r[2]) == cur]
    gbs = 8 * w.nbytes() / w.num_experts / (res[0][0] * 1e-6) / 1e9
    print(f"{name:32s} {where} kind {w.kind}: best {res[0][0]:6.1f} us bn={res[0][1]} nw={res[0][2]} "
          f"({gbs:5.1f} GB/s) | current {cur} {now[0] if now else float('nan'):6.1f} us | next: "
          + ", ".join(f"{r[0]:.1f}({r[1]},{r[2]})" for r in res[1:4]), flush=True)
