"""GEMV speed with expert weights in pinned host RAM (UVA), for several tile sizes."""
import itertools
import os
import sys

import torch
import triton

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor  # noqa: E402

from vllm_inkgguf import dp4a as D  # noqa: E402
from vllm_inkgguf.gguf_tensors import GGUFFile  # noqa: E402

GG = os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf")
f = GGUFFile(GG)
dev = "cuda"


def bench(fn):
    return triton.testing.do_bench(fn, warmup=5, rep=40)


for name in ["blk.22.ffn_gate_up_exps.weight", "blk.22.ffn_down_exps.weight"]:
    w = f.qweight(name)
    keep = []
    for k, v in list(w.parts.items()):
        h = v.contiguous().pin_memory()
        keep.append(h)
        w.parts[k] = get_accelerator_view_from_cpu_tensor(h)
    if w.expert_scale is not None:
        w.expert_scale = w.expert_scale.to(dev)
    x = torch.randn(1, w.k, device=dev, dtype=torch.bfloat16)
    xq = D.quantize_q8(x)
    out = torch.empty(8, w.n, device=dev, dtype=torch.bfloat16)
    by = 8 * w.nbytes() / 128
    res = []
    for bn, nw in itertools.product((16, 32, 64, 128, 256), (1, 2, 4, 8)):
        ids = torch.randperm(128, device=dev)[:8].int()
        try:
            ms = bench(lambda: D.gemv_q8(xq, w, out, rows=8, ids=ids, topk=8, gather=True, bn=bn, nw=nw))
            res.append((ms * 1e3, bn, nw))
        except Exception as ex:  # noqa: BLE001
            print("skip", bn, nw, type(ex).__name__)
    res.sort()
    dflt = [f"{r[0]:.0f}us" for r in res if (r[1], r[2]) == D.DEFAULT_CFG[w.kind]]
    print(name, "host-RAM best:", [f"{r[0]:.0f}us ({by / r[0] / 1e3:.1f} GB/s) bn={r[1]} nw={r[2]}" for r in res[:3]],
          "default:", dflt)
