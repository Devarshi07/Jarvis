"""Fetch-to-VRAM decode path for host experts: same output as the direct UVA path, and faster."""
import os
import sys

import torch
import triton

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm_inkgguf import dp4a as D, fetch as F  # noqa: E402
from vllm_inkgguf.gguf_tensors import GGUFFile  # noqa: E402
from vllm_inkgguf.patches import _split_experts, _to_host_uva  # noqa: E402

f = GGUFFile(os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf"))
dev = torch.device("cuda")
ok = True
for layer, split in ((20, None), (0, None), (21, 80)):
    w13 = f.qweight(f"blk.{layer}.ffn_gate_up_exps.weight")
    w2 = f.qweight(f"blk.{layer}.ffn_down_exps.weight")
    lo, hi = 0, 128
    if split:
        perm = torch.arange(128)
        _, w13 = _split_experts(w13, perm, split)
        _, w2 = _split_experts(w2, perm, split)
        lo = split
    keep = [_to_host_uva(w13, dev), _to_host_uva(w2, dev)]
    F.alloc(F.scratch_bytes((w13, w2)), dev)
    for tokens in (1, 3):
        rows = tokens * 8
        ids = torch.stack([torch.randperm(128)[:8] for _ in range(tokens)]).int().to(dev).view(-1)
        x = torch.randn(tokens, w13.k, device=dev, dtype=torch.bfloat16)
        xq = D.quantize_q8(x)
        ref = torch.zeros(rows, w13.n, device=dev, dtype=torch.bfloat16)
        out = torch.zeros_like(ref)
        direct = lambda: D.gemv_q8(xq, w13, ref, rows=rows, ids=ids, topk=8, gather=True, erange=(lo, hi))  # noqa: E731

        def fetched():
            (s13, s2), slots = F.fetch((w13, w2), ids, rows, lo, hi)
            D.gemv_q8(xq, s13, out, rows=rows, ids=slots, topk=8, gather=True)
        direct()
        fetched()
        mask = (ids >= lo) & (ids < hi)
        err = ((out[mask].float() - ref[mask].float()).abs().max() / ref[mask].float().abs().max()).item()
        t_d = triton.testing.do_bench(direct, warmup=3, rep=20) * 1e3
        t_f = triton.testing.do_bench(fetched, warmup=3, rep=20) * 1e3
        nexp = int(mask.sum())
        print(f"layer {layer} split={split} tokens={tokens} ({nexp} host experts): max rel diff {err:.1e} | "
              f"gate_up direct {t_d:.0f} us, fetch(w13+w2)+gemv {t_f:.0f} us", flush=True)
        ok &= err < 1e-2
print("PASS" if ok else "FAIL")
