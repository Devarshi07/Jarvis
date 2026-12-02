"""Experts split into a VRAM segment and a host-RAM segment (permuted ids) must give the same
outputs as the unsplit layer: decode GEMV and both prefill GEMMs."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size  # noqa: E402

from vllm_inkgguf import dp4a as D  # noqa: E402
from vllm_inkgguf.gguf_tensors import GGUFFile  # noqa: E402
from vllm_inkgguf.kernels import gguf_moe  # noqa: E402
from vllm_inkgguf.patches import PREFILL_CFG, _split_experts, _to_host_uva  # noqa: E402

GG = os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf")
f = GGUFFile(GG)
dev = torch.device("cuda")
torch.manual_seed(0)
ok = True
for name in ["blk.3.ffn_gate_up_exps.weight", "blk.9.ffn_down_exps.weight", "blk.20.ffn_gate_up_exps.weight"]:
    w = f.qweight(name)
    e = w.num_experts
    perm = torch.randperm(e)
    ng = 96
    g, h = _split_experts(w, perm, ng)
    g.to(dev)
    keep = _to_host_uva(h, dev)
    w.to(dev)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(e)  # old id -> new id
    for tokens in (1, 3, 128):
        topk = 8
        new_ids = torch.stack([torch.randperm(e)[:topk] for _ in range(tokens)]).int().to(dev)
        old_ids = perm.to(dev)[new_ids.long()].int()
        x = torch.randn(tokens, w.k, device=dev, dtype=torch.bfloat16)
        rows = tokens * topk
        if rows <= 32:
            xq = D.quantize_q8(x)
            ref = torch.empty(rows, w.n, device=dev, dtype=torch.bfloat16)
            D.gemv_q8(xq, w, ref, rows=rows, ids=old_ids.view(-1), topk=topk, gather=True)
            out = torch.empty_like(ref)
            for seg, lo, hi in ((g, 0, ng), (h, ng, e)):
                D.gemv_q8(xq, seg, out, rows=rows, ids=new_ids.view(-1), topk=topk, gather=True, erange=(lo, hi))
            err = ((out.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
            nbad = (out != ref).any(1).sum().item()
            print(f"{name} decode tokens={tokens}: max rel diff {err:.2e}, rows differing {nbad}/{rows}")
            ok &= err < 1e-2
        else:
            impl, bm, bn, nw = PREFILL_CFG[w.kind]
            ref = torch.empty(rows, w.n, device=dev, dtype=torch.bfloat16)
            out = torch.empty_like(ref)
            m_old = moe_align_block_size(old_ids, bm, e, ignore_invalid_experts=True)[:3]
            m_new = moe_align_block_size(new_ids, bm, e, ignore_invalid_experts=True)[:3]
            if impl == "dp4a":
                xq = D.quantize_q8(x)
                D.grouped_q8(xq, w, ref, m=rows, moe=m_old, topk=topk, gather=True, bm=bm, bn=bn, nw=nw)
                for seg, lo, hi in ((g, 0, ng), (h, ng, e)):
                    D.grouped_q8(xq, seg, out, m=rows, moe=m_new, topk=topk, gather=True, bm=bm, bn=bn, nw=nw,
                                 erange=(lo, hi))
            else:
                gguf_moe(x, w, *m_old, rows, topk, True, bm, out=ref, bn=bn, nw=nw)
                for seg, lo, hi in ((g, 0, ng), (h, ng, e)):
                    gguf_moe(x, seg, *m_new, rows, topk, True, bm, out=out, bn=bn, nw=nw, erange=(lo, hi))
            err = ((out.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
            print(f"{name} prefill ({impl}) tokens={tokens}: max rel diff {err:.2e}")
            ok &= err < 1e-2
print("PASS" if ok else "FAIL")
