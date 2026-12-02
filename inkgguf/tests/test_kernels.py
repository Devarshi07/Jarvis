"""Triton GGUF dequant / GEMMs vs llama.cpp's gguf-py reference, on real tensors of the drofn file."""
import os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm_inkgguf.gguf_tensors import GGUFFile
from vllm_inkgguf import kernels as K

GG = os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf")
f = GGUFFile(GG)
dev = "cuda"
cases = [
    ("blk.0.ffn_gate_up_exps.weight", "IQ1_S"),
    ("blk.9.ffn_gate_up_exps.weight", "IQ2_XXS"),
    ("blk.15.ffn_gate_up_exps.weight", "IQ2_XS"),
    ("blk.3.ffn_down_exps.weight", "Q2_0"),
    ("blk.4.attn_q.weight", "Q4_K"),
    ("output.weight", "IQ4_XS"),
]
ok = True
for name, tname in cases:
    rows = slice(3 * 2304 if "exps" in name else 0, (3 * 2304 if "exps" in name else 0) + 96)
    qw = f.qweight(name, rows).to(dev)
    ref = torch.from_numpy(f.reference_dequant(name, rows)).to(dev)
    got = K.dequantize(qw)
    err = (got - ref).abs().max().item()
    print(f"{tname:8s} {name:34s} dequant max|diff| = {err:.3e}  (ref max {ref.abs().max().item():.3f})")
    ok &= err <= 1e-6 * max(1.0, ref.abs().max().item())
    # dense GEMM vs torch
    for m in (1, 7, 100):
        x = torch.randn(m, qw.k, device=dev, dtype=torch.bfloat16)
        y = K.gguf_linear(x, qw, out_dtype=torch.float32)
        yr = x.float() @ ref.bfloat16().float().T
        rel = ((y - yr).norm() / yr.norm()).item()
        ok &= rel < (1.2e-2 if m <= 4 else 5e-3)
        print(f"          gemm m={m:3d} rel err {rel:.2e}")
print("ALL OK" if ok else "FAILURES")
