"""GGUF (drofn) vs original checkpoint: same tensors, same row order? (correlation per tensor)."""
import os, sys
import numpy as np, torch
from safetensors import safe_open
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm_inkgguf.gguf_tensors import GGUFFile

ROOT = os.path.join(os.path.dirname(__file__), "../../models")
f = GGUFFile(f"{ROOT}/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf")
st = safe_open(f"{ROOT}/inkling-2-mini-nvfp4/model-00001-of-00001.safetensors", "pt")
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])

def orig_expert(L, name, e):
    w = st.get_slice(f"model.llm.layers.{L}.mlp.experts.{name}_weight")[e]
    s = st.get_slice(f"model.llm.layers.{L}.mlp.experts.{name}_weight_scale")[e]
    if w.dtype == torch.uint8:  # NVFP4
        vals = torch.empty(w.shape[0], w.shape[1] * 2)
        vals[:, 0::2] = E2M1[(w & 15).long()]; vals[:, 1::2] = E2M1[(w >> 4).long()]
        vals = vals.view(w.shape[0], -1, 16) * s.float()[:, :, None]
        amax = st.get_tensor(f"model.llm.layers.{L}.mlp.experts.{name}_weight_amax")[e]
        den = st.get_tensor(f"model.llm.layers.{L}.mlp.experts.{name}_weight_outer_scale_denominator")[0]
        return vals.reshape(w.shape[0], -1) * (amax / den), "nvfp4"
    vals = w.float().view(w.shape[0], -1, 32) * torch.exp2(s.float() - 127)[:, :, None]  # MXFP8
    return vals.reshape(w.shape[0], -1), "mxfp8"

def corr(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    return float(torch.dot(a, b) / (a.norm() * b.norm())), float(b.norm() / a.norm())

e = 5
for L in (0, 9, 15, 21):
    o, kind = orig_expert(L, "w13", e)
    o = torch.cat([o[0::2], o[1::2]])  # interleaved (gate, up) rows -> [gate; up]
    qn = f"blk.{L}.ffn_gate_up_exps.weight"
    g = torch.from_numpy(f.reference_dequant(qn, slice(e * 2304, (e + 1) * 2304)))
    sc = f.dense_f32(qn.replace("weight", "scale"))[e].item() if qn.replace("weight", "scale") in f.tensors else 1.0
    c, r = corr(o, g * sc)
    o2, _ = orig_expert(L, "w2", e)
    dn = f"blk.{L}.ffn_down_exps.weight"
    g2 = torch.from_numpy(f.reference_dequant(dn, slice(e * 2304, (e + 1) * 2304)))
    sc2 = f.dense_f32(dn.replace("weight", "scale"))[e].item() if dn.replace("weight", "scale") in f.tensors else 1.0
    c2, r2 = corr(o2, g2 * sc2)
    print(f"layer {L:2d} ({kind}) gate_up corr {c:.4f} norm-ratio {r:.3f} | down corr {c2:.4f} norm-ratio {r2:.3f} | scale {sc:.3g}")

for gname, hname in [("attn_q", "wq_du"), ("attn_k", "wk_dv"), ("attn_v", "wv_dv"), ("attn_gate", "gate_attn"),
                     ("attn_output", "wo_ud"), ("attn_rel", "wr_du")]:
    o = st.get_tensor(f"model.llm.layers.4.attn.{hname}.weight").float()
    g = torch.from_numpy(f.reference_dequant(f"blk.4.{gname}.weight", slice(0, o.shape[0])))
    print(f"{gname:12s} <-> {hname:10s} shape {tuple(o.shape)} corr {corr(o, g)[0]:.4f}")
o = st.get_tensor("model.llm.unembed.weight").float()[:4096]
g = torch.from_numpy(f.reference_dequant("output.weight", slice(0, 4096)))
print("output       <-> unembed     corr", round(corr(o, g)[0], 4))
