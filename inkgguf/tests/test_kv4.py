"""4-bit KV cache: store + attention kernels against vLLM's rel_attention on a bf16 cache.

1. kernel logic: vLLM's kernel on a bf16 cache holding the *dequantized* values must match
   our kernel on the 4-bit cache (only bf16 rounding differs).
2. quantization error: our kernel vs vLLM's kernel on the exact values, with and without
   the Hadamard rotation.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm.models.inkling2.nvidia.ops.attention import rel_decode_attention  # noqa: E402
from vllm.models.inkling2.nvidia.ops.attention_sm90 import MODE_OUT_LSE, rel_attention  # noqa: E402

from vllm_inkgguf import kv4  # noqa: E402

torch.manual_seed(0)
dev = "cuda"
H, HKV, D, E = 24, 8, 128, 1024
P = kv4.PAGE
PAGE_BYTES = 131072


def make_kv(n):
    k = torch.randn(n, HKV, D, device=dev)
    k[..., 5] *= 8.0  # outlier channels, as real keys have
    k[..., 77] *= 5.0
    k = k * torch.clamp(4.0 / k.norm(dim=-1, keepdim=True), max=1.0) * 3.0
    v = torch.randn(n, HKV, D, device=dev)
    v[..., 9] *= 4.0
    v = v / v.pow(2).mean(-1, keepdim=True).sqrt()
    return k.bfloat16(), v.bfloat16()


def setup(seq_lens, q_lens):
    nreq = len(seq_lens)
    max_blocks = max((s + P - 1) // P for s in seq_lens)
    perm = torch.randperm(nreq * max_blocks + 3, device=dev)[: nreq * max_blocks]
    bt = perm.view(nreq, max_blocks).int()
    nb = int(perm.max()) + 1
    ref = torch.zeros(nb, P, HKV, 2 * D, dtype=torch.bfloat16, device=dev)
    c4 = torch.zeros(nb, PAGE_BYTES, dtype=torch.uint8, device=dev)
    slots, ks, vs = [], [], []
    for r, s in enumerate(seq_lens):
        i = torch.arange(s, device=dev)
        slots.append(bt[r, i // P].long() * P + i % P)
        k, v = make_kv(s)
        ks.append(k)
        vs.append(v)
    slots, K, V = torch.cat(slots), torch.cat(ks), torch.cat(vs)
    stage = torch.cat([K, V], -1)[:, None]
    kv4.kv4_store(stage.contiguous(), slots, c4)
    return bt, ref, c4, slots, K, V


def fill_ref(ref, slots, K, V):
    flat = ref.view(-1, HKV, 2 * D)
    flat[slots] = torch.cat([K, V], -1).bfloat16()


def run_prefill(seq_lens, q_lens, local):
    bt, ref, c4, slots, K, V = setup(seq_lens, q_lens)
    kd, vd = kv4.dequant_ref(c4, slots, HKV)
    qerr = ((kd - K.float()).norm() / K.float().norm()).item(), ((vd - V.float()).norm() / V.float().norm()).item()
    T = sum(q_lens)
    q = (torch.randn(T, H, D, device=dev) * 0.3).bfloat16()
    rel = (torch.randn(T + 128, H, E + 256, device=dev) * 0.5).bfloat16()
    cu = torch.tensor([0] + list(torch.tensor(q_lens).cumsum(0)), device=dev, dtype=torch.int32)
    sl = torch.tensor(seq_lens, device=dev, dtype=torch.int32)
    win = E if local else 0
    args = dict(block_table=bt, cache_seqlens=sl, cu_seqlens_q=cu, max_query_len=max(q_lens),
                softmax_scale=D ** -0.5, window=win, num_splits=1, mode=MODE_OUT_LSE)

    def ref_run(kk, vv):
        fill_ref(ref, slots, kk, vv)
        o = torch.zeros(T, H, D, device=dev)
        l = torch.zeros(H, T, device=dev)
        rel_attention(q, ref[..., :D], ref[..., D:], o, l, rel, **args)
        return o, l

    o4 = torch.zeros(T, H, D, device=dev)
    l4 = torch.zeros(H, T, device=dev)
    kv4.rel_attention4(q, c4, o4, l4, rel, num_kv_heads=HKV, **args)
    o_deq, l_deq = ref_run(kd, vd)
    o_ex, _ = ref_run(K, V)
    e_logic = ((o4 - o_deq).norm() / o_deq.norm()).item()
    e_lse = (l4 - l_deq).abs().max().item()
    e_quant = ((o4 - o_ex).norm() / o_ex.norm()).item()
    return qerr, e_logic, e_lse, e_quant


def run_decode(seq_lens, local, splits):
    q_lens = [1] * len(seq_lens)
    bt, ref, c4, slots, K, V = setup(seq_lens, q_lens)
    kd, vd = kv4.dequant_ref(c4, slots, HKV)
    T = len(seq_lens)
    q = (torch.randn(T, H, D, device=dev) * 0.3).bfloat16()
    rel = (torch.randn(T + 128, H, E + 256, device=dev) * 0.5).bfloat16()
    gate = torch.randn(T, H * D, device=dev).bfloat16()
    sinks = torch.randn(T, H, device=dev).bfloat16()
    cu = torch.arange(T + 1, device=dev, dtype=torch.int32)
    sl = torch.tensor(seq_lens, device=dev, dtype=torch.int32)
    common = dict(block_table=bt, cache_seqlens=sl, cu_seqlens_q=cu, max_query_len=1,
                  num_actual_tokens=T, softmax_scale=D ** -0.5, is_local=local, num_splits=splits)
    o4 = torch.empty(T, H * D, device=dev, dtype=torch.bfloat16)
    kv4.decode_attention4(q, c4, rel, gate, sinks, o4, num_kv_heads=HKV, **common)
    outs = []
    for kk, vv in ((kd, vd), (K, V)):
        fill_ref(ref, slots, kk, vv)
        o = torch.empty(T, H * D, device=dev, dtype=torch.bfloat16)
        rel_decode_attention(q, ref[..., :D], ref[..., D:], rel, gate, sinks, o, **common)
        outs.append(o.float())
    e_logic = ((o4.float() - outs[0]).norm() / outs[0].norm()).item()
    e_quant = ((o4.float() - outs[1]).norm() / outs[1].norm()).item()
    return e_logic, e_quant


ok = True
for rot in (True, False):
    kv4.ROT = rot
    print(f"== rotation {'on' if rot else 'off'}")
    for seq, ql, local in (([300], [300], True), ([700, 2500], [200, 128], False), ([3000], [128], True)):
        qerr, el, else_, eq = run_prefill(seq, ql, local)
        print(f"prefill seq={seq} q={ql} local={local}: store err K {qerr[0]:.4f} V {qerr[1]:.4f} | "
              f"kernel vs ref(dequant) {el:.2e} lse {else_:.1e} | vs exact {eq:.4f}")
        ok &= el < 2e-2 and else_ < 5e-2
    for seq, local, splits in (([5000], False, 8), ([900, 4000, 20000], False, 16), ([5000, 200], True, 9), ([3000], True, 1)):
        el, eq = run_decode(seq, local, splits)
        print(f"decode seq={seq} local={local} splits={splits}: kernel vs ref(dequant) {el:.2e} | vs exact {eq:.4f}")
        ok &= el < 2e-2
print("PASS" if ok else "FAIL")
