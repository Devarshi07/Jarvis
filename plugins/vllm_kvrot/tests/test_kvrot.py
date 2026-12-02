"""CPU tests for vllm_kvrot (no GPU needed):
    CUDA_VISIBLE_DEVICES="" envs/vllm/bin/python plugins/vllm_kvrot/tests/test_kvrot.py

1. exactness: rotated attention == plain attention (fp32);
2. benefit (informational): NVFP4 attention error with and without rotation on synthetic K
   with outlier channels. It is data-dependent (see the note in main), so the verdict comes from
   RULER/KL/think_check on the GPU;
3. wiring: the post-import hook patches vLLM's real Qwen3NextAttention class.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vllm_kvrot"))
sys.path.insert(0, str(ROOT / "vllm_fp4attn" / "tests"))
import vllm_kvrot as K  # noqa: E402
from test_kernel import dequantize_nvfp4, quantize_nvfp4  # noqa: E402

D, HQ, HKV, T = 256, 16, 4, 512


def attend(q, k, v):
    """q [Hq, D] (one query token), k/v [T, Hkv, D] -> [Hq, D], fp32 GQA."""
    g = HQ // HKV
    out = torch.empty(HQ, D)
    for h in range(HQ):
        s = k[:, h // g] @ q[h] / D**0.5
        out[h] = torch.softmax(s, 0) @ v[:, h // g]
    return out


def nvfp4_roundtrip(x):
    gs = float(x.abs().max()) / (6 * 448)
    p, sf = quantize_nvfp4(x, gs)
    return dequantize_nvfp4(p, sf) * gs


def main() -> int:
    torch.manual_seed(0)
    fails = 0
    # realistic-ish K: most channels ~N(0,1), a few RoPE/outlier channels 20-60x larger
    k = torch.randn(T, HKV, D)
    outlier = torch.tensor([3, 4, 37, 38, 101, 160, 161, 230])
    k[..., outlier] *= torch.empty(len(outlier)).uniform_(20, 60)
    v = torch.randn(T, HKV, D) * 0.5
    v[..., 17] *= 15
    q = torch.randn(HQ, D)
    q[..., outlier] *= 3

    exact = attend(q, k, v)
    H = K.hadamard(D, torch.float32, "cpu")
    rot = attend(q @ H, k @ H, v @ H) @ H
    err = (rot - exact).abs().max().item()
    ok = err < 1e-4
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} exactness: max|rotated - plain| = {err:.2e}")

    plain_q = attend(q, nvfp4_roundtrip(k), nvfp4_roundtrip(v))
    rot_q = attend(q @ H, nvfp4_roundtrip(k @ H), nvfp4_roundtrip(v @ H)) @ H
    e_plain = ((plain_q - exact).norm() / exact.norm()).item()
    e_rot = ((rot_q - exact).norm() / exact.norm()).item()
    # Informational only: on synthetic data rotation helps for moderate, query-aligned outliers
    # (x3-x20) and hurts for extreme ones (x50), because NVFP4's 16-value blocks already isolate
    # outliers. Whether it helps Qwen3.5 is decided on real activations (KL/RULER/think_check).
    print(f"INFO NVFP4 attention error (synthetic, x20-60 outliers): plain {e_plain:.2%} -> rotated {e_rot:.2%}")

    # rotate() on vLLM's flattened [tokens, heads*D] layout matches per-head H
    x = torch.randn(5, HKV * D, dtype=torch.bfloat16)
    y = K.rotate(x, D)
    ref = (x.float().view(5, HKV, D) @ H).view(5, -1)
    err = (y.float() - ref).abs().max().item()
    ok = err < 0.05 and y.shape == x.shape
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} rotate() on [tokens, heads*D] bf16: max err {err:.2e}")

    os.environ["VLLM_KVROT"] = "1"
    K.register()
    import vllm.model_executor.models.qwen3_next as qn  # noqa: E402
    ok = getattr(qn.Qwen3NextAttention, "_kvrot_patched", False)
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} post-import hook patched vLLM Qwen3NextAttention")

    class FakeAttn(torch.nn.Module):
        head_size_v = D

        def forward(self, q, k, v, output_shape=None):
            g = HQ // HKV
            qh, kh, vh = q.view(-1, HQ, D), k.view(-1, HKV, D), v.view(-1, HKV, D)
            s = torch.einsum("hd,thd->ht", qh[0], kh.repeat_interleave(g, 1)) / D**0.5
            return torch.einsum("ht,thd->hd", torch.softmax(s, -1), vh.repeat_interleave(g, 1)).reshape(1, -1)

    fa = FakeAttn()
    plain = fa(q.reshape(1, -1), k.reshape(T, -1), v.reshape(T, -1))
    K._wrap_attention(fa, D, D)
    wrapped = fa(q.reshape(1, -1), k.reshape(T, -1), v.reshape(T, -1))
    err = (wrapped - plain).abs().max().item()
    ok = err < 1e-4
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} wrapped Attention.forward == plain: max err {err:.2e}")
    return fails


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
