"""vLLM general plugin: Hadamard-rotated attention for a more accurate 4-bit KV cache (opt-in).

OFF unless VLLM_KVROT=1. With it off, register() returns immediately.

Why: NVFP4 stores K/V in blocks of 16 values that share one FP8 scale. A few large channels
(RoPE dims, outlier features) set the scale for their block and crush the small values next
to them. Multiplying each head vector by an orthonormal Hadamard matrix H (H = H^T = H^-1)
spreads every outlier over all 256 dims, so the blocks get similar ranges and 4-bit loses far
less. This is the QuaRot/SpinQuant idea applied to the KV cache only.

EXPERIMENTAL: NVFP4's 16-value blocks already isolate outliers, so rotation is not a sure win.
On synthetic K it cut 4-bit attention error up to ~30% for moderate, query-aligned outliers
(x3-x20) and raised it for extreme ones (x50) (tests/test_kvrot.py, bench/REPORT.md). Keep it
only if KL vs FP8 KV, RULER NIAH and think_check improve on the real model.

Exactness: attention is unchanged in exact arithmetic.
    scores: (q H)(k H)^T = q H H^T k^T = q k^T
    values: softmax(.) (v H) = o H, and o = (o H) H
So per full-attention layer we rotate q, k, v after RoPE, run vLLM's attention unchanged
(KV is quantized in the rotated basis), and rotate the output back before Qwen's sigmoid
output gate and o_proj. Rounding error is ~one bf16 ulp per rotation.

Scope: every `Qwen3NextAttention` (Qwen3.5's full-attention layers, and the MTP drafter's,
which uses the same class, so drafter and target stay consistent). The Gated DeltaNet layers
have no KV cache and are untouched. Cost: four [tokens*heads, 256] x [256, 256] bf16 GEMMs per
attention layer (8 layers + MTP), small next to the 9B weights. It works with CUDA graphs
because it is plain tensor ops inside the captured forward.

Prefix-cached KV is only valid within one server run (the basis must not change), which
is always true because the setting is fixed per process.

To remove it: unset VLLM_KVROT, or `pip uninstall vllm-kvrot`.
"""
from __future__ import annotations

import importlib.abc
import logging
import os
import sys

logger = logging.getLogger("vllm_kvrot")
_TARGET = "vllm.model_executor.models.qwen3_next"
_REGISTERED = False
_H_CACHE: dict = {}


def hadamard(n: int, dtype, device):
    """Orthonormal Sylvester Hadamard matrix of size n (a power of two)."""
    import torch

    key = (n, dtype, str(device))
    h = _H_CACHE.get(key)
    if h is None:
        if n & (n - 1):
            raise ValueError(f"head_dim {n} is not a power of two")
        m = torch.ones(1, 1, dtype=torch.float64)
        while m.shape[0] < n:
            m = torch.cat([torch.cat([m, m], 1), torch.cat([m, -m], 1)], 0)
        h = (m / n**0.5).to(dtype=dtype, device=device).contiguous()
        _H_CACHE[key] = h
    return h


def rotate(x, head_dim: int):
    """x: [..., heads*head_dim] (or [..., heads, head_dim]) -> same shape, each head times H."""
    h = hadamard(head_dim, x.dtype, x.device)
    return (x.reshape(-1, head_dim) @ h).view(x.shape)


def _wrap_attention(attn_module, head_dim: int, head_dim_v: int) -> None:
    orig = attn_module.forward

    def forward(query, key, value, *args, **kwargs):
        out = orig(rotate(query, head_dim), rotate(key, head_dim), rotate(value, head_dim_v), *args, **kwargs)
        return rotate(out, head_dim_v)

    forward.__wrapped__ = orig
    attn_module.forward = forward


def _patch(mod) -> None:
    cls = getattr(mod, "Qwen3NextAttention", None)
    if cls is None:
        logger.warning("vllm_kvrot: Qwen3NextAttention not found; plugin inactive")
        return
    if getattr(cls, "_kvrot_patched", False):
        return
    orig_init = cls.__init__

    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        attn = getattr(self, "attn", None)
        hd = getattr(self, "head_dim", None)
        if attn is None or hd is None or hd & (hd - 1):
            logger.warning("vllm_kvrot: unexpected attention layout; layer left unrotated")
            return
        hd_v = getattr(attn, "head_size_v", hd)
        _wrap_attention(attn, hd, hd_v)

    cls.__init__ = __init__
    cls._kvrot_patched = True
    logger.info("vllm_kvrot: Hadamard-rotated q/k/v/out on Qwen3NextAttention (4-bit KV accuracy)")


class _PostImport(importlib.abc.MetaPathFinder):
    """Run `_patch` right after the target module is imported, without importing it ourselves
    (register() runs in every vLLM process, including the API server, which never needs it)."""

    # Re-entrancy guard: several plugins can hook the same module (bagemv and cpuvision both hook
    # gpu_worker). Each asks the other finders for the spec, so without the guard two hooks call
    # each other forever (RecursionError at startup, 2026-11-30). With it, the inner hook skips
    # itself, the next finder returns the real spec, and every hook wraps exec_module once.
    _busy = False

    def find_spec(self, fullname, path, target=None):
        if fullname != _TARGET or self._busy:
            return None
        self._busy = True
        try:
            return self._find(fullname, path, target)
        finally:
            self._busy = False

    def _find(self, fullname, path, target):
        for finder in sys.meta_path:
            if finder is self or not hasattr(finder, "find_spec"):
                continue
            spec = finder.find_spec(fullname, path, target)
            if spec is not None and spec.loader is not None:
                exec_module = spec.loader.exec_module

                def exec_and_patch(module, _exec=exec_module):
                    _exec(module)
                    try:
                        _patch(module)
                    except Exception:
                        logger.exception("vllm_kvrot: patch failed; plugin inactive")

                spec.loader.exec_module = exec_and_patch
                return spec
        return None


def register() -> None:
    global _REGISTERED
    if _REGISTERED or os.environ.get("VLLM_KVROT", "0") != "1":
        return
    _REGISTERED = True
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
    else:
        sys.meta_path.insert(0, _PostImport())
