"""vLLM general plugin: split-K Triton GEMM for Qwen3.5's GDN `in_proj_ba` at decode sizes (opt-in).

OFF unless VLLM_BAGEMV=1. With it off, register() returns before doing anything.

Why (profile 2026-11-30, logs/window/profile-xqa): `in_proj_ba` is a BF16 [64, 4096] projection in
each of the 24 Gated DeltaNet layers (kept unquantized by the quant recipe). cuBLAS runs it as a
4-CTA kernel, 65 us per call, on vLLM's aux stream beside the in_proj_qkvz Marlin GEMM, which it
slows from ~70 to ~92 us: ~0.5 ms of a ~14 ms decode step. The split-K kernel spreads the 512 KB
read over all SMs (two short launches), so the overlap costs only a few microseconds.

How: after the worker loads the model, every module whose name ends in `in_proj_ba` and that
is an unquantized 2-D BF16 linear without bias gets an instance-level `forward` wrapper:
  * x is 2-D, 1 <= M <= 16 tokens, unit stride on K, same dtype as the weight -> Triton kernel;
  * anything else (prefill chunks, odd strides, a Triton error) -> the original forward.
The kernel is compiled for the M specialisations Triton distinguishes (1, other, multiple of 16)
right after load, so nothing JIT-compiles during CUDA-graph capture. If the Triton path ever
raises, the wrapper logs it once and uses cuBLAS for the rest of the process.

vLLM's own CuTe-DSL skinny GEMM (`use_skinny_gemm`) has measured plans only for sm_121 shapes,
not for sm_120 / (64, 4096), so it never engages here; bench.py compares against it.

Knobs (for the benchmark window): VLLM_BAGEMV_SPLIT_K (16), VLLM_BAGEMV_BLOCK_N (16),
VLLM_BAGEMV_BLOCK_K (128), VLLM_BAGEMV_WARPS (4), VLLM_BAGEMV_MAX_M (16).

To remove it: unset VLLM_BAGEMV, or `pip uninstall vllm-bagemv`.
"""
from __future__ import annotations

import importlib.abc
import logging
import os
import sys

# Under "vllm." so vLLM's log handlers print it (a top-level logger's INFO lines are dropped).
logger = logging.getLogger("vllm.plugins.vllm_bagemv")
_TARGET = "vllm.v1.worker.gpu_worker"
_REGISTERED = False


def _env_int(name: str, default: int) -> int:
    v = os.environ.get(name)
    return int(v) if v else default


def knobs() -> dict:
    return {
        "split_k": _env_int("VLLM_BAGEMV_SPLIT_K", 16),
        "block_n": _env_int("VLLM_BAGEMV_BLOCK_N", 16),
        "block_k": _env_int("VLLM_BAGEMV_BLOCK_K", 128),
        "num_warps": _env_int("VLLM_BAGEMV_WARPS", 4),
    }


def eligible(module) -> bool:
    import torch

    w = getattr(module, "weight", None)
    qm = type(getattr(module, "quant_method", None)).__name__
    return (
        isinstance(w, torch.Tensor)
        and w.dim() == 2
        and w.dtype in (torch.bfloat16, torch.float16)
        and w.is_contiguous()
        and getattr(module, "bias", None) is None
        and qm == "UnquantizedLinearMethod"
        and getattr(module, "tp_size", 1) == 1
    )


def wrap_module(module, max_m: int | None = None, kn: dict | None = None) -> None:
    """Install the Triton fast path on one linear module (idempotent)."""
    from .kernel import BLOCK_M, skinny_gemm

    if getattr(module.forward, "_bagemv", False):
        return
    orig = module.forward
    weight = module.weight
    max_m = min(max_m or _env_int("VLLM_BAGEMV_MAX_M", BLOCK_M), BLOCK_M)
    kn = kn or knobs()
    state = {"broken": False}

    def forward(x, *args, **kwargs):
        if (
            not state["broken"]
            and not args and not kwargs
            and x.dim() == 2
            and 1 <= x.shape[0] <= max_m
            and x.dtype == weight.dtype
            and x.stride(1) == 1
            and x.device == weight.device
        ):
            try:
                return skinny_gemm(x, weight, **kn), None
            except Exception:
                state["broken"] = True
                logger.exception("vllm_bagemv: Triton path failed; using cuBLAS for this process")
        return orig(x, *args, **kwargs)

    forward._bagemv = True
    forward.__wrapped__ = orig
    module.forward = forward


def install(model) -> int:
    """Wrap every eligible `*.in_proj_ba` in `model`, warm the kernel up, return the count."""
    import torch

    from .kernel import skinny_gemm

    kn = knobs()
    shapes = set()
    n = 0
    for name, mod in model.named_modules():
        if not name.endswith("in_proj_ba"):
            continue
        if not eligible(mod):
            logger.warning("vllm_bagemv: %s not eligible (%s); left on cuBLAS", name,
                           type(getattr(mod, "quant_method", None)).__name__)
            continue
        wrap_module(mod, kn=kn)
        shapes.add((tuple(mod.weight.shape), mod.weight.dtype, mod.weight.device))
        n += 1
    # Compile every Triton specialisation now (M == 1, M % 16 == 0, other), not during capture.
    for (N, K), dtype, device in shapes:
        if device.type != "cuda":
            continue
        w = torch.zeros((N, K), dtype=dtype, device=device)
        for m in (1, 2, 16):
            skinny_gemm(torch.zeros((m, K), dtype=dtype, device=device), w, **kn)
        torch.cuda.synchronize(device)
    if n:
        logger.info("vllm_bagemv: split-K Triton GEMM on %d in_proj_ba layers %s (%s)", n,
                    sorted(s[0] for s in shapes), kn)
    return n


def _patch(mod) -> None:
    worker_cls = getattr(mod, "Worker", None)
    if worker_cls is None:
        logger.warning("vllm_bagemv: gpu_worker.Worker not found; plugin inactive")
        return
    if getattr(worker_cls, "_bagemv_patched", False):
        return
    orig = worker_cls.load_model

    def load_model(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        try:
            runner = self.model_runner
            model = runner.get_model() if hasattr(runner, "get_model") else runner.model
            install(model)
        except Exception:
            logger.exception("vllm_bagemv: install failed; in_proj_ba stays on cuBLAS")
        return out

    worker_cls.load_model = load_model
    worker_cls._bagemv_patched = True


class _PostImport(importlib.abc.MetaPathFinder):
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
                        logger.exception("vllm_bagemv: patch failed; plugin inactive")

                spec.loader.exec_module = exec_and_patch
                return spec
        return None


def register() -> None:
    global _REGISTERED
    if _REGISTERED or os.environ.get("VLLM_BAGEMV", "0") != "1":
        return
    _REGISTERED = True
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
    else:
        sys.meta_path.insert(0, _PostImport())
