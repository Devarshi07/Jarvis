"""vLLM general plugin: Triton decode attention for the NVFP4 KV cache (opt-in).

OFF unless VLLM_FP4ATTN=1. With it off, register() returns before doing anything, so having
the package installed changes nothing.

When on, it swaps the XQA decode call in vLLM's FlashInfer backend
(`vllm.v1.attention.backends.flashinfer.flashinfer_xqa_batch_decode_with_kv_cache`, looked up
by name at call time; it is the only caller) for a wrapper. The wrapper sends a call to
`kernel.nvfp4_paged_decode` only if all of these hold, and otherwise passes it to XQA unchanged:
  * the KV cache is NVFP4 (kv_cache_sf is given);
  * there are no attention sinks and no sliding window;
  * the batch has uniform query lengths (no ragged q_cu_seq_lens; MTP k=1 gives 2 per request);
  * with q_len > 1 the draft mask is the causal one. vLLM routes NON-causal decodes (DFlash-style
    drafters) through XQA with an all-visible mask; the mask buffer is checked once per buffer
    in an eager call (vLLM's warm-up before graph capture) and the verdict is cached;
  * query/out hold num_reqs * q_len rows, the scales are Python floats, the layout is HND or
    NHD, and the query is bf16/fp16.
If the Triton path raises (a bad tuning knob, a compile error), the wrapper logs it once and
uses XQA for the rest of the process instead of taking the engine down.

Knobs (for tuning during the benchmark window):
  VLLM_FP4ATTN_SPLITS   force the split count (default: about 2 programs per SM)
  VLLM_FP4ATTN_BLOCK_N  KV tokens per tile, power of two >= 16 (default 32; 64 doubles shared mem)
  VLLM_FP4ATTN_WARPS    warps per program (default 4)

To remove it: unset VLLM_FP4ATTN, or `pip uninstall vllm-fp4attn` from envs/vllm.
"""
from __future__ import annotations

import importlib.abc
import logging
import os
import sys

logger = logging.getLogger("vllm_fp4attn")
_TARGET = "vllm.v1.attention.backends.flashinfer"
_NAME = "flashinfer_xqa_batch_decode_with_kv_cache"
_REGISTERED = False


def _env_int(name: str) -> int | None:
    v = os.environ.get(name)
    return int(v) if v else None


def _make_wrapper(orig, causal_mask_factory=None):
    import torch

    from .kernel import nvfp4_paged_decode

    splits = _env_int("VLLM_FP4ATTN_SPLITS")
    block_n = _env_int("VLLM_FP4ATTN_BLOCK_N") or 32
    warps = _env_int("VLLM_FP4ATTN_WARPS") or 4
    seen: set[str] = set()
    verdicts: dict[tuple[int, int], bool] = {}
    state = {"broken": False}

    def note(msg: str) -> None:
        if msg not in seen:
            seen.add(msg)
            logger.info("vllm_fp4attn: %s", msg)

    def mask_is_causal(mask, q_len: int) -> bool | None:
        """True/False, or None when it can't be checked now (inside graph capture)."""
        if q_len <= 1 or mask is None:
            return True
        if mask.numel() == 0:
            return True
        key = (mask.data_ptr(), q_len)
        v = verdicts.get(key)
        if v is not None:
            return v
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            return None
        if causal_mask_factory is None:
            return None
        causal = causal_mask_factory(q_len, True, mask.device)  # [q_len, words]
        m = mask.reshape(-1, *causal.shape)
        v = bool((m == causal.to(m.dtype)).all().item())
        verdicts[key] = v
        return v

    def xqa_or_triton(**kw):
        query, out = kw.get("query"), kw.get("out")
        kv, sf = kw.get("kv_cache"), kw.get("kv_cache_sf")
        seq_lens = kw.get("seq_lens")
        q_len = kw.get("q_len_per_req") or 1
        reason = None
        if state["broken"]:
            reason = "Triton path disabled after an error"
        elif sf is None or not isinstance(kv, (tuple, list)) or not isinstance(sf, (tuple, list)):
            reason = "KV cache is not NVFP4"
        elif kw.get("sinks") is not None:
            reason = "attention sinks"
        elif kw.get("window_left", -1) not in (-1, None):
            reason = "sliding window"
        elif kw.get("q_cu_seq_lens") is not None:
            reason = "ragged decode batch"
        elif not isinstance(kw.get("bmm1_scale"), float) or not isinstance(kw.get("bmm2_scale"), float):
            reason = "tensor bmm scales"
        elif kw.get("kv_layout", "NHD") not in ("HND", "NHD"):
            reason = f"layout {kw.get('kv_layout')}"
        elif query is None or out is None or query.dtype not in (torch.bfloat16, torch.float16):
            reason = "query dtype"
        elif seq_lens is None or query.shape[0] < seq_lens.shape[0] * q_len or out.shape[0] < seq_lens.shape[0] * q_len:
            reason = "query rows != requests x q_len"
        else:
            causal = mask_is_causal(kw.get("mask"), q_len)
            if causal is None:
                reason = "draft mask not verified yet (first seen during graph capture)"
            elif not causal:
                reason = "non-causal draft mask"
        if reason is not None:
            note(f"using XQA ({reason})")
            return orig(**kw)

        try:
            nvfp4_paged_decode(
                query=query,
                kv_data=tuple(kv),
                kv_scales=tuple(sf),
                block_tables=kw["block_tables"],
                seq_lens=seq_lens,
                bmm1_scale=kw["bmm1_scale"],
                bmm2_scale=kw["bmm2_scale"],
                out=out,
                kv_layout=kw.get("kv_layout", "NHD"),
                q_len_per_req=q_len,
                num_splits=splits,
                block_n=block_n,
                num_warps=warps,
            )
        except Exception:
            state["broken"] = True
            logger.exception("vllm_fp4attn: Triton decode failed; falling back to XQA for this process")
            return orig(**kw)
        note(f"NVFP4 decode via Triton (splits={splits or 'auto'}, block_n={block_n}, warps={warps})")
        return out

    xqa_or_triton.__wrapped__ = orig
    return xqa_or_triton


def _patch(mod) -> None:
    orig = getattr(mod, _NAME, None)
    if orig is None:
        logger.warning("vllm_fp4attn: %s not found in vLLM; plugin inactive", _NAME)
        return
    if hasattr(orig, "__wrapped__"):
        return
    setattr(mod, _NAME, _make_wrapper(orig, getattr(mod, "_make_xqa_draft_block_mask", None)))
    logger.info("vllm_fp4attn: patched %s (NVFP4 KV decode -> Triton)", _NAME)


class _PostImport(importlib.abc.MetaPathFinder):
    """Patch right after the backend module is imported, without importing it ourselves."""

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
                        logger.exception("vllm_fp4attn: failed to patch; plugin inactive")

                spec.loader.exec_module = exec_and_patch
                return spec
        return None


def register() -> None:
    global _REGISTERED
    if _REGISTERED or os.environ.get("VLLM_FP4ATTN", "0") != "1":
        return
    _REGISTERED = True
    try:
        if _TARGET in sys.modules:
            _patch(sys.modules[_TARGET])
        else:
            sys.meta_path.insert(0, _PostImport())
    except Exception:  # never take the server down over an optional kernel
        logger.exception("vllm_fp4attn: failed to patch; plugin inactive")
