"""vLLM general plugin: sliding-window KV for the Qwen3.5 MTP drafter layer only (opt-in).

OFF unless VLLM_MTP_SWA=<window tokens> (e.g. 4096). With it off, register() returns immediately.

Why (bench/PLAN-256K.md, A2): the KV pool holds 9 full-length attention layers per token, 8 for the
target model and 1 for the MTP drafter. That's 11,642 B/token live at k=2. The drafter only proposes
tokens, and the target verifies every one, so the drafter seeing just the last W tokens can't change
any answer. It can only change how often a draft is accepted. Taking the drafter layer out of the
full-length pool cuts the per-token cost by 1/9 (~10,350 B/token), about 0.28 GiB at 256K.

How: vLLM's `Attention` takes `per_layer_sliding_window`. This plugin wraps `Attention.__init__`
and passes the window ONLY for layers whose prefix ends in `mtp.layers.<i>.self_attn.attn`
(the drafter). Every target layer is untouched (checked by name; anything else unchanged).
vLLM then gives the drafter layer a SlidingWindowSpec. That spec can't merge with full attention,
so the KV planner puts it in its own group and frees the blocks that fall out of the window.

Things the GPU window must measure (the gate, not assumptions):
  * decode speed: one sliding layer makes vLLM's planner use KV groups of 1 layer (33 groups instead of 4);
    the per-step metadata cost of that must not show up in Spec-Bench;
  * draft acceptance at short and long context;
  * KV pool size (GPU KV cache size line) and the startup JIT of the sliding-window XQA / FA2 variants.

To remove it: unset VLLM_MTP_SWA, or `pip uninstall vllm-mtpswa`.
"""
from __future__ import annotations

import importlib.abc
import logging
import os
import re
import sys

# Under "vllm." so vLLM's log handlers print it.
logger = logging.getLogger("vllm.plugins.vllm_mtpswa")
_TARGET = "vllm.model_executor.layers.attention.attention"
_DRAFTER = re.compile(r"(^|\.)mtp\.layers\.\d+\.self_attn\.attn$")
_REGISTERED = False


def window() -> int:
    w = int(os.environ["VLLM_MTP_SWA"])
    if w < 256:
        raise ValueError(f"VLLM_MTP_SWA={w}: use a window of at least 256 tokens")
    return w


def is_drafter(prefix: str) -> bool:
    return bool(_DRAFTER.search(prefix or ""))


def _patch(mod) -> None:
    cls = getattr(mod, "Attention", None)
    if cls is None:
        logger.warning("vllm_mtpswa: Attention not found in %s; plugin inactive", _TARGET)
        return
    if getattr(cls, "_mtpswa_patched", False):
        return
    w = window()
    orig_init = cls.__init__

    def __init__(self, *args, **kwargs):
        prefix = kwargs.get("prefix", "")
        if is_drafter(prefix) and kwargs.get("per_layer_sliding_window") is None:
            kwargs["per_layer_sliding_window"] = w
            logger.info("vllm_mtpswa: %s gets a %d-token sliding window (target layers unchanged)", prefix, w)
        orig_init(self, *args, **kwargs)

    __init__.__wrapped__ = orig_init
    cls.__init__ = __init__
    cls._mtpswa_patched = True


class _PostImport(importlib.abc.MetaPathFinder):
    # Re-entrancy guard (see vllm_bagemv): several plugins may hook modules at once.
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
                        logger.exception("vllm_mtpswa: patch failed; plugin inactive")

                spec.loader.exec_module = exec_and_patch
                return spec
        return None


def register() -> None:
    global _REGISTERED
    if _REGISTERED or not os.environ.get("VLLM_MTP_SWA"):
        return
    _REGISTERED = True
    window()  # fail fast on a bad value
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
    else:
        sys.meta_path.insert(0, _PostImport())
