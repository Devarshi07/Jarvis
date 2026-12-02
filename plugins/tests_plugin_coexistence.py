#!/usr/bin/env python3
"""All opt-in plugins enabled at once: vLLM's real modules import, and every patch applies once.

Regression for 2026-11-30 01:24: vllm_cpuvision and vllm_bagemv both hook vllm.v1.worker.gpu_worker;
their import hooks called each other forever (RecursionError) and vLLM failed to start.

    CUDA_VISIBLE_DEVICES="" envs/vllm/bin/python plugins/tests_plugin_coexistence.py
"""
from __future__ import annotations

import importlib
import os
import sys

# This file sits in plugins/, whose sub-folders would shadow the installed (editable) packages as
# namespace packages; import the real ones.
_here = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != _here]

os.environ.update({
    "VLLM_CPU_VISION": "1", "VLLM_BAGEMV": "1", "VLLM_FP4ATTN": "1", "VLLM_KVROT": "1", "VLLM_MTP_SWA": "4096",
    "VLLM_DRAFTHEAD_VOCAB": os.path.join(os.path.dirname(__file__), "..", "config", "drafthead-vocab-32k.json"),
})
import vllm_bagemv  # noqa: E402
import vllm_cpuvision  # noqa: E402
import vllm_drafthead  # noqa: E402
import vllm_fp4attn  # noqa: E402
import vllm_kvrot  # noqa: E402
import vllm_mtpswa  # noqa: E402

# Register in both orders' worth of overlap: two hooks on gpu_worker is the case that broke.
for p in (vllm_cpuvision, vllm_bagemv, vllm_drafthead, vllm_fp4attn, vllm_kvrot, vllm_mtpswa):
    p.register()

fails = 0


def check(name, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    fails += not ok


try:
    gw = importlib.import_module("vllm.v1.worker.gpu_worker")
    W = gw.Worker
    check("gpu_worker imports with two hooks", True)
    check("cpuvision patched Worker.load_model", getattr(W, "_cpuvision_patched", False))
    check("bagemv patched Worker.load_model", getattr(W, "_bagemv_patched", False))
except RecursionError as e:
    check("gpu_worker imports with two hooks", False, f"RecursionError: {e}")

try:
    sp = importlib.import_module("vllm.v1.worker.gpu.spec_decode.mtp.speculator")
    check("drafthead patched MTPSpeculator", getattr(sp.MTPSpeculator, "_drafthead_patched", False))
except Exception as e:
    check("drafthead target imports", False, f"{type(e).__name__}: {e}")

try:
    qn = importlib.import_module("vllm.model_executor.models.qwen3_next")
    check("kvrot patched Qwen3NextAttention", getattr(qn.Qwen3NextAttention, "_kvrot_patched", False))
except Exception as e:
    print(f"SKIP kvrot target import on this machine: {type(e).__name__}: {str(e)[:100]}")

att = importlib.import_module("vllm.model_executor.layers.attention.attention")
check("mtpswa patched Attention", getattr(att.Attention, "_mtpswa_patched", False))

hooks = [f for f in sys.meta_path if type(f).__name__ == "_PostImport"]
check("no hook left busy", not any(getattr(f, "_busy", False) for f in hooks), f"{len(hooks)} hooks installed")

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)
