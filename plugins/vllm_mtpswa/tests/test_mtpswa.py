#!/usr/bin/env python3
"""vllm_mtpswa CPU tests: only the drafter layer gets the window; vLLM's real Attention gets patched.

    CUDA_VISIBLE_DEVICES="" envs/vllm/bin/python plugins/vllm_mtpswa/tests/test_mtpswa.py
"""
from __future__ import annotations

import importlib
import os
import sys
import types

_here = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if not os.path.abspath(p or ".").startswith(os.path.dirname(_here))]
os.environ["VLLM_MTP_SWA"] = "4096"
import vllm_mtpswa as P  # noqa: E402

fails = 0


def check(name, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    fails += not ok


# 1. Name matching: drafter only. Target names as vLLM builds them for Qwen3_5ForConditionalGeneration.
drafter = ["mtp.layers.0.self_attn.attn", "draft_model.mtp.layers.0.self_attn.attn", "mtp.layers.1.self_attn.attn"]
target = [f"language_model.model.layers.{i}.self_attn.attn" for i in (3, 7, 11, 15, 19, 23, 27, 31)] + [
    "visual.blocks.0.attn.attn", "language_model.model.layers.3.self_attn.attn_mtp", "mtp.layers.0.self_attn",
    "mtp.layers.0.mlp", "", "model.mtp_fc.attn"]
check("drafter layers match", all(P.is_drafter(n) for n in drafter))
check("no target / vision / other layer matches", not any(P.is_drafter(n) for n in target),
      str([n for n in target if P.is_drafter(n)]))


# 2. The wrapper injects the window only for the drafter and never overrides an explicit window.
class FakeAttention:
    def __init__(self, *args, per_layer_sliding_window=None, prefix="", **kwargs):
        self.window = per_layer_sliding_window
        self.prefix = prefix


fake = types.SimpleNamespace(Attention=FakeAttention)
P._patch(fake)
a = FakeAttention(16, 256, 0.06, prefix="mtp.layers.0.self_attn.attn")
b = FakeAttention(16, 256, 0.06, prefix="language_model.model.layers.3.self_attn.attn")
c = FakeAttention(16, 256, 0.06, prefix="mtp.layers.0.self_attn.attn", per_layer_sliding_window=1024)
check("drafter gets window 4096", a.window == 4096, f"got {a.window}")
check("target layer unchanged (full attention)", b.window is None, f"got {b.window}")
check("explicit window kept", c.window == 1024, f"got {c.window}")
P._patch(fake)
check("patch is idempotent", FakeAttention.__init__.__wrapped__.__name__ == "__init__"
      and not hasattr(FakeAttention.__init__.__wrapped__, "__wrapped__"))

# 3. Bad window values fail fast.
for bad in ("0", "100"):
    os.environ["VLLM_MTP_SWA"] = bad
    try:
        P.window()
        check(f"rejects VLLM_MTP_SWA={bad}", False)
    except ValueError:
        check(f"rejects VLLM_MTP_SWA={bad}", True)
os.environ["VLLM_MTP_SWA"] = "4096"

# 4. The real vLLM module gets patched through the import hook.
P._REGISTERED = False
P.register()
mod = importlib.import_module(P._TARGET)
check("vLLM Attention patched via import hook", getattr(mod.Attention, "_mtpswa_patched", False))

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)
