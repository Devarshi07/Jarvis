"""vLLM general plugin: a trimmed-vocabulary lm_head for the Qwen3.5 MTP drafter (opt-in).

OFF unless VLLM_DRAFTHEAD_VOCAB=<json from build_vocab.py> is set.

Why (profile 2026-11-30): the MTP drafter shares the target's lm_head (248,320 x 4096, INT4 g32,
0.53 GiB) and runs it on every draft pass: 1.37 ms of a ~14 ms decode step at k=1 (two passes
at k=2), at 93% of peak bandwidth, so the only way to make it cheaper is to read less. The
drafter only needs its best guess; the target verifies every drafted token, so answers can't
change. Restricting the draft to the K most frequent tokens (K = 32768 covers 97.5% of the
model's own held-out output tokens) reads ~13% of the bytes. A drafted token outside the set is
impossible, which shows up as a slightly lower acceptance rate, never as a different answer.

How:
  * After `MTPSpeculator.load_draft_model` returns (the drafter already shares the target head),
    build a second `ParallelLMHead` with K rows through vLLM's own quantization path (same
    compressed-tensors INT4 g32 scheme, same Marlin repack), filled with the kept rows read
    straight from the checkpoint (numpy memmap: only those rows are paged in).
  * Self-check before use: on random hidden states the trimmed head's logits must match the
    full head's logits on the kept columns. On any mismatch the plugin logs it and leaves the
    drafter on the full head.
  * Patch the drafter instance's `compute_logits` (small head, then scatter into a full-width
    -inf row, so token ids, greedy argmax and probabilistic drafting stay exact) and
    `get_top_tokens` (argmax over the small head, mapped back to token ids).

Cost: K x 4096 / 2 bytes + scales of VRAM (72 MiB at K = 32768), taken before the KV cache.

To remove it: unset VLLM_DRAFTHEAD_VOCAB, or `pip uninstall vllm-drafthead`.
"""
from __future__ import annotations

import importlib.abc
import json
import logging
import os
import struct
import sys
from pathlib import Path

# Under "vllm." so vLLM's log handlers print it (a top-level logger's INFO lines are dropped).
logger = logging.getLogger("vllm.plugins.vllm_drafthead")
_TARGET = "vllm.v1.worker.gpu.spec_decode.mtp.speculator"
_REGISTERED = False
_HEAD_KEYS = ("weight_packed", "weight_scale")
_NP_DTYPES = {"I32": "<i4", "BF16": "<u2", "F16": "<f2", "F32": "<f4", "I64": "<i8", "U8": "u1"}


def load_vocab(path: str) -> dict:
    v = json.loads(Path(path).read_text())
    ids = v["ids"]
    if len(ids) != v["k"] or ids != sorted(set(ids)) or v["k"] % 64:
        raise ValueError(f"{path}: ids must be {v['k']} sorted unique ids, K a multiple of 64")
    return v


def read_rows(model_dir: str, tensor: str, ids):
    """Rows `ids` of a 2-D checkpoint tensor, read through a memmap (only those rows are paged in)."""
    import numpy as np
    import torch

    d = Path(model_dir)
    index = json.loads((d / "model.safetensors.index.json").read_text())["weight_map"]
    f = d / index[tensor]
    with open(f, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        meta = json.loads(fh.read(n))[tensor]
    dt = meta["dtype"]
    if dt not in _NP_DTYPES:
        raise ValueError(f"{tensor}: unsupported dtype {dt}")
    start, end = meta["data_offsets"]
    mm = np.memmap(f, dtype=_NP_DTYPES[dt], mode="r", offset=8 + n + start, shape=tuple(meta["shape"]))
    rows = np.ascontiguousarray(mm[np.asarray(ids, dtype=np.int64)])
    t = torch.from_numpy(rows)
    return t.view(torch.bfloat16) if dt == "BF16" else t


def scatter_full(small, ids_t, vocab: int):
    """[M, K] logits over the kept ids -> [M, vocab] with -inf elsewhere (exact token ids)."""
    full = small.new_full((small.shape[0], vocab), float("-inf"))
    full.index_copy_(1, ids_t, small)
    return full


def build_head(target_head, model_dir: str, ids, device, dtype):
    """A ParallelLMHead over `ids` with the target head's quantization, loaded from the checkpoint."""
    import torch
    from vllm.model_executor.layers.logits_processor import LogitsProcessor
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead

    qm = getattr(target_head, "quant_method", None)
    qcfg = getattr(qm, "quantization_config", None)
    if qcfg is None:
        raise RuntimeError(f"target lm_head quant method {type(qm).__name__} has no quantization_config")
    K = len(ids)
    H = target_head.embedding_dim
    with torch.device(device):
        head = ParallelLMHead(K, H, params_dtype=dtype, quant_config=qcfg, prefix="lm_head")
    params = dict(head.named_parameters())
    want = {"weight_packed", "weight_scale", "weight_shape"}
    if not want <= set(params):
        raise RuntimeError(f"unexpected lm_head params {sorted(params)} (expected INT4 group scheme)")
    for key in _HEAD_KEYS:
        rows = read_rows(model_dir, f"lm_head.{key}", ids)
        p = params[key]
        p.weight_loader(p, rows.to(p.dtype))
    shape = params["weight_shape"]
    shape.weight_loader(shape, torch.tensor([K, H], dtype=shape.dtype))
    head.quant_method.process_weights_after_loading(head)
    return head, LogitsProcessor(K)


def self_check(target_head, target_lp, head, lp, ids_t, H, device, dtype, tol: float = 2e-2) -> float:
    """Max |small - full[:, ids]| / max|full| on random hidden states; raises above `tol`."""
    import torch

    g = torch.Generator(device=device).manual_seed(0)
    x = torch.randn(4, H, generator=g, device=device, dtype=dtype)
    full = target_lp(target_head, x).float()
    small = lp(head, x).float()
    err = ((small - full[:, ids_t]).abs().max() / full.abs().max()).item()
    if not err < tol:
        raise RuntimeError(f"trimmed head disagrees with the full head (rel err {err:.3e})")
    if not torch.equal(small.argmax(-1), full[:, ids_t].argmax(-1)):
        logger.warning("vllm_drafthead: argmax differs on a random probe (rel err %.2e); near-ties", err)
    return err


def install(draft_model, vllm_config, vocab_path: str) -> bool:
    import torch

    v = load_vocab(vocab_path)
    ids = v["ids"]
    target_head = draft_model.lm_head
    target_lp = draft_model.logits_processor
    vocab = target_lp.org_vocab_size
    if max(ids) >= vocab:
        raise ValueError(f"vocab file has id {max(ids)} >= model vocab {vocab}")
    p0 = next(target_head.parameters())
    device = p0.device
    dtype = vllm_config.model_config.dtype
    spec = vllm_config.speculative_config
    model_dir = (spec.draft_model_config.model if spec is not None and spec.draft_model_config is not None
                 else vllm_config.model_config.model)
    before = torch.cuda.memory_allocated(device) if device.type == "cuda" else 0
    head, lp = build_head(target_head, model_dir, ids, device, dtype)
    ids_t = torch.tensor(ids, dtype=torch.long, device=device)
    err = self_check(target_head, target_lp, head, lp, ids_t, target_head.embedding_dim, device, dtype)
    used = (torch.cuda.memory_allocated(device) - before) if device.type == "cuda" else 0

    draft_model._drafthead = head
    draft_model._drafthead_lp = lp
    draft_model._drafthead_ids = ids_t

    def compute_logits(hidden_states, spec_step_idx: int = 0):
        return scatter_full(lp(head, hidden_states), ids_t, vocab)

    def get_top_tokens(hidden_states, spec_step_idx: int = 0):
        return ids_t[lp.get_top_tokens(head, hidden_states)]

    draft_model.compute_logits = compute_logits
    draft_model.get_top_tokens = get_top_tokens
    logger.info("vllm_drafthead: MTP drafter uses a %d-token lm_head (%.1f%% held-out coverage, "
                "%.0f MiB VRAM, self-check rel err %.1e) from %s", len(ids),
                100 * v.get("coverage_heldout", float("nan")), used / 2**20, err, vocab_path)
    return True


def _patch(mod) -> None:
    cls = getattr(mod, "MTPSpeculator", None)
    if cls is None:
        logger.warning("vllm_drafthead: MTPSpeculator not found; plugin inactive")
        return
    if getattr(cls, "_drafthead_patched", False):
        return
    orig = cls.load_draft_model
    vocab_path = os.environ["VLLM_DRAFTHEAD_VOCAB"]

    def load_draft_model(self, *args, **kwargs):
        draft_model = orig(self, *args, **kwargs)
        try:
            install(draft_model, self.vllm_config, vocab_path)
        except Exception:
            logger.exception("vllm_drafthead: install failed; drafter keeps the full lm_head")
        return draft_model

    cls.load_draft_model = load_draft_model
    cls._drafthead_patched = True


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
                        logger.exception("vllm_drafthead: patch failed; plugin inactive")

                spec.loader.exec_module = exec_and_patch
                return spec
        return None


def register() -> None:
    global _REGISTERED
    if _REGISTERED or not os.environ.get("VLLM_DRAFTHEAD_VOCAB"):
        return
    _REGISTERED = True
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
    else:
        sys.meta_path.insert(0, _PostImport())
