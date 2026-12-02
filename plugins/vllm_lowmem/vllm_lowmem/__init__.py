"""vLLM general plugin: memory patches for serving Qwen3.5 on an 8 GB GPU.

vLLM loads every `vllm.general_plugins` entry point in each process (API server
and engine core), so `register()` runs before any model is built.

Patches:
  mtp_meta_vocab  Qwen3.5's MTP drafter builds its own `embed_tokens` and
                  `lm_head` on the GPU, loads them, and then vLLM replaces both
                  with the target model's layers (eagle/utils.py
                  maybe_share_target_embed / share_target_lm_head always share,
                  because Qwen3_5MTP declares no `has_own_*` flags). For a 248K
                  vocab that transient copy is 1.19 GiB (4B, tied) or ~3.8 GiB
                  (9B, untied): an OOM on this card. We build those two layers on
                  the `meta` device instead, so they cost no memory before the
                  share replaces them.

  cpu_embed       Qwen3.5's input embedding table (248,320 x hidden, BF16) lives in pinned
                  host RAM instead of VRAM (1.9 GiB for the 9B). The parameter becomes a CUDA
                  view of that memory via Unified Virtual Addressing (the mechanism behind
                  vLLM's --cpu-offload-gb), so the lookup kernel reads only the rows it
                  needs over PCIe (a few KB per decode step), with no host sync and no change
                  to CUDA graphs. The MTP drafter shares the same module, so it is covered.
                  The table is built on the CPU from the start, so it never touches the GPU.
                  Disable with VLLM_LOWMEM_CPU_EMBED=0.

Set VLLM_LOWMEM_DISABLE=1 to turn every patch off.
"""
from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger("vllm_lowmem")
_REGISTERED = False


def _meta_factory(cls):
    """Return a callable that builds `cls` with its parameters on the meta device.

    quant_config is dropped: the placeholder is always replaced by the target's layer, and a
    quantized placeholder would make vLLM post-process (e.g. repack FP8 for Marlin) tensors
    that only exist on the meta device."""

    def build(*args, **kwargs):
        kwargs.pop("quant_config", None)
        with torch.device("meta"):
            return cls(*args, **kwargs)

    build.__name__ = f"Meta{cls.__name__}"
    return build


def _patch_mtp_meta_vocab() -> None:
    from vllm.models.qwen3_5.nvidia import mtp
    from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

    # The patch is only safe while vLLM unconditionally shares both layers.
    for flag in ("has_own_embed_tokens", "has_own_lm_head"):
        if getattr(mtp.Qwen3_5MTP, flag, False):
            logger.warning("vllm_lowmem: Qwen3_5MTP sets %s; skipping mtp_meta_vocab", flag)
            return
    if not hasattr(eagle_utils, "maybe_share_target_embed") or not hasattr(
        eagle_utils, "share_target_lm_head"
    ):
        logger.warning("vllm_lowmem: eagle sharing helpers not found; skipping mtp_meta_vocab")
        return

    mtp.VocabParallelEmbedding = _meta_factory(mtp.VocabParallelEmbedding)
    mtp.ParallelLMHead = _meta_factory(mtp.ParallelLMHead)

    # Don't load the checkpoint's lm_head / embed_tokens tensors into the placeholders
    # (a quantized lm_head brings weight_scale etc. the placeholder doesn't have); report
    # the placeholder params as loaded so vLLM's completeness check passes.
    def _is_shared(name: str) -> bool:
        return "lm_head" in name or "embed_tokens" in name

    orig_unused = mtp.Qwen3_5MTP.is_unused_checkpoint_weight
    mtp.Qwen3_5MTP.is_unused_checkpoint_weight = (
        lambda self, name: orig_unused(self, name) or _is_shared(name))
    orig_load = mtp.Qwen3_5MTP.load_weights

    def load_weights(self, weights):
        loaded = set(orig_load(self, weights))
        return loaded | {n for n, _ in self.named_parameters() if _is_shared(n)}

    mtp.Qwen3_5MTP.load_weights = load_weights
    logger.info("vllm_lowmem: Qwen3.5 MTP embed_tokens/lm_head built on meta (shared from target)")


def _cpu_factory(cls):
    """Return a callable that builds `cls` with its parameters on the CPU."""

    def build(*args, **kwargs):
        with torch.device("cpu"):
            return cls(*args, **kwargs)

    build.__name__ = f"Cpu{cls.__name__}"
    return build


def _to_uva(param: torch.nn.Parameter, owner: torch.nn.Module) -> int:
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    if getattr(param, "_vllm_is_uva_offloaded", False) or param.device.type != "cpu":
        return 0
    pinned = torch.empty_like(param.data, device="cpu", pin_memory=True).copy_(param.data)
    owner._lowmem_pinned_weight = pinned  # keep the host buffer alive with the module
    param.data = get_accelerator_view_from_cpu_tensor(pinned)
    param._vllm_is_uva_offloaded = True
    return pinned.numel() * pinned.element_size()


def _patch_cpu_embed() -> None:
    from vllm.models.qwen3_5.nvidia import model as q35

    q35.VocabParallelEmbedding = _cpu_factory(q35.VocabParallelEmbedding)
    orig_load = q35.Qwen3_5Model.load_weights

    def load_weights(self, weights):
        loaded = orig_load(self, weights)
        param = self.embed_tokens.weight
        if getattr(self.config, "tie_word_embeddings", False):
            # Tied models (0.8B/2B/4B) also use this table as the lm_head on every token;
            # reading it over PCIe would be far too slow, so keep it in VRAM.
            if param.device.type == "cpu":
                param.data = param.data.to(torch.accelerator.current_accelerator())
            return loaded
        nbytes = _to_uva(param, self.embed_tokens)
        if nbytes:
            logger.info("vllm_lowmem: embed_tokens (%.2f GiB) served from pinned host RAM via UVA",
                        nbytes / 2**30)
        return loaded

    q35.Qwen3_5Model.load_weights = load_weights
    logger.info("vllm_lowmem: Qwen3.5 embed_tokens will live in host RAM")


def register() -> None:
    global _REGISTERED
    if _REGISTERED or os.environ.get("VLLM_LOWMEM_DISABLE") == "1":
        return
    _REGISTERED = True
    patches = [("mtp_meta_vocab", _patch_mtp_meta_vocab)]
    if os.environ.get("VLLM_LOWMEM_CPU_EMBED", "1") != "0":
        patches.append(("cpu_embed", _patch_cpu_embed))
    for name, fn in patches:
        try:
            fn()
        except Exception:  # never take the server down because a patch target moved
            logger.exception("vllm_lowmem: %s patch failed; continuing without it", name)
