"""Inkling2 vision encoder with its weights in pinned host RAM.

The ViT (23 layers, width 1024) plus the 2x2 merge projector is 607 MiB of bf16 weights. Kept in
VRAM it would cost ~60K tokens of the 4-bit KV pool, so every large linear keeps its weight in
pinned host RAM instead. At run time each linear copies its weight to VRAM in column blocks of at
most `STAGE_BYTES` (a temporary buffer, freed after the call) and runs vLLM's own sm_120 linear
(`linear_k_groups`, fp32 accumulation in ordered 1024-wide K groups) on each block. Output columns
are independent, so the result is the same as the unsplit linear.

An image runs the encoder once (prefill), so the copies cost ~25 ms per 1280x1280 image at the
PCIe 5.0 x8 rate; decode never touches these weights. Small tensors (norms, biases, embeddings,
layer scales: ~6 MiB) stay in VRAM. Rows are processed in blocks of `ROW_BLOCK` so the encoder's
peak activation memory (which vLLM's profile run subtracts from the KV pool) stays small.

The weights come from `vision.safetensors` in the model folder (the `model.visual.*` tensors of
the NVFP4 checkpoint, unchanged). Enable with images allowed in `--limit-mm-per-prompt`.
"""

import os

import torch
import torch.nn.functional as F
from torch import nn

STAGE_BYTES = int(os.environ.get("VLLM_INKGGUF_VIS_STAGE_MB", "8")) << 20
ROW_BLOCK = int(os.environ.get("VLLM_INKGGUF_VIS_ROWS", "512"))  # 1280px image: 83 MiB peak (2048: 142 MiB)
MIN_HOST_BYTES = 1 << 20  # linears at least this large keep their weight in host RAM


def _staged_linear(self, x: torch.Tensor) -> torch.Tensor:
    from vllm.models.inkling2.nvidia.ops.linear import linear_k_groups

    host = self._inkgguf_host  # pinned [N, K] bf16
    n, k = host.shape
    x = x.contiguous()
    out = torch.empty((x.shape[0], n), dtype=x.dtype, device=x.device)
    cols = max(64, (STAGE_BYTES // (k * host.element_size())) // 64 * 64)
    for c0 in range(0, n, cols):
        c1 = min(n, c0 + cols)
        w = host[c0:c1].to(x.device, non_blocking=True)
        for r0 in range(0, x.shape[0], ROW_BLOCK):
            r1 = min(x.shape[0], r0 + ROW_BLOCK)
            y = linear_k_groups(x[r0:r1], w)  # fp32
            if self.bias is not None:
                y = y + self.bias[c0:c1].float()
            out[r0:r1, c0:c1] = y.to(x.dtype)
        del w
    return out


def _mlp_forward(self, hidden: torch.Tensor) -> torch.Tensor:
    # same as Inkling2VisionMLP.forward, in row blocks (the 4096-wide intermediate stays small)
    if hidden.shape[0] <= ROW_BLOCK:
        return self.c_proj(F.gelu(self.c_fc(hidden)))
    out = torch.empty_like(hidden)
    for r0 in range(0, hidden.shape[0], ROW_BLOCK):
        r1 = min(hidden.shape[0], r0 + ROW_BLOCK)
        out[r0:r1] = self.c_proj(F.gelu(self.c_fc(hidden[r0:r1])))
    return out


def offload(visual: nn.Module) -> int:
    """Move the large linear weights of `visual` (not loaded yet) to pinned host RAM. Returns
    the bytes moved."""
    moved = 0
    for mod in visual.modules():
        if not isinstance(mod, nn.Linear):
            continue
        w = mod.weight
        nbytes = w.numel() * w.element_size()
        if nbytes < MIN_HOST_BYTES:
            continue
        host = torch.empty(w.shape, dtype=w.dtype, device="cpu", pin_memory=True)
        w.data = host  # the checkpoint loader copies into it
        mod._inkgguf_host = host
        mod.forward = _staged_linear.__get__(mod)
        moved += nbytes
    from vllm.models.inkling2.nvidia.vision import Inkling2VisionMLP

    for mod in visual.modules():
        if isinstance(mod, Inkling2VisionMLP):
            mod.forward = _mlp_forward.__get__(mod)
    torch.cuda.empty_cache()
    return moved
