"""vLLM general plugin: keep the vision encoder's weights in host RAM (opt-in).

OFF unless VLLM_CPU_VISION=1. With it off, register() returns immediately.

Qwen3.5's vision tower (Qwen3_VisionTransformer) holds 431 MiB of FP8 weights in VRAM but only
runs when a request carries an image. This plugin moves each block's weights (27 blocks of
14.5 MiB, the 38 MiB merger, and any deepstack mergers) into one pinned host blob per block.
Every block's parameters are re-pointed into ONE shared GPU staging buffer the size of the
largest block, at the same offsets and strides they had. A wrapper around each unit's forward
copies that unit's blob into the buffer right before it runs:

    staging[:n].copy_(blob, non_blocking=True)   # same stream, so ordered after the last unit

Net VRAM saving is ~431 - 38 = ~390 MiB, which goes to the KV cache (raise kv-cache-memory-bytes
by the amount logged at startup). Cost: one H2D copy of the encoder per image forward (~431 MB at
~25 GB/s, about 17 ms) plus 431 MiB of pinned host RAM. Small modules (patch embed, pos embed,
norms outside the blocks) stay on the GPU.

v2 (2026-11-30), after v1 returned garbage for images on the GPU ("register register ..."):
  * Refill wraps each unit's `forward` instead of a forward pre-hook, so it also runs if anything
    calls `unit.forward(...)` directly; a counter records refills (logged at the first image).
  * Tensors whose storage is shared by two units, or with any tensor outside the units, are
    left where they are (v1 re-pointed a shared tensor once per unit, so it ended up at the
    last unit's offset and every other unit read garbage).
  * Self-check at load: the tower runs a fixed 8x8-patch probe image before and after the
    offload and the outputs must match. On a mismatch, or if the probe can't run, the offload
    is undone (weights copied back to their own GPU buffers) and the reason is logged. So the
    plugin either saves the VRAM with identical outputs, or does nothing.
  * The logger lives under "vllm." so its lines show in the journal (v1's never printed).

Correctness also rests on: tensors are re-created with their original size, stride and storage
offset (FP8/CUTLASS kernels expect transposed weights), and the encoder runs eagerly (no CUDA
graph for the mm encoder in this config). Anything that reads the weights outside forward()
(sleep mode, weight reload, LoRA on the vision tower) would see whichever unit was copied last;
none of these are used here.

To remove it: unset VLLM_CPU_VISION, or `pip uninstall vllm-cpuvision`.
"""
from __future__ import annotations

import importlib.abc
import logging
import os
import sys

# Under "vllm." so vLLM's log handlers print it (a top-level logger's INFO lines are dropped).
logger = logging.getLogger("vllm.plugins.vllm_cpuvision")
_TARGET = "vllm.v1.worker.gpu_worker"
_ALIGN = 256
_REGISTERED = False


def _align(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


def _unit_tensors(unit):
    """(owner_module, kind, name, tensor) for every param/buffer under `unit`."""
    for mod in unit.modules():
        for name, p in list(mod._parameters.items()):
            if p is not None:
                yield mod, "param", name, p
        for name, b in list(mod._buffers.items()):
            if b is not None:
                yield mod, "buffer", name, b


def _sptr(t) -> int:
    return t.untyped_storage().data_ptr()


def _meta(t) -> tuple:
    """A tensor's layout, captured BEFORE it is re-pointed (a Parameter object is mutated in place
    by `.data =`, so reading its layout afterwards would see the staging alias instead)."""
    return (t.dtype, tuple(t.size()), tuple(t.stride()), t.storage_offset(), t.untyped_storage().nbytes())


def _alias(buf, off: int, meta: tuple):
    """A tensor over `buf` (uint8) at byte offset `off` with the captured dtype/size/stride/offset."""
    import torch

    dtype, size, stride, soff, snbytes = meta
    typed = buf[off:off + snbytes].view(dtype)
    return torch.as_strided(typed, size, stride, typed.storage_offset() + soff)


def _set(mod, kind: str, name: str, new) -> None:
    if kind == "param":
        mod._parameters[name].data = new
    else:
        mod._buffers[name] = new


class Offload:
    """Handle for an applied offload: stats, refill counter, and restore()."""

    def __init__(self):
        self.units = []  # (unit, entries, nbytes, blob, orig_forward)
        self.staging = None
        self.refills = 0
        self.kept_shared = 0
        self.stats = {"units": 0, "moved_bytes": 0, "staging_bytes": 0, "kept_shared_tensors": 0}

    def restore(self) -> None:
        """Give every unit its own device buffer again and remove the forward wrappers."""
        import torch

        for unit, entries, nbytes, blob, orig_forward in self.units:
            own = torch.empty(nbytes, dtype=torch.uint8, device=self.staging.device)
            own.copy_(blob)
            for mod, kind, name, meta, off in entries:
                _set(mod, kind, name, _alias(own, off, meta))
            unit.forward = orig_forward
            unit._cpuvision_blob = None
            unit._cpuvision_own = own
        self.units = []
        self.staging = None


def offload_units(units, device, pin: bool = True, exclude_ptrs: set | None = None) -> Offload:
    """Move each unit's tensors to a host blob, alias them into one shared staging buffer on
    `device`, and wrap each unit's forward to refill the buffer first. Tensors whose storage is
    shared between units, or listed in `exclude_ptrs` (used outside the units), stay put."""
    import torch

    exclude_ptrs = set(exclude_ptrs or ())
    owners: dict[int, set] = {}
    per_unit = []
    for i, unit in enumerate(units):
        entries = [e for e in _unit_tensors(unit) if e[3].device == device]
        per_unit.append(entries)
        for e in entries:
            owners.setdefault(_sptr(e[3]), set()).add(i)
    shared = {p for p, us in owners.items() if len(us) > 1} | exclude_ptrs

    h = Offload()
    plans = []
    for unit, entries in zip(units, per_unit):
        keep = [e for e in entries if _sptr(e[3]) not in shared]
        h.kept_shared += len(entries) - len(keep)
        storages: dict[int, tuple[int, object]] = {}  # data_ptr -> (offset, storage)
        off = 0
        planned = []
        for mod, kind, name, t in keep:
            st = t.untyped_storage()
            key = st.data_ptr()
            if key not in storages:
                storages[key] = (off, st)
                off = _align(off + st.nbytes())
            planned.append((mod, kind, name, _meta(t), storages[key][0]))
        plans.append((unit, planned, storages, off))

    staging_bytes = max((p[3] for p in plans), default=0)
    h.stats["kept_shared_tensors"] = h.kept_shared
    if staging_bytes == 0:
        return h
    staging = torch.empty(staging_bytes, dtype=torch.uint8, device=device)
    h.staging = staging
    moved = 0
    for unit, planned, storages, nbytes in plans:
        if nbytes == 0:
            continue
        blob = torch.empty(nbytes, dtype=torch.uint8, pin_memory=pin and device.type == "cuda")
        for off, st in storages.values():
            src = torch.empty(0, dtype=torch.uint8, device=device).set_(st)
            blob[off:off + st.nbytes()].copy_(src)
        for mod, kind, name, meta, off in planned:
            _set(mod, kind, name, _alias(staging, off, meta))
        moved += nbytes
        orig_forward = unit.forward

        def forward(*args, _blob=blob, _n=nbytes, _orig=orig_forward, **kwargs):
            staging[:_n].copy_(_blob, non_blocking=True)
            h.refills += 1
            return _orig(*args, **kwargs)

        forward._cpuvision = True
        unit.forward = forward
        unit._cpuvision_blob = blob  # keep the host copy alive with the module
        h.units.append((unit, planned, nbytes, blob, orig_forward))
    h.stats.update(units=len(h.units), moved_bytes=moved, staging_bytes=staging_bytes)
    return h


def _mem(device) -> int:
    import torch

    return torch.cuda.memory_allocated(device) if device.type == "cuda" else 0


def _sync(device) -> None:
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _probe(vt):
    """Run the tower on a fixed 8x8-patch image; returns the output (a fresh tensor)."""
    import torch

    w = vt.patch_embed.proj.weight
    in_dim = 1
    for s in w.shape[1:]:
        in_dim *= s
    m = getattr(vt, "spatial_merge_size", 2)
    side = 4 * m
    g = torch.Generator(device="cpu").manual_seed(1234)
    x = torch.randn(side * side, in_dim, generator=g).to(device=w.device, dtype=vt.dtype)
    with torch.inference_mode():
        out = vt(x, grid_thw=[[1, side, side]])
        _sync(w.device)
        return out.clone()


def offload_vision(model) -> None:
    import torch

    towers = [m for m in model.modules() if type(m).__name__ == "Qwen3_VisionTransformer"]
    if not towers:
        logger.warning("vllm_cpuvision: no Qwen3_VisionTransformer found; nothing offloaded")
        return
    verify = os.environ.get("VLLM_CPU_VISION_VERIFY", "1") != "0"
    for vt in towers:
        units = list(getattr(vt, "blocks", []))
        units += [m for m in (getattr(vt, "merger", None),) if m is not None]
        units += list(getattr(vt, "deepstack_merger_list", []) or [])
        params = [p for u in units for p in u.parameters()]
        if not params:
            continue
        device = params[0].device
        # Storages used by anything outside the units (rest of the tower, the LLM) stay put.
        unit_ids = {id(m) for u in units for m in u.modules()}
        outside = {_sptr(t) for m in model.modules() if id(m) not in unit_ids
                   for t in list(m._parameters.values()) + list(m._buffers.values())
                   if t is not None and t.device == device}
        ref = None
        if verify:
            try:
                ref = _probe(vt)
            except Exception:
                logger.exception("vllm_cpuvision: can't run the self-check probe; vision stays on the GPU")
                return
        before = _mem(device)
        h = offload_units(units, device, exclude_ptrs=outside)
        if verify and h.units:
            try:
                out1 = _probe(vt)
                out2 = _probe(vt)  # second pass: every unit must refill again
                err = max((out1.float() - ref.float()).abs().max().item(),
                          (out2.float() - ref.float()).abs().max().item())
                scale = ref.float().abs().max().item() or 1.0
                ok = err <= 1e-3 * scale
            except Exception:
                logger.exception("vllm_cpuvision: self-check probe failed after offload")
                ok, err = False, float("nan")
            if not ok:
                n_ref = h.refills
                h.restore()
                after = _probe(vt)
                back = torch.equal(after, ref)
                logger.error("vllm_cpuvision: SELF-CHECK FAILED (max|diff| %.3e, %d refills during probe); "
                             "offload undone, vision weights back on the GPU (restored output identical: %s)",
                             err, n_ref, back)
                continue
            logger.info("vllm_cpuvision: self-check passed (max|diff| %.1e over 2 probes, %d refills)",
                        err, h.refills)
        _sync(device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        freed = before - _mem(device)
        vt._cpuvision = h
        first = {"logged": False}
        if h.units:
            u0 = h.units[0][0]
            f0 = u0.forward

            def first_image(*args, _f=f0, **kwargs):
                if not first["logged"]:
                    first["logged"] = True
                    logger.info("vllm_cpuvision: first vision forward after startup (refills so far: %d)",
                                h.refills)
                return _f(*args, **kwargs)

            first_image._cpuvision = True
            u0.forward = first_image
        logger.info(
            "vllm_cpuvision: %d vision units -> host RAM (%.0f MiB pinned); GPU staging %.1f MiB; "
            "%d shared tensors kept on GPU; net VRAM freed %.0f MiB (add it to kv-cache-memory-bytes)",
            h.stats["units"], h.stats["moved_bytes"] / 2**20, h.stats["staging_bytes"] / 2**20,
            h.stats["kept_shared_tensors"], freed / 2**20,
        )


def _patch(mod) -> None:
    worker_cls = getattr(mod, "Worker", None)
    if worker_cls is None or getattr(worker_cls, "_cpuvision_patched", False):
        if worker_cls is None:
            logger.warning("vllm_cpuvision: gpu_worker.Worker not found; plugin inactive")
        return
    orig = worker_cls.load_model

    def load_model(self, *args, **kwargs):
        out = orig(self, *args, **kwargs)
        try:
            runner = self.model_runner
            model = runner.get_model() if hasattr(runner, "get_model") else runner.model
            offload_vision(model)
        except Exception:
            logger.exception("vllm_cpuvision: offload failed; vision stays on the GPU")
        return out

    worker_cls.load_model = load_model
    worker_cls._cpuvision_patched = True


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
                        logger.exception("vllm_cpuvision: patch failed; plugin inactive")

                spec.loader.exec_module = exec_and_patch
                return spec
        return None


def register() -> None:
    global _REGISTERED
    if _REGISTERED or os.environ.get("VLLM_CPU_VISION", "0") != "1":
        return
    _REGISTERED = True
    if _TARGET in sys.modules:
        _patch(sys.modules[_TARGET])
    else:
        sys.meta_path.insert(0, _PostImport())
