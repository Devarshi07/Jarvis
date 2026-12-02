"""Patch vLLM's Inkling2 (nvidia) model to run on GGUF-quantized weights.

Enabled by `VLLM_INKGGUF=/path/to/model.gguf` (set by scripts/serve-inkgguf.sh).

What changes (everything else is vLLM's own Inkling2 code and kernels):
- routed experts: GGUF blocks (IQ1_S / IQ2_XXS / IQ2_XS gate_up, Q2_0 down, per-expert
  scales) through `kernels.gguf_moe`, instead of NVFP4 / MXFP8 TRT-LLM / Humming GEMMs;
- attention q/r/gate/k/v and output projections: GGUF Q4_K through `kernels.gguf_linear`
  (the bf16 `qkvr` / `wo_ud` weights are never kept);
- lm_head: GGUF IQ4_XS (fp32 logits); softcap and vocab trimming stay vLLM's;
- token embedding: the checkpoint's exact bf16 table in pinned host RAM, read by the GPU
  through UVA (0 VRAM), like the original project's vllm_lowmem plugin;
- every small tensor (norms, router, controllers, convs, queries, attn sinks) is the
  original bf16/fp32 from the slim safetensors checkpoint.
"""

from __future__ import annotations

import logging
import os
import re
import time
from collections import Counter

import torch
from torch import nn

logger = logging.getLogger("vllm.plugins.inkgguf")

_INSTALLED = False


def _gguf_path() -> str:
    return os.environ["VLLM_INKGGUF"]


# --------------------------------------------------------------------------- routing stats
# VLLM_INKGGUF_STATS=<file.pt>: count routed (token, expert) pairs per layer (loop layers
# count every pass). Run with enforce_eager; the counts are saved every 2000 calls.
_STATS_PATH = os.environ.get("VLLM_INKGGUF_STATS", "")
_STATS: dict = {}
_STATS_CALLS = [0]


_TRACE_PATH = os.environ.get("VLLM_INKGGUF_TRACE", "")
_TRACE: list = []


def _record_trace(layer: int, ids: torch.Tensor) -> None:
    """VLLM_INKGGUF_TRACE=<file.pt>: raw expert ids of single-token (decode) calls, in order."""
    if ids.shape[0] == 1:
        _TRACE.append((layer, ids[0].tolist()))
        if len(_TRACE) % 4800 == 0:
            torch.save(_TRACE, _TRACE_PATH)


def _record_routing(layer: int, ids: torch.Tensor, num_experts: int) -> None:
    c = _STATS.get(layer)
    if c is None:
        c = _STATS[layer] = torch.zeros(num_experts, dtype=torch.float64, device=ids.device)
    flat = ids.reshape(-1).long()
    c.index_add_(0, flat.clamp(min=0), (flat >= 0).to(torch.float64))  # -1: padding
    _STATS_CALLS[0] += 1
    if _STATS_CALLS[0] % 2000 == 0:
        torch.save({k: v.cpu() for k, v in _STATS.items()}, _STATS_PATH)


# --------------------------------------------------------------------------- experts
class GGUFExperts:
    """Drop-in for `HummingExperts.__call__` (the non-SM100/120 expert path).

    `segs` are (w13, w2, lo, hi) weight segments holding experts [lo, hi): one segment
    normally, or a VRAM segment of hot experts plus a host-RAM segment of cold ones (the
    router rows are permuted at load time so each segment is a contiguous id range)."""

    def __init__(self, w13, w2, layer: int = -1, segs=None) -> None:
        self.segs = segs or [(w13, w2, 0, w13.num_experts)]
        self.w13, self.w2 = self.segs[0][0], self.segs[0][1]
        self.num_experts = sum(hi - lo for _, _, lo, hi in self.segs)
        self.n13, self.n2 = self.w13.n, self.w2.n
        self.inter = self.w2.k
        self.layer = layer
        self.caches: dict = {}  # segment index -> ecache.ExpertCache (host segments)

    def __call__(self, x, ids, weights, src2dst, num_global_experts, gate_cap, up_cap):
        from .situ import situ

        if _STATS_PATH:
            _record_routing(self.layer, ids, self.num_experts)
        if _TRACE_PATH:
            _record_trace(self.layer, ids)
        tokens, topk = ids.shape
        rows = tokens * topk
        if rows <= 32:  # decode: int8 dot products, one weight read per routed row
            from .dp4a import gemv_q8, quantize_q8

            from . import ecache, fetch

            flat = ids.view(-1)
            gate_up = torch.empty((rows, self.n13), dtype=torch.bfloat16, device=x.device)
            xq = x  # quantized inside the GEMV
            caches = [(si, c) for si, c in self.caches.items() if c.usable(rows)]
            if caches and ecache.OVERLAP:
                return self._decode_overlapped(x, flat, rows, topk, weights, src2dst, gate_cap, up_cap)
            plan = []  # per segment: (w13, w2, ids, erange)
            for si, (w13, w2, lo, hi) in enumerate(self.segs):
                cache = self.caches.get(si)
                if cache is not None and cache.usable(rows):
                    c13, c2, slots = cache.lookup(flat, rows)
                    plan.append((c13, c2, slots, (0, 1 << 30)))
                elif w13.on_host and fetch.usable(rows):
                    (s13, s2), slots = fetch.fetch((w13, w2), flat, rows, lo, hi)
                    plan.append((s13, s2, slots, (0, 1 << 30)))
                else:
                    plan.append((w13, w2, flat, (lo, hi)))
            for w13, _, sid, er in plan:
                gemv_q8(xq, w13, gate_up, rows=rows, ids=sid, topk=topk, gather=True, erange=er)
            act = situ(gate_up, weights, src2dst, gate_cap, up_cap)
            del gate_up
            aq = act
            down = torch.empty((rows, self.n2), dtype=torch.bfloat16, device=x.device)
            for _, w2, sid, er in plan:
                gemv_q8(aq, w2, down, rows=rows, ids=sid, topk=1, gather=False, erange=er)
            return down
        return self._prefill(x, ids, weights, src2dst, gate_cap, up_cap, rows, topk)

    def _decode_overlapped(self, x, flat, rows, topk, weights, src2dst, gate_cap, up_cap):
        """Decode with cached host segments: cache misses are copied on a side stream while
        the main stream computes the VRAM segment and the cache hits."""
        from . import ecache
        from .dp4a import gemv_q8
        from .situ import situ

        main = torch.cuda.current_stream()
        side = ecache.side_stream(x.device)
        gate_up = torch.empty((rows, self.n13), dtype=torch.bfloat16, device=x.device)
        down = torch.empty((rows, self.n2), dtype=torch.bfloat16, device=x.device)
        cached = []
        for si, (w13, w2, lo, hi) in enumerate(self.segs):
            c = self.caches.get(si)
            if c is not None:
                c.assign(flat, rows)
                cached.append(c)
        start = torch.cuda.Event()
        start.record(main)
        side.wait_event(start)
        e13, e2 = torch.cuda.Event(), torch.cuda.Event()
        with torch.cuda.stream(side):
            for c in cached:
                c.fill(0, rows)
            e13.record(side)
            for c in cached:
                c.fill(1, rows)
            e2.record(side)
        for si, (w13, w2, lo, hi) in enumerate(self.segs):  # VRAM segments and cache hits
            c = self.caches.get(si)
            if c is None:
                gemv_q8(x, w13, gate_up, rows=rows, ids=flat, topk=topk, gather=True, erange=(lo, hi))
            else:
                gemv_q8(x, c.views[0], gate_up, rows=rows, ids=c.slot_hit[:rows], topk=topk, gather=True)
        main.wait_event(e13)
        for c in cached:  # misses, once copied
            gemv_q8(x, c.views[0], gate_up, rows=rows, ids=c.slot_miss[:rows], topk=topk, gather=True)
        act = situ(gate_up, weights, src2dst, gate_cap, up_cap)
        main.wait_event(e2)
        for si, (w13, w2, lo, hi) in enumerate(self.segs):
            c = self.caches.get(si)
            if c is None:
                gemv_q8(act, w2, down, rows=rows, ids=flat, topk=1, gather=False, erange=(lo, hi))
            else:
                gemv_q8(act, c.views[1], down, rows=rows, ids=c.slot_out[:rows], topk=1, gather=False)
        return down

    def _gemm(self, x, which, rows, topk, gather, aligns):
        from .dp4a import grouped_q8, quantize_q8
        from .kernels import gguf_moe

        out = torch.empty((rows, self.n13 if which == 0 else self.n2), dtype=torch.bfloat16, device=x.device)
        xq8 = None
        for seg in self.segs:
            qw, lo, hi = seg[which], seg[2], seg[3]
            impl, bm, bn, nw = PREFILL_CFG[qw.kind]
            moe = aligns(bm)
            if impl == "dp4a" and xq8 is None:
                xq8 = quantize_q8(x)
            # Host-RAM experts: copy STAGE_EXPERTS at a time to VRAM with the copy engine
            # (full PCIe speed) and run the VRAM kernel on the copy; the kernels' own UVA reads
            # of a whole layer reach only ~4.5 GB/s in prefill.
            for wq, glo, ghi in _staged(qw, lo, hi):
                if impl == "dp4a":
                    grouped_q8(xq8, wq, out, m=rows, moe=moe, topk=topk, gather=gather, bm=bm, bn=bn, nw=nw,
                               erange=(glo, ghi))
                else:
                    gguf_moe(x, wq, *moe, rows, topk, gather, bm, out=out, bn=bn, nw=nw, erange=(glo, ghi))
        return out

    def _prefill(self, x, ids, weights, src2dst, gate_cap, up_cap, rows, topk):
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            moe_align_block_size,
        )

        from .situ import situ

        cache = {}

        def aligns(bm):
            if bm not in cache:
                cache[bm] = moe_align_block_size(ids, bm, self.num_experts, ignore_invalid_experts=True)[:3]
            return cache[bm]

        gate_up = self._gemm(x, 0, rows, topk, True, aligns)
        act = situ(gate_up, weights, src2dst, gate_cap, up_cap)
        del gate_up
        return self._gemm(act, 1, rows, 1, False, aligns)


# --------------------------------------------------------------------------- prefill staging
STAGE_EXPERTS = int(os.environ.get("VLLM_INKGGUF_STAGE", "8"))
_STAGE: dict = {"buf": None}


def _stage_bytes(qw, num: int) -> int:
    per = {k: v[: qw.n].numel() * v.element_size() for k, v in qw.host_parts.items()}
    return sum((b * num + 255) // 256 * 256 for b in per.values())


def _alloc_stage(nbytes: int, dev) -> None:
    """One VRAM staging buffer shared by all host-RAM layers (allocated at load time, so the
    KV planner accounts for it)."""
    if _STAGE["buf"] is None or _STAGE["buf"].numel() < nbytes:
        _STAGE["buf"] = torch.empty(nbytes, dtype=torch.uint8, device=dev)


def _staged(qw, lo: int, hi: int):
    """Yield (weights, expert_lo, expert_hi) covering experts [lo, hi): the weights themselves
    for VRAM segments, else VRAM copies of STAGE_EXPERTS host experts at a time.

    Double-buffered: while the caller's kernels compute one group on the current stream, the
    next group is copied into the other half of the buffer on a side stream."""
    from .ecache import side_stream
    from .gguf_tensors import QWeight

    buf = _STAGE["buf"]
    if not qw.on_host or buf is None:
        yield qw, lo, hi
        return
    n = qw.n
    half = buf.numel() // 2
    main = torch.cuda.current_stream()
    side = side_stream(buf.device)
    groups = [(g0, min(g0 + STAGE_EXPERTS, qw.num_experts)) for g0 in range(0, qw.num_experts, STAGE_EXPERTS)]
    start = torch.cuda.Event()
    start.record(main)  # earlier users of the buffer (previous matrix or layer) are on main
    done = [start, start]  # main-stream events: compute on buffer half b finished

    def issue(gi):
        g0, g1 = groups[gi]
        base = (gi % 2) * half
        parts, off = {}, 0
        with torch.cuda.stream(side):
            side.wait_event(done[gi % 2])
            for k, host in qw.host_parts.items():
                src = host[g0 * n:g1 * n]
                nb = src.numel() * src.element_size()
                dst = buf[base + off:base + off + nb].view(src.dtype).view(src.shape)
                dst.copy_(src, non_blocking=True)
                parts[k] = dst
                off += (nb + 255) // 256 * 256
            ev = torch.cuda.Event()
            ev.record(side)
        es = qw.expert_scale[g0:g1] if qw.expert_scale is not None else None
        return ev, QWeight(qw.kind, g1 - g0, n, qw.k, parts, es)

    nxt = issue(0)
    for gi, (g0, g1) in enumerate(groups):
        ev, wq = nxt
        if gi + 1 < len(groups):
            nxt = issue(gi + 1)
        main.wait_event(ev)
        yield wq, lo + g0, lo + g1
        done[gi % 2] = torch.cuda.Event()
        done[gi % 2].record(main)


# (kernel, block_m, block_n, num_warps) for prefill MoE GEMMs, from tests/sweep_prefill.py (128-token chunks)
from .gguf_tensors import T_IQ1_S, T_IQ2_XS, T_IQ2_XXS, T_Q2_0  # noqa: E402

PREFILL_CFG = {
    T_IQ1_S: ("bf16", 16, 32, 2),
    T_IQ2_XXS: ("dp4a", 8, 64, 2),
    T_IQ2_XS: ("bf16", 16, 64, 4),
    T_Q2_0: ("bf16", 16, 128, 4),
}


def _experts_init(self, config, quant_format) -> None:
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    nn.Module.__init__(self)
    self.ep_rank = get_tensor_model_parallel_rank()
    self.ep_size = get_tensor_model_parallel_world_size()
    assert self.ep_size == 1, "inkgguf: TP=1 only"
    self.num_experts = config.n_routed_experts
    self.topk = config.num_experts_per_tok
    self.gate_cap = config.mlp_gate_softcap
    self.up_cap = config.mlp_up_softcap
    self.nvfp4 = False
    hidden, inter = config.hidden_size, config.intermediate_size
    self.hidden_size, self.intermediate_size = hidden, inter
    self.shapes = ((2 * inter, hidden), (hidden, inter))
    self.register_buffer(
        "expert_bounds", torch.tensor([0, self.num_experts], dtype=torch.int32), persistent=False
    )
    self.register_buffer("counts", torch.zeros(self.num_experts, dtype=torch.int32), persistent=False)
    self.register_buffer("ones", torch.ones(self.num_experts, dtype=torch.float32), persistent=False)
    self.sm100 = False
    self.sm120 = False
    self.humming_nvfp4 = False
    self.humming = None


def _experts_pwal(self) -> None:  # GGUF tensors are attached by load_weights
    return


# --------------------------------------------------------------------------- attention
_ATTN_ORIG_INIT = None


def _attn_init(self, *args, **kwargs) -> None:
    _ATTN_ORIG_INIT(self, *args, **kwargs)
    # Drop the bf16 projection weights right away (only one layer's copy is ever live).
    self.qkvr = nn.Module()
    self.wo_ud = nn.Module()
    self._g_qkvr = None  # fused Q4_K [q | r | gate | k | v] rows
    self._g_wo = None
    self._g_sink = None  # bf16 [num_heads, hidden]


def _attn_project(self, x_q, x_k, x_v):
    from .kernels import gguf_linear

    s = self.split_sizes  # [q, r, gate, sinks, k, v, (pad)]
    q_side = s[0] + s[1] + s[2]  # GGUF rows of q, r, gate
    kv = s[4]
    t = x_q.shape[0]
    buf = torch.empty((t, sum(s)), dtype=torch.bfloat16, device=x_q.device)
    col_sink = q_side
    col_k = q_side + s[3]
    g = self._g_qkvr
    small = t <= 4
    if small:  # the decode GEMV quantizes the bf16 activations itself
        qq, qk, qv = x_q, x_k, x_v
    else:
        qq = qk = qv = None
    buf[:, col_sink : col_sink + s[3]].copy_(x_q @ self._g_sink.t())
    if small and x_k is x_q and x_v is x_q:
        # one launch for [q | r | gate | k | v], skipping the sink columns in the output
        from .dp4a import gemv_q8

        gemv_q8(x_q, g, buf, rows=t, row0=0, n=q_side + 2 * kv, out_col0=0, gap=(q_side, s[3]))
        return list(buf.split(s, dim=-1)[:6])
    gguf_linear(x_q, g, buf, row0=0, n=q_side, out_col0=0, xq8=qq)
    if x_k is x_q and x_v is x_q:
        gguf_linear(x_q, g, buf, row0=q_side, n=2 * kv, out_col0=col_k, xq8=qq)
    else:
        gguf_linear(x_k, g, buf, row0=q_side, n=kv, out_col0=col_k, xq8=qk)
        gguf_linear(x_v, g, buf, row0=q_side + kv, n=kv, out_col0=col_k + kv, xq8=qv)
    return list(buf.split(s, dim=-1)[:6])


def _attn_forward(self, positions, x_q, x_k=None, x_v=None, tau=None, out=None, pass_idx=0):
    from .kernels import gguf_linear

    if self.is_local and x_k is None:
        x_k = x_v = x_q
    assert x_k is not None and x_v is not None
    q, r, gate, sinks, k, v = _attn_project(self, x_q, x_k, x_v)
    output = torch.empty(gate.shape, dtype=q.dtype, device=q.device)
    self._attention(
        positions, q, r, gate, sinks, k, v,
        self.k_sconv.dynamic_taps(x_k), self.v_sconv.dynamic_taps(x_v),
        tau, output, pass_idx,
    )
    return gguf_linear(output, self._g_wo, out)


# --------------------------------------------------------------------------- lm head
_HEAD_ORIG = None


def _apply_head(self, lm_head, hidden_states, embedding_bias):
    qw = getattr(lm_head, "_inkgguf_qw", None)
    if qw is None:
        return _HEAD_ORIG(self, lm_head, hidden_states, embedding_bias)
    from .kernels import gguf_linear

    return gguf_linear(hidden_states.contiguous(), qw, out_dtype=torch.float32)


# --------------------------------------------------------------------------- model
_MODEL_ORIG_INIT = None


def _model_init(self, *, vllm_config, prefix: str = "") -> None:
    _MODEL_ORIG_INIT(self, vllm_config=vllm_config, prefix=prefix)
    # Free the bf16 lm_head now; the embedding table moves to host RAM in load_weights.
    self.lm_head.weight.data = self.lm_head.weight.data.new_empty((0, self.lm_head.weight.shape[1]))
    self.lm_head._inkgguf_qw = None
    emb = self.model.embed_tokens.weight
    emb.data = torch.empty(emb.shape, dtype=emb.dtype, device="cpu", pin_memory=True)
    if self.visual is not None:  # images allowed: vision encoder weights in pinned host RAM
        from . import vision

        moved = vision.offload(self.visual)
        logger.info("inkgguf: vision encoder on, %.0f MiB of its weights in host RAM", moved / 2**20)
    torch.cuda.empty_cache()


def _to_uva(param: nn.Parameter) -> None:
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    host = param.data
    assert host.device.type == "cpu" and host.is_pinned()
    param._inkgguf_host = host  # keep the pinned buffer alive
    param.data = get_accelerator_view_from_cpu_tensor(host)


def _offload_layers(num_layers: int, text_config) -> set[int]:
    """VLLM_INKGGUF_OFFLOAD: experts kept in pinned host RAM. "coda:N" = the last N layers,
    "prelude:N" = the first N, or an explicit comma list. Loop-core layers run 3x per
    token, so they are refused (only the once-per-token layers are worth reading over PCIe)."""
    spec = os.environ.get("VLLM_INKGGUF_OFFLOAD", "").strip()
    if not spec:
        return set()
    loop = getattr(text_config, "loop_config", None) or {}
    core = set(range(loop.get("core_start", 0), loop.get("core_end", 0)))
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if part.startswith("cold:"):
            continue
        if part.startswith("coda:"):
            out |= set(range(num_layers - int(part[5:]), num_layers))
        elif part.startswith("prelude:"):
            out |= set(range(int(part[8:])))
        elif part:
            out.add(int(part))
    if bad := out & core:
        raise ValueError(f"inkgguf: refusing to offload loop-core layers {sorted(bad)}")
    return out


def _cold_target() -> float:
    """VLLM_INKGGUF_OFFLOAD "cold:X": X GiB of the least-routed experts (any layer) in host RAM."""
    for part in os.environ.get("VLLM_INKGGUF_OFFLOAD", "").split(","):
        if part.strip().startswith("cold:"):
            return float(part.strip()[5:]) * 2**30
    return 0.0


def _cold_plan(target: float, num_layers: int, expert_bytes: dict[int, float]) -> dict[int, list[int]]:
    """Experts to keep in host RAM: greedily the fewest routed reads per byte freed, from the
    calibration counts of `eval/routing_counts.pt` (loop layers count every pass)."""
    path = os.environ.get("VLLM_INKGGUF_ROUTING") or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval", "routing_counts.pt")
    st = torch.load(path)
    items = sorted((st[l][e].item() / expert_bytes[l], l, e)
                   for l in range(num_layers) for e in range(st[l].numel()))
    plan: dict[int, list[int]] = {}
    freed = 0.0
    for _, l, e in items:
        if freed >= target:
            break
        plan.setdefault(l, []).append(e)
        freed += expert_bytes[l]
    return plan


def _split_experts(qw, perm: torch.Tensor, ng: int):
    """Reorder experts by `perm` and split into experts [0, ng) and [ng, E)."""
    from .gguf_tensors import QWeight

    e, n = qw.num_experts, qw.n

    def take(t, idx):
        return t.view(e, n, *t.shape[1:])[idx].reshape(len(idx) * n, *t.shape[1:]).contiguous()

    out = []
    for idx in (perm[:ng], perm[ng:]):
        es = qw.expert_scale[idx].contiguous() if qw.expert_scale is not None else None
        out.append(QWeight(qw.kind, len(idx), n, qw.k, {k: take(v, idx) for k, v in qw.parts.items()}, es))
    return out


def _to_host_uva(qw, dev):
    from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

    keep = []
    for k, v in list(qw.parts.items()):
        host = v.contiguous().pin_memory()
        keep.append(host)
        qw.parts[k] = get_accelerator_view_from_cpu_tensor(host)
    qw.host_parts = dict(zip(list(qw.parts), keep))  # pinned tensors, for DMA staging in prefill
    if qw.expert_scale is not None:
        qw.expert_scale = qw.expert_scale.to(dev)
    qw.on_host = True
    return keep


def _load_weights(self, weights):
    """Inkling2ForConditionalGeneration.load_weights for the slim checkpoint + GGUF."""
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    from .gguf_tensors import GGUFFile

    t0 = time.time()
    params = dict(self.named_parameters())
    num_layers = self.text_config.num_hidden_layers
    loaded: set[str] = set()
    loaded_shards: set[tuple[str, int]] = set()
    sinks: dict[int, torch.Tensor] = {}
    visual_weights: list[tuple[str, torch.Tensor]] = []
    for name, weight in weights:
        if name.startswith("model.visual."):
            if self.visual is not None:
                visual_weights.append((name.removeprefix("model.visual."), weight))
            continue
        if name.startswith("mtp."):
            continue
        m = re.match(r"model\.llm\.layers\.(\d+)\.attn\.attn_sink_proj\.weight$", name)
        if m:
            sinks[int(m.group(1))] = weight.to(torch.bfloat16)
            continue
        for old, new in self._renames:
            name = name.replace(old, new)
        shard_id = None
        for old, (new, shard) in self._shards.items():
            if old in name:
                name = name.replace(old, new)
                shard_id = shard
                break
        if name not in params:
            raise ValueError(f"inkgguf: unexpected checkpoint tensor {name}")
        param = params[name]
        if param.dtype != weight.dtype:
            raise ValueError(f"{name}: checkpoint dtype {weight.dtype} != {param.dtype}")
        loader = getattr(param, "weight_loader", default_weight_loader)
        if name == "model.embed_tokens.weight":
            param.data.copy_(weight)  # pinned host buffer
            loaded.add(name)
            continue
        if shard_id is None:
            loader(param, weight)
            loaded.add(name)
        else:
            loader(param, weight, shard_id)
            loaded_shards.add((name, shard_id))
    num_shards = Counter(new for new, _ in self._shards.values())
    for name, count in Counter(n for n, _ in loaded_shards).items():
        fused = next(f for f in num_shards if f in name)
        if count == num_shards[fused] - (1 if fused == ".attn.qkvr." else 0):
            loaded.add(name)
    loaded.add("lm_head.weight")

    _to_uva(self.model.embed_tokens.weight)

    dev = torch.device("cuda", torch.cuda.current_device())
    g = GGUFFile(_gguf_path())
    nbytes = 0
    offload = _offload_layers(num_layers, self.text_config)
    cold = {}
    if target := _cold_target():
        expert_bytes = {i: sum(int(g.tensors[f"blk.{i}.ffn_{w}_exps.weight"].n_bytes) for w in ("gate_up", "down"))
                        / g.tensors[f"blk.{i}.ffn_down_exps.weight"].shape[-1] for i in range(num_layers)}
        cold = _cold_plan(target, num_layers, expert_bytes)
    host_bytes = 0
    for i in range(num_layers):
        layer = self.model.layers[i]
        ex = layer.mlp.experts
        w13 = g.qweight(f"blk.{i}.ffn_gate_up_exps.weight")
        w2 = g.qweight(f"blk.{i}.ffn_down_exps.weight")
        cold_e = cold.get(i, [])
        if i in offload:
            ex._inkgguf_host = [_to_host_uva(w13, dev), _to_host_uva(w2, dev)]
            host_bytes += w13.nbytes() + w2.nbytes()
            ex.humming = GGUFExperts(w13, w2, i)
        elif cold_e:
            num_e = w13.num_experts
            hot = [e for e in range(num_e) if e not in set(cold_e)]
            perm = torch.tensor(hot + sorted(cold_e), dtype=torch.long)
            ng = len(hot)
            g13, h13 = _split_experts(w13, perm, ng)
            g2, h2 = _split_experts(w2, perm, ng)
            del w13, w2
            g13.to(dev), g2.to(dev)
            ex._inkgguf_host = [_to_host_uva(h13, dev), _to_host_uva(h2, dev)]
            nbytes += g13.nbytes() + g2.nbytes()
            host_bytes += h13.nbytes() + h2.nbytes()
            gate = layer.mlp.gate  # same routing, renumbered: hot experts [0, ng), cold [ng, E)
            gate.weight.data = gate.weight.data[perm.to(gate.weight.device)].contiguous()
            gate.bias.data = gate.bias.data[perm.to(gate.bias.device)].contiguous()
            segs = [(h13, h2, 0, num_e)] if ng == 0 else [(g13, g2, 0, ng), (h13, h2, ng, num_e)]
            ex.humming = GGUFExperts(None, None, i, segs)
        else:
            w13.to(dev), w2.to(dev)
            nbytes += w13.nbytes() + w2.nbytes()
            ex.humming = GGUFExperts(w13, w2, i)
        attn = layer.attn
        parts = [g.qweight(f"blk.{i}.attn_{n}.weight") for n in ("q", "rel", "gate", "k", "v")]
        fused = parts[0]
        for p in parts[1:]:
            assert p.kind == fused.kind and p.k == fused.k
            fused.parts = {k: torch.cat([fused.parts[k], p.parts[k]]) for k in fused.parts}
            fused.n += p.n
        attn._g_qkvr = fused.to(dev)
        attn._g_wo = g.qweight(f"blk.{i}.attn_output.weight").to(dev)
        attn._g_sink = sinks[i].to(dev).contiguous()
        nbytes += attn._g_qkvr.nbytes() + attn._g_wo.nbytes()
        assert attn._g_qkvr.n == sum(attn.split_sizes[:3]) + 2 * attn.split_sizes[4]
    stage = 0
    for lyr in self.model.layers:
        for w13, w2, _, _ in lyr.mlp.experts.humming.segs:
            for qw in (w13, w2):
                if qw.on_host:
                    stage = max(stage, _stage_bytes(qw, STAGE_EXPERTS))
    if stage:
        _alloc_stage(2 * stage, dev)  # two halves: copy one while computing the other
        nbytes += 2 * stage
    from . import ecache, fetch

    cache_bytes = 0
    if ecache.SLOTS > 0:
        for lyr in self.model.layers:
            hm = lyr.mlp.experts.humming
            for si, (w13, w2, lo, hi) in enumerate(hm.segs):
                if w13.on_host:
                    hm.caches[si] = ecache.ExpertCache(w13, w2, lo, hi, ecache.SLOTS, dev)
                    cache_bytes += hm.caches[si].nbytes()
        nbytes += cache_bytes
        logger.info("inkgguf: VRAM cache of %d slots per host-RAM layer (%.2f GiB)", ecache.SLOTS,
                    cache_bytes / 2**30)
    host_segs = [(w13, w2) for lyr in self.model.layers for w13, w2, _, _ in lyr.mlp.experts.humming.segs
                 if w13.on_host]
    if host_segs and fetch.ENABLED and not cache_bytes:
        need = max(fetch.scratch_bytes(pair) for pair in host_segs)
        fetch.alloc(need, dev)
        nbytes += need
    self.lm_head._inkgguf_qw = g.qweight("output.weight").to(dev)
    nbytes += self.lm_head._inkgguf_qw.nbytes()
    del g
    torch.cuda.empty_cache()
    logger.info(
        "inkgguf: loaded %.2f GiB of GGUF weights to VRAM from %s in %.1f s; host RAM (UVA): "
        "embedding + experts of layers %s (%.2f GiB)",
        nbytes / 2**30, os.path.basename(_gguf_path()), time.time() - t0,
        sorted(offload) or "none", host_bytes / 2**30,
    )
    if cold:
        logger.info("inkgguf: cold experts in host RAM per layer: %s",
                    {i: len(v) for i, v in sorted(cold.items())})
    if self.visual is not None:
        if not visual_weights:
            raise ValueError("inkgguf: images are enabled but the model folder has no vision.safetensors")
        loaded |= {f"visual.{n}" for n in self.visual.load_weights(visual_weights)}
    if missing := params.keys() - loaded:
        raise ValueError(f"inkgguf: missing checkpoint tensors: {sorted(missing)[:20]}")
    return loaded


def install() -> None:
    global _INSTALLED, _ATTN_ORIG_INIT, _HEAD_ORIG, _MODEL_ORIG_INIT
    if _INSTALLED:
        return
    _INSTALLED = True
    from vllm.models.inkling2.nvidia import attention as attn_mod
    from vllm.models.inkling2.nvidia import model as model_mod
    from vllm.models.inkling2.nvidia import moe as moe_mod

    moe_mod.Inkling2Experts.__init__ = _experts_init
    moe_mod.Inkling2Experts.process_weights_after_loading = _experts_pwal
    _ATTN_ORIG_INIT = attn_mod.Inkling2Attention.__init__
    attn_mod.Inkling2Attention.__init__ = _attn_init
    attn_mod.Inkling2Attention.forward = _attn_forward
    _HEAD_ORIG = model_mod.Inkling2LogitsProcessor._apply_head
    model_mod.Inkling2LogitsProcessor._apply_head = _apply_head
    _MODEL_ORIG_INIT = model_mod.Inkling2ForConditionalGeneration.__init__
    model_mod.Inkling2ForConditionalGeneration.__init__ = _model_init
    model_mod.Inkling2ForConditionalGeneration.load_weights = _load_weights
    if os.environ.get("VLLM_INKGGUF_KV4", "0") == "1":
        from . import kv4

        kv4.install()
        logger.info("inkgguf: 4-bit KV cache (%d-token pages, rotation %s)", kv4.PAGE, kv4.ROT)
    from . import fuse

    if fuse.ENABLED:
        fuse.install()
        logger.info("inkgguf: fused decode kernels (conv+mix)")
    logger.info("inkgguf: Inkling2 patched for GGUF weights (%s)", _gguf_path())
