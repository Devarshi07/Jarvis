"""VRAM cache of host-RAM experts for decode (device-side LRU, CUDA-graph safe).

Routing has strong temporal locality: of the experts a token picks in a once-per-token layer,
24-60 % were picked by the previous token and 57-89 % by one of the last 16. Each host-RAM
weight segment gets C VRAM slots. Per decode call:

1. `_assign_kernel` (one program) maps every routed row to a slot: a cached expert is a hit
   (its stamp is refreshed); a missing one takes the least recently used slot that this step
   does not need, and is queued for a fill. Duplicates within a step share one slot.
2. `_fill_kernel` copies the queued experts from pinned host RAM into their slots with wide
   contiguous reads (~26 GB/s), together with their expert scales.
3. The VRAM GEMV runs on the slots (ids = slot per row, -1 for rows outside the segment).

The slot tables live on the GPU, so all of this replays inside CUDA graphs. Steps with more
routed rows than slots fall back to the direct path.
"""

import os

import torch

from vllm.triton_utils import tl, triton

SLOTS = int(os.environ.get("VLLM_INKGGUF_CACHE", "0"))  # slots per host segment; 0 = off
OVERLAP = os.environ.get("VLLM_INKGGUF_CACHE_OVERLAP", "1") == "1"  # fills on a side stream
_SIDE: dict = {}


def side_stream(dev) -> torch.cuda.Stream:
    key = str(dev)
    if key not in _SIDE:
        _SIDE[key] = torch.cuda.Stream(device=dev)
    return _SIDE[key]
_CHUNK = 4096  # int32 words per program and part
FILL_PROGS = int(os.environ.get("VLLM_INKGGUF_FILL_PROGS", "4"))  # programs per missed expert (0: one per chunk)
FILL_WARPS = int(os.environ.get("VLLM_INKGGUF_FILL_WARPS", "4"))
_MAX_ROWS = 32


@triton.jit
def _assign_kernel(Ids, rows, E_LO, E_HI, SlotExpert, ExpertSlot, Stamp, Clock, SlotOut, FillOut,
                   SlotHit, SlotMiss,
                   C: tl.constexpr, CP: tl.constexpr, EP: tl.constexpr, MAXR: tl.constexpr):
    cs = tl.arange(0, CP)
    es = tl.arange(0, EP)
    cmask = cs < C
    slot_exp = tl.load(SlotExpert + cs, mask=cmask, other=-1)
    exp_slot = tl.load(ExpertSlot + es, mask=es < E_HI - E_LO, other=-1)
    stamp = tl.load(Stamp + cs, mask=cmask, other=2147483647)  # padding slots never chosen
    clock = tl.load(Clock) + 1
    pending = tl.zeros([CP], dtype=tl.int32)  # slots being filled this step
    for r in tl.static_range(MAXR):
        if r < rows:
            e = tl.load(Ids + r)
            if (e >= E_LO) & (e < E_HI):
                le = e - E_LO
                s = tl.sum(tl.where(es == le, exp_slot, 0))
                if s >= 0:
                    # a slot filled earlier in this same step is not ready yet: compute this row
                    # with the misses (after the fill), without filling it twice
                    fresh = tl.sum(tl.where(cs == s, pending, 0))
                    stamp = tl.where(cs == s, clock, stamp)
                    tl.store(SlotOut + r, s)
                    tl.store(FillOut + r, -1)
                    tl.store(SlotHit + r, tl.where(fresh > 0, -1, s))
                    tl.store(SlotMiss + r, tl.where(fresh > 0, s, -1))
                else:
                    # least recently used slot not needed by this step (stamp < clock)
                    cand = tl.where(stamp < clock, stamp, 2147483647)
                    v = tl.argmin(cand, 0)
                    old = tl.sum(tl.where(cs == v, slot_exp, 0))
                    exp_slot = tl.where((es == old) & (old >= 0), -1, exp_slot)
                    exp_slot = tl.where(es == le, v, exp_slot)
                    slot_exp = tl.where(cs == v, le, slot_exp)
                    stamp = tl.where(cs == v, clock, stamp)
                    pending = tl.where(cs == v, 1, pending)
                    tl.store(SlotOut + r, v)
                    tl.store(FillOut + r, le)
                    tl.store(SlotHit + r, -1)
                    tl.store(SlotMiss + r, v)
            else:
                tl.store(SlotOut + r, -1)
                tl.store(FillOut + r, -1)
                tl.store(SlotHit + r, -1)
                tl.store(SlotMiss + r, -1)
    tl.store(SlotExpert + cs, slot_exp, mask=cmask)
    tl.store(ExpertSlot + es, exp_slot, mask=es < E_HI - E_LO)
    tl.store(Stamp + cs, stamp, mask=cmask)
    tl.store(Clock, clock)


@triton.jit
def _fill_part(S, D, W, le, slot, c, CHUNK: tl.constexpr, PROGS: tl.constexpr):
    # program c copies chunks c, c + PROGS, ... (few programs: leaves SMs to the main stream)
    for cc in range(c, tl.cdiv(W, CHUNK), PROGS):
        off = cc * CHUNK + tl.arange(0, CHUNK)
        m = off < W
        v = tl.load(S + le * W + off, mask=m)
        tl.store(D + slot * W + off, v, mask=m)


@triton.jit
def _fill_kernel(Fill, Slots, Scale, ScaleOut,
                 S0, S1, S2, S3, S4, D0, D1, D2, D3, D4, W0, W1, W2, W3, W4,
                 NP: tl.constexpr, HAS_SCALE: tl.constexpr, CHUNK: tl.constexpr, PROGS: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1)
    le32 = tl.load(Fill + r)
    if le32 >= 0:
        slot = tl.load(Slots + r).to(tl.int64)
        lx = le32.to(tl.int64)
        if HAS_SCALE:
            if c == 0:
                tl.store(ScaleOut + slot, tl.load(Scale + lx))
        _fill_part(S0, D0, W0, lx, slot, c, CHUNK, PROGS)
        if NP > 1:
            _fill_part(S1, D1, W1, lx, slot, c, CHUNK, PROGS)
        if NP > 2:
            _fill_part(S2, D2, W2, lx, slot, c, CHUNK, PROGS)
        if NP > 3:
            _fill_part(S3, D3, W3, lx, slot, c, CHUNK, PROGS)
        if NP > 4:
            _fill_part(S4, D4, W4, lx, slot, c, CHUNK, PROGS)


def _words(qw) -> dict[str, int]:
    out = {}
    for k, v in qw.parts.items():
        b = v[: qw.n].numel() * v.element_size()
        assert b % 4 == 0, (k, b)
        out[k] = b // 4
    return out


class ExpertCache:
    """C VRAM slots for the experts [lo, hi) of one host segment (its w13 and w2)."""

    def __init__(self, w13, w2, lo: int, hi: int, slots: int, dev) -> None:
        from .gguf_tensors import QWeight

        self.lo, self.hi, self.c = lo, hi, slots
        self.src, self.views = [], []
        for qw in (w13, w2):
            words = _words(qw)
            parts, src = {}, []
            for k, w in words.items():
                v = qw.parts[k]
                buf = torch.empty(slots * w, dtype=torch.int32, device=dev)
                parts[k] = buf.view(v.dtype).view(slots * qw.n, *v.shape[1:])
                src.append((v.reshape(-1).view(torch.int32), buf, w))
            es = torch.zeros(slots, dtype=torch.float32, device=dev) if qw.expert_scale is not None else None
            self.views.append(QWeight(qw.kind, slots, qw.n, qw.k, parts, es))
            self.src.append((src, qw.expert_scale))
        self.slot_expert = torch.full((slots,), -1, dtype=torch.int32, device=dev)
        self.expert_slot = torch.full((hi - lo,), -1, dtype=torch.int32, device=dev)
        self.stamp = torch.full((slots,), -1, dtype=torch.int32, device=dev)
        self.clock = torch.zeros(1, dtype=torch.int32, device=dev)
        self.slot_out = torch.empty(_MAX_ROWS, dtype=torch.int32, device=dev)
        self.fill_out = torch.empty(_MAX_ROWS, dtype=torch.int32, device=dev)
        self.slot_hit = torch.empty(_MAX_ROWS, dtype=torch.int32, device=dev)
        self.slot_miss = torch.empty(_MAX_ROWS, dtype=torch.int32, device=dev)

    def nbytes(self) -> int:
        return sum(buf.numel() * 4 for src, _ in self.src for _, buf, _ in src)

    def usable(self, rows: int) -> bool:
        return rows <= self.c

    def assign(self, ids: torch.Tensor, rows: int) -> None:
        """Map the routed rows `ids` (flat, global ids) to slots; queue the misses."""
        _assign_kernel[(1,)](
            ids, rows, self.lo, self.hi, self.slot_expert, self.expert_slot, self.stamp, self.clock,
            self.slot_out, self.fill_out, self.slot_hit, self.slot_miss,
            C=self.c, CP=triton.next_power_of_2(self.c), EP=triton.next_power_of_2(self.hi - self.lo),
            MAXR=rows, num_warps=1,
        )

    def fill(self, which: int, rows: int) -> None:
        """Copy the queued misses of matrix `which` (0: w13, 1: w2) into their slots."""
        (src, scale), view = self.src[which], self.views[which]
        k = len(src)
        pad = 5 - k
        s_ = [s for s, _, _ in src]
        d_ = [d for _, d, _ in src]
        w_ = [w for _, _, w in src]
        progs = FILL_PROGS or triton.cdiv(max(w_), _CHUNK)
        _fill_kernel[(rows, progs)](
            self.fill_out, self.slot_out, scale if scale is not None else self.clock,
            view.expert_scale if scale is not None else self.clock,
            *s_, *([s_[0]] * pad), *d_, *([d_[0]] * pad), *w_, *([0] * pad),
            NP=k, HAS_SCALE=scale is not None, CHUNK=_CHUNK, PROGS=progs, num_warps=FILL_WARPS,
        )

    def lookup(self, ids: torch.Tensor, rows: int):
        """assign + both fills, in order on the current stream. Returns the (w13, w2) slot views
        and the slot ids."""
        self.assign(ids, rows)
        self.fill(0, rows)
        self.fill(1, rows)
        return self.views[0], self.views[1], self.slot_out[:rows]

    def _unused(self, rows):
        for (src, scale), view in zip(self.src, self.views):
            k = len(src)
            pad = 5 - k
            s_ = [s for s, _, _ in src]
            d_ = [d for _, d, _ in src]
            w_ = [w for _, _, w in src]
            _fill_kernel[(rows, triton.cdiv(max(w_), _CHUNK))](
                self.fill_out, self.slot_out, scale if scale is not None else self.clock,
                view.expert_scale if scale is not None else self.clock,
                *s_, *([s_[0]] * pad), *d_, *([d_[0]] * pad), *w_, *([0] * pad),
                NP=k, HAS_SCALE=scale is not None, CHUNK=_CHUNK, num_warps=8,
            )
        return self.views[0], self.views[1], self.slot_out[:rows]
