"""Decode: copy the routed host-RAM experts to a VRAM scratch buffer with wide contiguous reads.

The decode GEMV reading host weights directly issues 64-byte PCIe reads scattered over each
weight row (~18 GB/s on PCIe 5.0 x8). Each expert's data is contiguous in every part tensor, so
a copy kernel reading 16 KB runs per program gets close to the link's ~26 GB/s; the VRAM GEMV
then runs on the copy. Rows (token, expert pairs) whose expert is outside the segment's range
get slot -1 and are skipped by the GEMV, exactly like the direct path.
"""

import os

import torch

from vllm.triton_utils import tl, triton

FETCH_ROWS = int(os.environ.get("VLLM_INKGGUF_FETCH_ROWS", "24"))  # 3 decode tokens x top-8
ENABLED = os.environ.get("VLLM_INKGGUF_FETCH", "1") == "1"
_CHUNK = 4096  # int32 words (16 KB) per program and part
_MAX_PARTS = 6
_BUF: dict = {"buf": None}


@triton.jit
def _copy_part(S, D, W, le, r, c, CHUNK: tl.constexpr):
    off = c * CHUNK + tl.arange(0, CHUNK)
    m = off < W
    v = tl.load(S + le * W + off, mask=m)
    tl.store(D + r.to(tl.int64) * W + off, v, mask=m)


@triton.jit
def _fetch_kernel(Ids, Scale, ScaleOut, Slots,
                  S0, S1, S2, S3, S4, S5, D0, D1, D2, D3, D4, D5,
                  W0, W1, W2, W3, W4, W5, E_LO, E_HI,
                  NP: tl.constexpr, HAS_SCALE: tl.constexpr, CHUNK: tl.constexpr):
    r = tl.program_id(0)
    c = tl.program_id(1)
    e = tl.load(Ids + r)
    valid = (e >= E_LO) & (e < E_HI)
    if c == 0:
        tl.store(Slots + r, tl.where(valid, r, -1))
        if HAS_SCALE:
            sc = tl.load(Scale + tl.maximum(e - E_LO, 0), mask=valid, other=0.0)
            tl.store(ScaleOut + r, sc)
    if valid:
        le = (e - E_LO).to(tl.int64)
        _copy_part(S0, D0, W0, le, r, c, CHUNK)
        if NP > 1:
            _copy_part(S1, D1, W1, le, r, c, CHUNK)
        if NP > 2:
            _copy_part(S2, D2, W2, le, r, c, CHUNK)
        if NP > 3:
            _copy_part(S3, D3, W3, le, r, c, CHUNK)
        if NP > 4:
            _copy_part(S4, D4, W4, le, r, c, CHUNK)
        if NP > 5:
            _copy_part(S5, D5, W5, le, r, c, CHUNK)


def _words_per_expert(qw) -> dict[str, int]:
    out = {}
    for k, v in qw.parts.items():
        b = v[: qw.n].numel() * v.element_size()
        assert b % 4 == 0, (k, b)
        out[k] = b // 4
    return out


def scratch_bytes(qws) -> int:
    """VRAM bytes to hold FETCH_ROWS experts of every QWeight in `qws` at once."""
    return sum(FETCH_ROWS * w * 4 for qw in qws for w in _words_per_expert(qw).values()) + 4096


def alloc(nbytes: int, dev) -> None:
    if _BUF["buf"] is None or _BUF["buf"].numel() < nbytes:
        _BUF["buf"] = torch.empty(nbytes // 4 + 1, dtype=torch.int32, device=dev)
        _BUF["slots"] = torch.empty(FETCH_ROWS, dtype=torch.int32, device=dev)
        _BUF["scales"] = [torch.empty(FETCH_ROWS, dtype=torch.float32, device=dev) for _ in range(2)]


def usable(rows: int) -> bool:
    return ENABLED and _BUF["buf"] is not None and rows <= FETCH_ROWS


def fetch(qws, ids: torch.Tensor, rows: int, lo: int, hi: int):
    """Copy the experts `ids` (flat, global ids) of host QWeights `qws` (e.g. w13 and w2 of one
    segment) into VRAM slots 0..rows-1. Returns the scratch QWeights and the slot ids."""
    from .gguf_tensors import QWeight

    buf = _BUF["buf"]
    slots = _BUF["slots"]
    src, dst, words, out = [], [], [], []
    off = 0
    for i, qw in enumerate(qws):
        parts = {}
        for k, w in _words_per_expert(qw).items():
            v = qw.parts[k]
            d = buf[off:off + rows * w]
            off += FETCH_ROWS * w
            src.append(v.reshape(-1).view(torch.int32))
            dst.append(d)
            words.append(w)
            parts[k] = d.view(v.dtype).view(rows * qw.n, *v.shape[1:])
        es = None
        if qw.expert_scale is not None:
            es = _BUF["scales"][i][:rows]
        out.append((QWeight(qw.kind, rows, qw.n, qw.k, parts, es), qw.expert_scale))
    # one launch per QWeight keeps each expert scale paired with its own matrix
    p = 0
    for qw_s, scale in out:
        k = len(qw_s.parts)
        s_, d_, w_ = src[p:p + k], dst[p:p + k], words[p:p + k]
        p += k
        pad = _MAX_PARTS - k
        grid = (rows, triton.cdiv(max(w_), _CHUNK))
        _fetch_kernel[grid](
            ids, scale if scale is not None else slots, qw_s.expert_scale if scale is not None else slots, slots,
            *s_, *([s_[0]] * pad), *d_, *([d_[0]] * pad), *w_, *([0] * pad), lo, hi,
            NP=k, HAS_SCALE=scale is not None, CHUNK=_CHUNK, num_warps=8,
        )
    return [o[0] for o in out], slots[:rows]
