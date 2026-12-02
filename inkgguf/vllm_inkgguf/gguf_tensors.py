"""Read llama.cpp GGUF tensors and repack their blocks into kernel-friendly arrays.

The repack is lossless: every byte of every quant block ends up in exactly one
structure-of-arrays tensor (scales split from codes so the kernels can load them
with coalesced accesses). Supported block types: IQ1_S, IQ2_XXS, IQ2_XS, Q2_0,
Q4_K, IQ4_XS (the types used by drofn/Inkling-2-Mini-8GB-GGUF).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_GGUF_PY = os.environ.get(
    "INKGGUF_GGUF_PY", os.path.join(_HERE, "..", "..", "llama.cpp", "src", "gguf-py")
)
if os.path.isdir(_GGUF_PY) and _GGUF_PY not in sys.path:
    sys.path.insert(0, _GGUF_PY)

import gguf  # noqa: E402  (llama.cpp b12622 gguf-py: knows Q2_0)
from gguf import quants as gq  # noqa: E402

QT = gguf.GGMLQuantizationType
QK_K = 256

# Block type ids used by the kernels (constexpr switch).
T_IQ1_S, T_IQ2_XXS, T_IQ2_XS, T_Q2_0, T_Q4_K, T_IQ4_XS, T_BF16 = range(7)
_KIND = {
    QT.IQ1_S: T_IQ1_S,
    QT.IQ2_XXS: T_IQ2_XXS,
    QT.IQ2_XS: T_IQ2_XS,
    QT.Q2_0: T_Q2_0,
    QT.Q4_K: T_Q4_K,
    QT.IQ4_XS: T_IQ4_XS,
}
BLOCK_ELEMS = {T_IQ1_S: 256, T_IQ2_XXS: 256, T_IQ2_XS: 256, T_Q2_0: 64, T_Q4_K: 256, T_IQ4_XS: 256}


@dataclass
class QWeight:
    """Quantized weight `[E, N, K]` (E=1 for dense), rows `e * N + n` of K values."""

    kind: int
    num_experts: int
    n: int
    k: int
    parts: dict[str, torch.Tensor] = field(default_factory=dict)  # SoA arrays [R, nb, ...]
    expert_scale: torch.Tensor | None = None  # fp32 [E] output multiplier (llama.cpp *.scale)
    on_host: bool = False  # parts are UVA views of pinned host RAM (read over PCIe)

    @property
    def nb(self) -> int:
        return self.k // BLOCK_ELEMS[self.kind]

    def to(self, device) -> "QWeight":
        self.parts = {k: v.to(device) for k, v in self.parts.items()}
        if self.expert_scale is not None:
            self.expert_scale = self.expert_scale.to(device)
        return self

    def nbytes(self) -> int:
        return sum(v.numel() * v.element_size() for v in self.parts.values())


def _t(a: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).view(dtype)


def repack_blocks(kind: int, raw: np.ndarray, rows: int, nb: int) -> dict[str, torch.Tensor]:
    """`raw`: uint8 [rows, nb * block_bytes] exactly as stored in the GGUF file."""
    raw = raw.reshape(rows, nb, -1)
    d = _t(raw[..., 0:2], torch.float16).reshape(rows, nb)
    if kind == T_IQ2_XXS:  # d, uint16 qs[32] (= uint32 pairs: 4 grid bytes, signs|scale)
        return {"d": d, "qs": _t(raw[..., 2:66], torch.int32).reshape(rows, nb, 16)}
    if kind == T_IQ2_XS:  # d, uint16 qs[32], uint8 scales[8]
        return {
            "d": d,
            "qs": _t(raw[..., 2:66], torch.int16).reshape(rows, nb, 32),
            "sc": _t(raw[..., 66:74], torch.uint8).reshape(rows, nb, 8),
        }
    if kind == T_IQ1_S:  # d, uint8 qs[32], uint16 qh[8]
        return {
            "d": d,
            "qs": _t(raw[..., 2:34], torch.uint8).reshape(rows, nb, 32),
            "qh": _t(raw[..., 34:50], torch.int16).reshape(rows, nb, 8),
        }
    if kind == T_Q2_0:  # d, uint8 qs[16]
        return {"d": d, "qs": _t(raw[..., 2:18], torch.uint8).reshape(rows, nb, 16)}
    if kind == T_Q4_K:  # d, dmin, scales[12] (6-bit packed), qs[128]
        dmin = _t(raw[..., 2:4], torch.float16).reshape(rows, nb)
        sc, mn = gq.Q4_K.get_scale_min(raw[..., 4:16].reshape(rows * nb, 12))
        return {
            "d": d,
            "dmin": dmin,
            "sc": _t(sc.astype(np.uint8), torch.uint8).reshape(rows, nb, 8),
            "mn": _t(mn.astype(np.uint8), torch.uint8).reshape(rows, nb, 8),
            "qs": _t(raw[..., 16:144], torch.uint8).reshape(rows, nb, 128),
        }
    if kind == T_IQ4_XS:  # d, uint16 scales_h, uint8 scales_l[4], qs[128]
        sh = raw[..., 2:4].copy().view(np.uint16).reshape(rows, nb, 1)
        sl = raw[..., 4:8].reshape(rows, nb, 4)
        ib = np.arange(8)
        lo = (sl[..., ib // 2] >> (4 * (ib % 2))) & 0xF
        hi = (sh >> (2 * ib).astype(np.uint16)) & 3
        ls = (lo.astype(np.int16) | (hi.astype(np.int16) << 4)) - 32
        return {
            "d": d,
            "ls": _t(ls.astype(np.int8), torch.int8).reshape(rows, nb, 8),
            "qs": _t(raw[..., 8:136], torch.uint8).reshape(rows, nb, 128),
        }
    raise ValueError(f"unsupported kind {kind}")


class GGUFFile:
    def __init__(self, path: str) -> None:
        self.path = path
        self.reader = gguf.GGUFReader(path, "r")
        self.tensors = {t.name: t for t in self.reader.tensors}

    def field(self, key: str):
        f = self.reader.fields.get(key)
        return None if f is None else f.contents()

    def raw(self, name: str) -> tuple[np.ndarray, gguf.GGMLQuantizationType, list[int]]:
        t = self.tensors[name]
        # numpy shape is reversed ggml ne: [E, N, K-bytes] for experts, [N, K-bytes] for 2D
        return np.asarray(t.data).view(np.uint8), t.tensor_type, [int(x) for x in t.shape]

    def dense_f32(self, name: str) -> torch.Tensor:
        t = self.tensors[name]
        arr = np.asarray(t.data)
        if t.tensor_type == QT.F32:
            return torch.from_numpy(np.array(arr, dtype=np.float32))
        if t.tensor_type == QT.BF16:
            return torch.from_numpy(np.array(arr).view(np.uint16).astype(np.int32) << 16).view(torch.float32)
        raise ValueError(f"{name}: {t.tensor_type.name} is not dense")

    def qweight(self, name: str, rows_slice: slice | None = None) -> QWeight:
        """Quantized matrix. 3D tensors are experts `[E, N, K]`; 2D are `[N, K]`."""
        raw, qtype, ne = self.raw(name)
        kind = _KIND[qtype]
        k = ne[0]
        if len(ne) == 3:
            n, e = ne[1], ne[2]
        else:
            n, e = ne[1], 1
        rows = n * e
        nb = k // BLOCK_ELEMS[kind]
        raw = raw.reshape(rows, -1)
        if rows_slice is not None:
            raw = raw[rows_slice]
            rows = raw.shape[0]
            n, e = rows, 1
        parts = repack_blocks(kind, raw, rows, nb)
        qw = QWeight(kind, e, n, k, parts)
        sname = name.rsplit(".", 1)[0] + ".scale"
        if e > 1 and sname in self.tensors:
            qw.expert_scale = self.dense_f32(sname).reshape(e)
        return qw

    def reference_dequant(self, name: str, rows: slice) -> np.ndarray:
        """gguf-py (llama.cpp) dequantization of a row range, fp32 [rows, K]."""
        raw, qtype, ne = self.raw(name)
        raw = raw.reshape(-1, raw.shape[-1]) if raw.ndim > 1 else raw
        k = ne[0]
        nrows = int(np.prod(ne[1:]))
        raw = raw.reshape(nrows, -1)[rows]
        return gq.dequantize(raw, qtype).reshape(-1, k)


def grid_tables(device) -> dict[str, torch.Tensor]:
    """Codebooks as int32 lo/hi word pairs (byte j = grid value j) and the sign table."""
    out = {}
    for name, cls, offset in (("iq2xxs", gq.IQ2_XXS, 0), ("iq2xs", gq.IQ2_XS, 0), ("iq1s", gq.IQ1_S, 1)):
        cls.init_grid()
        g = np.asarray(cls.grid).reshape(-1, 8)
        vals = np.rint(g).astype(np.int64) + offset  # IQ2: 8/25/43; IQ1: -1/0/1 -> 0/1/2
        assert vals.min() >= 0 and vals.max() < 256
        words = np.zeros(vals.shape[0], dtype=np.uint64)
        for j in range(8):
            words |= vals[:, j].astype(np.uint64) << np.uint64(8 * j)
        out[name] = torch.from_numpy(words.view(np.int32).copy()).to(device)  # [2*N]: lo, hi words
    out["ksigns"] = torch.frombuffer(bytearray(gq.IQ2_XXS.ksigns), dtype=torch.uint8).to(device)
    out["kvalues"] = torch.tensor(gq.IQ4_NL.kvalues, dtype=torch.int8).to(torch.float32).to(device)
    return out
