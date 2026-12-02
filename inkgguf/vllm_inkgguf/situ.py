"""SiTU of GGUF-ordered gate_up rows ([gate | up] halves, not interleaved) times routing weights."""
import torch
import triton
import triton.language as tl
from vllm.models.inkling2.nvidia.ops.activation import _sigmoid_approx, _softcap


@triton.jit
def _situ_kernel(GateUp, Weights, Src2Dst, Out, N: tl.constexpr, BLOCK: tl.constexpr,
                 GATE_CAP: tl.constexpr, UP_CAP: tl.constexpr):
    row = tl.program_id(0)
    if tl.load(Src2Dst + row) < 0:
        return
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    base = GateUp + row.to(tl.int64) * (2 * N)
    gate = tl.load(base + cols).to(tl.float32)
    up = tl.load(base + N + cols).to(tl.float32)
    gamma = tl.load(Weights + row)
    sig = _sigmoid_approx(gate)
    gate = _softcap(gate, GATE_CAP)
    up = _softcap(up, UP_CAP)
    tl.store(Out + row.to(tl.int64) * N + cols, (((gate * sig) * up) * gamma).to(tl.bfloat16))


def situ(gate_up, weights, src2dst, gate_cap, up_cap):
    rows, n = gate_up.shape[0], gate_up.shape[1] // 2
    block = 128
    assert n % block == 0
    out = torch.empty((rows, n), dtype=torch.bfloat16, device=gate_up.device)
    _situ_kernel[(rows, n // block)](gate_up, weights, src2dst, out, N=n, BLOCK=block,
                                     GATE_CAP=gate_cap, UP_CAP=up_cap, num_warps=2)
    return out
