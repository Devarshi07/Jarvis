"""CPU test of the offload mechanics (aliasing, strides, shared storage, hooks):
    CUDA_VISIBLE_DEVICES="" envs/vllm/bin/python plugins/vllm_cpuvision/tests/test_offload.py
On the CPU the "staging buffer" is also host memory, but the code path is the same one that
runs on the GPU (`offload_units(units, device)`); only pin_memory is skipped. The real GPU
check is vLLM's startup dummy encoder run plus the smoke test's image question.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vllm_cpuvision import offload_units  # noqa: E402


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.fc1 = nn.Linear(d, 2 * d)
        self.fc2 = nn.Linear(2 * d, d, bias=False)
        # transposed view of a contiguous tensor, like vLLM's FP8 `weight.t()`
        w = torch.randn(d, d)
        self.wt = nn.Parameter(w.t(), requires_grad=False)
        # a second param sharing the same storage (offset view)
        base = torch.randn(4 * d)
        self.a = nn.Parameter(base[:d], requires_grad=False)
        self.b = nn.Parameter(base[2 * d:3 * d], requires_grad=False)
        self.register_buffer("scale", torch.rand(d).to(torch.float16))

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        y = self.fc2(h) + x @ self.wt + self.a - self.b
        return y * self.scale.float()


class Tower(nn.Module):
    def __init__(self, d, n):
        super().__init__()
        self.blocks = nn.ModuleList(Block(d) for _ in range(n))
        self.merger = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d))

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        return self.merger(x)


class SharedScale(nn.Module):
    """One module instance used by every block (like a cached op holding a buffer)."""

    def __init__(self, d):
        super().__init__()
        self.register_buffer("s", torch.rand(d) + 0.5)

    def forward(self, x):
        return x * self.s


class TiedBlock(Block):
    def __init__(self, d, shared_mod, outside_param):
        super().__init__(d)
        self.shared = shared_mod          # same module in every block -> shared storage
        self.alias_fc = self.fc2          # same Linear registered twice inside one unit
        self.outside = outside_param      # also used by the tower outside the units

    def forward(self, x):
        return self.shared(super().forward(x)) + self.outside[: x.shape[-1]]


class HardTower(nn.Module):
    def __init__(self, d, n, direct_forward: bool):
        super().__init__()
        shared = SharedScale(d)
        self.outside = nn.Parameter(torch.randn(d), requires_grad=False)
        self.blocks = nn.ModuleList(TiedBlock(d, shared, self.outside) for _ in range(n))
        self.merger = nn.Sequential(nn.Linear(d, 3 * d), nn.GELU(), nn.Linear(3 * d, d))
        self.direct = direct_forward

    def forward(self, x):
        for b in self.blocks:
            x = b.forward(x) if self.direct else b(x)   # some callers bypass __call__
        return self.merger(x) + self.outside


def outside_ptrs(tower, units):
    ids = {id(m) for u in units for m in u.modules()}
    return {t.untyped_storage().data_ptr() for m in tower.modules() if id(m) not in ids
            for t in list(m._parameters.values()) + list(m._buffers.values()) if t is not None}


def main() -> int:
    torch.manual_seed(0)
    fails = 0

    # 1. Basic: aliasing, strides, shared storage within a unit, refill on every call.
    tower = Tower(64, 5).eval()
    x = torch.randn(7, 64)
    with torch.no_grad():
        ref = tower(x)
        h = offload_units(list(tower.blocks) + [tower.merger], torch.device("cpu"), pin=False)
        out = tower(x)
        out2 = tower(x)  # second call: every block must refill again
    stats = h.stats
    err = max((out - ref).abs().max().item(), (out2 - ref).abs().max().item())
    shared = tower.blocks[0].fc1.weight.untyped_storage().data_ptr() == \
        tower.blocks[3].fc1.weight.untyped_storage().data_ptr()
    strided = tower.blocks[2].wt.stride() == (1, 64)
    ok = err == 0.0 and shared and strided and stats["units"] == 6 and h.refills == 12
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} offload: max|out-ref|={err:.1e}, blocks alias one buffer={shared}, "
          f"transposed stride kept={strided}, units={stats['units']}, refills={h.refills}, "
          f"moved={stats['moved_bytes'] / 1024:.0f} KiB, staging={stats['staging_bytes'] / 1024:.0f} KiB")

    # 2. restore(): back to private buffers, wrappers removed, output identical.
    with torch.no_grad():
        h.restore()
        out3 = tower(x)
    sep = tower.blocks[0].fc1.weight.untyped_storage().data_ptr() != \
        tower.blocks[3].fc1.weight.untyped_storage().data_ptr()
    unwrapped = not getattr(tower.blocks[0].forward, "_cpuvision", False)
    ok = torch.equal(out3, ref) and sep and unwrapped and tower.blocks[2].wt.stride() == (1, 64)
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} restore: output identical={torch.equal(out3, ref)}, "
          f"private buffers={sep}, wrappers removed={unwrapped}")

    # 3. Hard cases v1 got wrong or never tested: a module shared by every block, a Linear
    #    registered twice in one unit, a parameter also used outside the units, and callers
    #    that call block.forward() directly (a forward pre-hook would never fire).
    for direct in (False, True):
        torch.manual_seed(1)
        t2 = HardTower(64, 4, direct).eval()
        units = list(t2.blocks) + [t2.merger]
        with torch.no_grad():
            ref = t2(x)
            h2 = offload_units(units, torch.device("cpu"), pin=False, exclude_ptrs=outside_ptrs(t2, units))
            o1, o2 = t2(x), t2(x)
        err = max((o1 - ref).abs().max().item(), (o2 - ref).abs().max().item())
        kept = h2.stats["kept_shared_tensors"]
        ok = err == 0.0 and kept >= 2 * 4 and h2.refills == 10
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} hard tower ({'block.forward()' if direct else 'block()'} calls): "
              f"max|out-ref|={err:.1e}, shared/outside tensors kept in place={kept}, refills={h2.refills}")
    # 4. offload_vision(): self-check keeps a good offload, and undoes a broken one.
    import vllm_cpuvision as P

    class PatchEmbed(nn.Module):
        def __init__(self, d, in_dim):
            super().__init__()
            self.proj = nn.Linear(in_dim, d, bias=False)

    class Qwen3_VisionTransformer(nn.Module):  # same class name the plugin looks for
        def __init__(self, d=64, n=4, in_dim=48):
            super().__init__()
            self.patch_embed = PatchEmbed(d, in_dim)
            self.spatial_merge_size = 2
            self.blocks = nn.ModuleList(Block(d) for _ in range(n))
            self.merger = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
            self.deepstack_merger_list = nn.ModuleList()

        @property
        def dtype(self):
            return self.patch_embed.proj.weight.dtype

        def forward(self, x, grid_thw):
            x = self.patch_embed.proj(x)
            for b in self.blocks:
                x = b(x)
            return self.merger(x)

    for sabotage in (False, True):
        torch.manual_seed(2)
        model = nn.Module()
        model.visual = Qwen3_VisionTransformer().eval()
        xin = torch.randn(64, 48)
        with torch.no_grad():
            ref = model.visual(xin, None)
        real = P.offload_units
        if sabotage:  # mimic v1's GPU failure: units run without their weights being refilled
            def broken(*a, **k):
                h = real(*a, **k)
                for unit, _, _, _, orig in h.units:
                    unit.forward = orig
                h.staging.zero_()
                return h
            P.offload_units = broken
        try:
            P.offload_vision(model)
        finally:
            P.offload_units = real
        with torch.no_grad():
            out = model.visual(xin, None)
        applied = getattr(model.visual, "_cpuvision", None) is not None
        ok = torch.equal(out, ref) and applied == (not sabotage)
        fails += not ok
        print(f"{'PASS' if ok else 'FAIL'} offload_vision self-check ({'sabotaged refills' if sabotage else 'normal'}): "
              f"output identical={torch.equal(out, ref)}, offload kept={applied}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
