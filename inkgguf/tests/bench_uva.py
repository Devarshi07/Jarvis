import torch, triton, triton.language as tl
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
@triton.jit
def _sum(X, Out, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offs, mask=offs < N, other=0)
    tl.atomic_add(Out, tl.sum(x.to(tl.float32)))
n = 64 << 20  # 256 MB of int32
host = torch.ones(n, dtype=torch.int32, pin_memory=True)
uva = get_accelerator_view_from_cpu_tensor(host)
dev = torch.empty(n, dtype=torch.int32, device="cuda")
out = torch.zeros(1, device="cuda")
for _ in range(3): dev.copy_(host, non_blocking=True)
torch.cuda.synchronize()
ms = triton.testing.do_bench(lambda: dev.copy_(host, non_blocking=True), warmup=3, rep=20)
print(f"H2D DMA copy: {4*n/ms/1e6:.1f} GB/s")
ms = triton.testing.do_bench(lambda: _sum[(triton.cdiv(n, 4096),)](uva, out, n, BLOCK=4096), warmup=3, rep=20)
print(f"GPU kernel reading pinned host via UVA: {4*n/ms/1e6:.1f} GB/s")
ms = triton.testing.do_bench(lambda: _sum[(triton.cdiv(n, 4096),)](dev, out, n, BLOCK=4096), warmup=3, rep=20)
print(f"same kernel on VRAM: {4*n/ms/1e6:.1f} GB/s")
