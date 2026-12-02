"""Expert cache: outputs equal the direct path over a replayed routing trace; reports hit rate."""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from vllm_inkgguf import dp4a as D  # noqa: E402
from vllm_inkgguf.ecache import ExpertCache  # noqa: E402
from vllm_inkgguf.gguf_tensors import GGUFFile  # noqa: E402
from vllm_inkgguf.patches import _to_host_uva  # noqa: E402

f = GGUFFile(os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf"))
dev = torch.device("cuda")
layer = 20
w13 = f.qweight(f"blk.{layer}.ffn_gate_up_exps.weight")
w2 = f.qweight(f"blk.{layer}.ffn_down_exps.weight")
keep = [_to_host_uva(w13, dev), _to_host_uva(w2, dev)]
cache = ExpertCache(w13, w2, 0, 128, 27, dev)
trace = [ids for l, ids in torch.load(sys.argv[1]) if l == layer][:300]
ok = True
misses = total = 0
for step in range(len(trace)):
    tokens = 1 if step % 5 else 3  # mix in 3-user steps
    ids = torch.tensor(sum((trace[(step + j) % len(trace)] for j in range(tokens)), []), dtype=torch.int32, device=dev)
    rows = ids.numel()
    before = cache.slot_expert.clone()
    xq = D.quantize_q8(torch.randn(tokens, w13.k, device=dev, dtype=torch.bfloat16))
    ref = torch.empty(rows, w13.n, device=dev, dtype=torch.bfloat16)
    out = torch.empty_like(ref)
    D.gemv_q8(xq, w13, ref, rows=rows, ids=ids, topk=8, gather=True)
    c13, c2, slots = cache.lookup(ids, rows)
    D.gemv_q8(xq, c13, out, rows=rows, ids=slots, topk=8, gather=True)
    err = ((out.float() - ref.float()).abs().max() / ref.float().abs().max()).item()
    # slot table consistency: every routed expert sits in its slot
    se = cache.slot_expert
    assert torch.equal(se[slots.long()], ids), "slot table mismatch"
    misses += int((cache.fill_out[:rows] >= 0).sum())
    total += rows
    ok &= err < 1e-2
print(f"{len(trace)} steps: max rel diff ok={ok}; fill (miss) rate {misses / total * 100:.1f}% "
      f"(trace replay, 1-in-5 steps with 3 tokens)")
print("PASS" if ok else "FAIL")
