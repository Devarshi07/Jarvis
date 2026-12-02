"""Clean decode-step anatomy.

The prompt is prefix-cached, so the profiled run is (almost) pure decode. Reports per step: wall
time, GPU busy time, idle gaps, kernel count; GEMV time split into host-RAM experts (256-thread
blocks, HOST_CFG) and VRAM GEMVs; and the top kernels.
"""
import collections
import glob
import gzip
import json
import os
import time

PROF = os.path.abspath(os.path.join(os.path.dirname(__file__), "../prof"))
os.makedirs(PROF, exist_ok=True)
for f in glob.glob(f"{PROF}/**/*", recursive=True):
    if os.path.isfile(f):
        os.remove(f)
from vllm import LLM, SamplingParams  # noqa: E402

B = int(os.environ.get("BATCH", "1"))
N = int(os.environ.get("STEPS", "48"))
llm = LLM(model=os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-inkgguf")),
          max_model_len=8192, max_num_batched_tokens=128, max_num_seqs=max(B, 1), enable_prefix_caching=True,
          gpu_memory_utilization=0.94, kv_cache_dtype="fp8", limit_mm_per_prompt={"image": 0},
          enable_extensible_kv_cache=False, compilation_config={"cudagraph_capture_sizes": sorted({1, 2, B, 4})},
          profiler_config={"profiler": "torch", "torch_profiler_dir": PROF})
prompts = [f"Tell me a long story about a lighthouse keeper named Ann{i}." for i in range(B)]
sp = SamplingParams(max_tokens=N, temperature=0.0, ignore_eos=True)
llm.generate(prompts, sp)
t = time.time()
llm.generate(prompts, sp)
wall = (time.time() - t) / N
llm.start_profile()
llm.generate(prompts, sp)
llm.stop_profile()
time.sleep(3)
fn = max(glob.glob(f"{PROF}/**/*.json*", recursive=True), key=os.path.getsize)
data = json.load(gzip.open(fn) if fn.endswith(".gz") else open(fn))
ev = sorted((e for e in data["traceEvents"] if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")),
            key=lambda e: e["ts"])
tot = collections.Counter()
cnt = collections.Counter()
host_us = vram_gemv_us = 0.0
for e in ev:
    n = e["name"][:70]
    d = e.get("dur", 0)
    tot[n] += d
    cnt[n] += 1
    if n.startswith("_gemv_q8"):
        block = (e.get("args") or {}).get("block", [0])
        if block and block[0] >= 256:
            host_us += d
        else:
            vram_gemv_us += d
span = (ev[-1]["ts"] + ev[-1].get("dur", 0) - ev[0]["ts"]) / N
busy = sum(tot.values()) / N
print(f"RESULT batch={B}: wall {wall * 1e3:.2f} ms/step ({B / wall:.1f} tok/s) | GPU span {span / 1e3:.2f} ms, "
      f"busy {busy / 1e3:.2f} ms, idle {(span - busy) / 1e3:.2f} ms | {len(ev) / N:.0f} kernels/step")
print(f"  GEMV: host-RAM experts {host_us / N / 1e3:.2f} ms, VRAM {vram_gemv_us / N / 1e3:.2f} ms per step")
for n, t_ in tot.most_common(22):
    print(f"{t_ / N:8.1f} us/step  x{cnt[n] / N:6.1f}  {n}")
