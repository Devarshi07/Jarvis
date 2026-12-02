"""Decode step anatomy: wall time vs GPU kernel time per step, and the top kernels.

BATCH concurrent sequences decode STEPS tokens each. The gap between wall time and GPU
time is CPU work the GPU waits on (eager attention segments between CUDA-graph pieces,
scheduling, sampling).
"""
import collections
import glob
import gzip
import json
import os
import time

os.environ.setdefault("VLLM_INKGGUF", os.path.abspath(os.path.join(os.path.dirname(__file__),
    "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf")))
PROF = os.path.abspath(os.path.join(os.path.dirname(__file__), "../prof"))
os.makedirs(PROF, exist_ok=True)
for f in glob.glob(f"{PROF}/**/*", recursive=True):
    if os.path.isfile(f):
        os.remove(f)
from vllm import LLM, SamplingParams  # noqa: E402

B = int(os.environ.get("BATCH", "1"))
STEPS = int(os.environ.get("STEPS", "64"))
llm = LLM(model=os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-inkgguf")),
          max_model_len=4096, max_num_batched_tokens=128, max_num_seqs=max(B, 1), enable_prefix_caching=False,
          gpu_memory_utilization=0.94, kv_cache_dtype="fp8", limit_mm_per_prompt={"image": 0},
          enable_extensible_kv_cache=False,
          compilation_config={"cudagraph_capture_sizes": sorted({1, 2, B, 4})},
          profiler_config={"profiler": "torch", "torch_profiler_dir": PROF})
prompts = [f"Tell me a long story about a lighthouse keeper named Ann{i}." for i in range(B)]
sp = SamplingParams(max_tokens=STEPS, temperature=0.0, ignore_eos=True)
llm.generate(prompts, sp)
t = time.time()
llm.generate(prompts, sp)
wall = (time.time() - t) / STEPS
llm.start_profile()
llm.generate(prompts, SamplingParams(max_tokens=24, temperature=0.0, ignore_eos=True))
llm.stop_profile()
time.sleep(3)
files = glob.glob(f"{PROF}/**/*.json*", recursive=True)
fn = max(files, key=os.path.getsize)
data = json.load(gzip.open(fn) if fn.endswith(".gz") else open(fn))
ev = [e for e in data["traceEvents"] if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
tot = collections.Counter()
cnt = collections.Counter()
for e in ev:
    n = e["name"][:80]
    tot[n] += e.get("dur", 0)
    cnt[n] += 1
steps = 24
gpu = sum(tot.values()) / steps / 1e3
print(f"RESULT batch={B} wall {wall * 1e3:.2f} ms/step ({B / wall:.1f} tok/s total), "
      f"GPU kernels {gpu:.2f} ms/step (incl. prefill of the profiled run)")
for n, t_ in tot.most_common(25):
    print(f"{t_ / steps:8.1f} us/step  x{cnt[n] / steps:6.1f}  {n}")
