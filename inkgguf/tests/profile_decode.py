"""Profile decode: aggregate GPU kernel time per kernel name over N decode steps."""
import os, sys, json, glob, gzip, time, collections
os.environ.setdefault("VLLM_INKGGUF", os.path.abspath(os.path.join(os.path.dirname(__file__),
    "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf")))
PROF = os.path.abspath(os.path.join(os.path.dirname(__file__), "../prof"))
os.makedirs(PROF, exist_ok=True)
for f in glob.glob(f"{PROF}/*"): os.remove(f)
from vllm import LLM, SamplingParams
llm = LLM(model=os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-inkgguf")),
          max_model_len=1536, max_num_batched_tokens=128, max_num_seqs=1, enable_prefix_caching=False, gpu_memory_utilization=0.94,
          kv_cache_dtype="fp8", limit_mm_per_prompt={"image": 0}, enable_extensible_kv_cache=False,
          compilation_config={"cudagraph_capture_sizes": [1]},
          profiler_config={"profiler": "torch", "torch_profiler_dir": PROF})
MODE = os.environ.get("MODE", "decode")
prompt = "Hello there, tell me a story about" if MODE == "decode" else " ".join(["word%d" % i for i in range(500)])
sp = SamplingParams(max_tokens=40 if MODE == "decode" else 1, temperature=0.0, ignore_eos=True)
llm.generate([prompt], sp)
llm.start_profile()
llm.generate([prompt + (" again" if MODE != "decode" else "")], sp)
llm.stop_profile()
time.sleep(3)
files = glob.glob(f"{PROF}/**/*.json*", recursive=True)
print("trace files:", files)
fn = max(files, key=os.path.getsize)
data = json.load(gzip.open(fn) if fn.endswith(".gz") else open(fn))
ev = [e for e in data["traceEvents"] if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
tot = collections.Counter(); cnt = collections.Counter()
for e in ev:
    n = e["name"][:90]; tot[n] += e.get("dur", 0); cnt[n] += 1
all_us = sum(tot.values())
print(f"total GPU kernel time {all_us/1e3:.1f} ms over ~40 decode steps -> {all_us/40/1e3:.2f} ms/step")
for n, t in tot.most_common(30):
    print(f"{t/all_us*100:5.1f}% {t/40:8.1f} us/step  x{cnt[n]/40:6.1f}/step  {n}")
