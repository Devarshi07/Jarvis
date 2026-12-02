"""Real Inkling-2-Mini on vLLM with GGUF weights: load, chat, measure decode speed."""
import os, sys, time
os.environ.setdefault("VLLM_INKGGUF", os.path.abspath(os.path.join(os.path.dirname(__file__),
    "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf")))
from vllm import LLM, SamplingParams

MODEL = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-inkgguf"))
llm = LLM(
    model=MODEL,
    max_model_len=int(os.environ.get("MML", "4096")),
    max_num_batched_tokens=int(os.environ.get("MNBT", "256")),
    max_num_seqs=int(os.environ.get("MNS", "4")),
    gpu_memory_utilization=float(os.environ.get("GMU", "0.97")),
    kv_cache_dtype=os.environ.get("KVD", "fp8"),
    limit_mm_per_prompt={"image": 0},
    enforce_eager="--eager" in sys.argv,
    enable_extensible_kv_cache=os.environ.get("EXT", "0") == "1",
    compilation_config={"cudagraph_capture_sizes": [int(x) for x in os.environ.get("CGS", "1,2,4").split(",")]},
)
msgs = [[{"role": "user", "content": "What is the capital of France? Answer in one sentence."}],
        [{"role": "user", "content": "Write a Python function that returns the n-th Fibonacci number."}]]
sp = SamplingParams(max_tokens=int(os.environ.get("NTOK", "200")), temperature=0.0)
t = time.time()
outs = llm.chat(msgs, sp, chat_template_kwargs={"reasoning_effort": "low"})
dt = time.time() - t
for o in outs:
    print("=" * 80); print(repr(o.outputs[0].text[:1200]))
print("batch of 2:", sum(len(o.outputs[0].token_ids) for o in outs), "tokens in", round(dt, 2), "s")
t = time.time()
o = llm.chat(msgs[1:], SamplingParams(max_tokens=256, temperature=0.0, ignore_eos=True),
             chat_template_kwargs={"reasoning_effort": "low"})[0]
dt = time.time() - t
print(f"single-stream: {len(o.outputs[0].token_ids)} tokens in {dt:.2f} s -> {len(o.outputs[0].token_ids)/dt:.1f} tok/s")
