"""Smoke test: vLLM nightly Inkling2 on this GPU with dummy weights and 16 experts (fits 8 GB)."""
import os, sys, time
from vllm import LLM, SamplingParams

MODEL = os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-nvfp4")
eager = "--eager" in sys.argv
llm = LLM(
    model=os.path.abspath(MODEL),
    load_format="dummy",
    hf_overrides={"text_config": {"n_routed_experts": 16}},
    max_model_len=int(os.environ.get("MML", "4096")),
    gpu_memory_utilization=float(os.environ.get("GMU", "0.97")),
    limit_mm_per_prompt={"image": 0},
    enforce_eager=eager,
    max_num_seqs=4,
    max_num_batched_tokens=int(os.environ.get("MNBT", "512")),
    kv_cache_dtype=os.environ.get("KVD", "auto"),
)
sp = SamplingParams(max_tokens=64, temperature=0.0, ignore_eos=True)
t = time.time()
out = llm.generate(["Hello, my name is"], sp)
print("gen ok", len(out[0].outputs[0].token_ids), "tokens in", round(time.time() - t, 2), "s")
t = time.time()
out = llm.generate(["Hello, my name is"], SamplingParams(max_tokens=256, temperature=0.0, ignore_eos=True))
dt = time.time() - t
print("decode tok/s ~", round(256 / dt, 1))
