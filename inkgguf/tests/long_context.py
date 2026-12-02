"""Needle-in-a-haystack at long context + prefill (TTFT) and decode speed."""
import os, sys, time, random
os.environ.setdefault("VLLM_INKGGUF", os.path.abspath(os.path.join(os.path.dirname(__file__),
    "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf")))
from vllm import LLM, SamplingParams
MML = int(os.environ.get("MML", "32768"))
llm = LLM(model=os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-inkgguf")),
          max_model_len=MML, max_num_batched_tokens=int(os.environ.get("MNBT", "128")), max_num_seqs=2,
          gpu_memory_utilization=float(os.environ.get("GMU", "0.94")), kv_cache_dtype="fp8",
          limit_mm_per_prompt={"image": 0}, enable_extensible_kv_cache=False,
          compilation_config={"cudagraph_capture_sizes": [1, 2]})
tok = llm.get_tokenizer()
random.seed(1)
words = "the quick brown fox jumps over a lazy dog while the sun sets slowly behind distant hills".split()
target = int(os.environ.get("TARGET", str(MML - 1200)))
code = "".join(random.choice("ABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(8))
filler = []
while len(tok.encode(" ".join(filler))) < target:
    filler += [random.choice(words) for _ in range(500)]
pos = len(filler) * 2 // 5
haystack = " ".join(filler[:pos]) + f"\n\nThe secret access code is {code}. Remember it.\n\n" + " ".join(filler[pos:])
msgs = [{"role": "user", "content": haystack + "\n\nWhat is the secret access code mentioned in the text above? Reply with the code only."}]
n_prompt = len(tok.encode(haystack)) + 40
print(f"prompt tokens: {n_prompt}, needle at ~40%, code={code}")
t = time.time()
o = llm.chat([msgs], SamplingParams(max_tokens=1, temperature=0.0), chat_template_kwargs={"reasoning_effort": "low"})[0]
ttft = time.time() - t
print(f"prefill: {ttft:.1f} s -> {n_prompt/ttft:.0f} tok/s")
t = time.time()
o = llm.chat([msgs], SamplingParams(max_tokens=300, temperature=0.0), chat_template_kwargs={"reasoning_effort": "low"})[0]
dt = time.time() - t
txt = o.outputs[0].text
print("answer:", repr(txt[-200:]))
print("NEEDLE", "FOUND" if code in txt else "MISSED")
n = len(o.outputs[0].token_ids)
print(f"decode at ~{n_prompt} ctx (prefix cached): {n} tokens in {dt:.1f} s")
