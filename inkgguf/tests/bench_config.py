"""One configuration: KV capacity (max context), decode tok/s, prefill tok/s. Prints one JSON line."""
import json
import os
import re
import sys
import time

GG = os.environ["VLLM_INKGGUF"]
from vllm import LLM, SamplingParams, TokensPrompt  # noqa: E402

MML = int(os.environ.get("MML", "8192"))
llm = LLM(
    model=os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-inkgguf")),
    max_model_len=MML, max_num_batched_tokens=int(os.environ.get("MNBT", "128")), max_num_seqs=2,
    gpu_memory_utilization=float(os.environ.get("GMU", "0.94")), kv_cache_dtype="fp8",
    limit_mm_per_prompt={"image": 0}, enable_extensible_kv_cache=False, enable_prefix_caching=False,
    compilation_config={"cudagraph_capture_sizes": [1, 2]},
)
core = llm.llm_engine.vllm_config.cache_config
kv_blocks = core.num_gpu_blocks
tok = llm.get_tokenizer()
prompt = [{"role": "user", "content": "Explain how a refrigerator works, step by step, in detail."}]
llm.chat([prompt], SamplingParams(max_tokens=16, temperature=0.0))  # warm
t = time.time()
o = llm.chat([prompt], SamplingParams(max_tokens=384, temperature=0.0, ignore_eos=True),
             chat_template_kwargs={"reasoning_effort": "none"})[0]
dec = len(o.outputs[0].token_ids) / (time.time() - t)
ids = tok.encode(open(os.path.join(os.path.dirname(__file__), "../eval/ppl_text.txt")).read())[: min(4096, MML - 64)]
t = time.time()
llm.generate([TokensPrompt(prompt_token_ids=ids)], SamplingParams(max_tokens=1))
pre = len(ids) / (time.time() - t)
print("RESULT " + json.dumps({
    "gguf": os.path.basename(GG), "offload": os.environ.get("VLLM_INKGGUF_OFFLOAD", ""), "gmu": os.environ.get("GMU", "0.94"),
    "mnbt": os.environ.get("MNBT", "128"), "kv_blocks": kv_blocks, "decode_tok_s": round(dec, 1), "prefill_tok_s": round(pre),
}), flush=True)
