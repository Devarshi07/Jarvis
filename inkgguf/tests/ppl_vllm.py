"""Perplexity like llama-perplexity: windows of CTX tokens, score the second half of each."""
import math, os, sys
os.environ.setdefault("VLLM_INKGGUF", os.path.abspath(os.path.join(os.path.dirname(__file__),
    "../../models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-32K.gguf")))
from vllm import LLM, SamplingParams, TokensPrompt
CTX = int(os.environ.get("CTX", "512"))
llm = LLM(model=os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-inkgguf")),
          max_model_len=CTX + 16, max_num_batched_tokens=128, max_num_seqs=1, gpu_memory_utilization=0.94,
          kv_cache_dtype=os.environ.get("KVD", "fp8"), limit_mm_per_prompt={"image": 0}, enable_extensible_kv_cache=False,
          enable_prefix_caching=False, compilation_config={"cudagraph_capture_sizes": [1]})
tok = llm.get_tokenizer()
ids = tok.encode(open(sys.argv[1]).read(), add_special_tokens=False)
n_chunks = len(ids) // CTX
prompts = [TokensPrompt(prompt_token_ids=ids[i * CTX:(i + 1) * CTX]) for i in range(n_chunks)]
outs = llm.generate(prompts, SamplingParams(max_tokens=1, prompt_logprobs=0, temperature=0.0))
nll, cnt = 0.0, 0
for o, p in zip(outs, prompts):
    toks = p["prompt_token_ids"]
    for j in range(CTX // 2, CTX):
        lp = o.prompt_logprobs[j][toks[j]].logprob
        nll -= lp; cnt += 1
print(f"tokens={len(ids)} chunks={n_chunks} scored={cnt}  PPL = {math.exp(nll / cnt):.4f}")
