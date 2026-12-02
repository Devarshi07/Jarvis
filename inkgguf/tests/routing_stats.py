"""Expert routing frequencies per layer over mixed text (eval text + chat generations)."""
import os
import sys

import torch

assert os.environ.get("VLLM_INKGGUF_STATS")
from vllm import LLM, SamplingParams, TokensPrompt  # noqa: E402

llm = LLM(model=os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-inkgguf")),
          max_model_len=4096, max_num_batched_tokens=128, max_num_seqs=4, enable_prefix_caching=False,
          gpu_memory_utilization=0.94, kv_cache_dtype="fp8", limit_mm_per_prompt={"image": 0},
          enable_extensible_kv_cache=False, enforce_eager=True)
tok = llm.get_tokenizer()
ids = tok.encode(open(os.path.join(os.path.dirname(__file__), "../eval/ppl_text.txt")).read())
if os.environ.get("DECODE_ONLY", "0") != "1":
    llm.generate([TokensPrompt(prompt_token_ids=ids[i:i + 2048]) for i in range(0, min(len(ids), 16384), 2048)],
                 SamplingParams(max_tokens=1))
qs = ["Write a Python function that merges two sorted lists, with tests.",
      "Explain the causes of the French Revolution in detail.",
      "Solve: a train leaves at 3pm at 60 mph, another at 4pm at 80 mph. When does the second catch up?",
      "Write a short story about a robot learning to paint.",
      "What are the pros and cons of nuclear energy? Be thorough.",
      "Translate into Spanish and French: 'The weather is lovely today, let us go for a walk.'",
      "Summarize how transformers work in machine learning, with equations.",
      "Give me a week-long vegetarian meal plan with a shopping list."]
llm.chat([[{"role": "user", "content": q}] for q in qs], SamplingParams(max_tokens=600, temperature=0.7),
         chat_template_kwargs={"reasoning_effort": "low"})
print("done", flush=True)
