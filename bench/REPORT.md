# Bench & findings log

## Phase 1: install and smoke test (2026-11-28)

**Installed:**
- vLLM 0.34.0, torch 2.14.0+cu132, FlashInfer 0.7.3 (cubin + jit-cache, including sm120f) in `envs/vllm`.
- lm-eval 0.4.13 + evalplus 0.3.1 in `envs/eval`.
- llm-compressor 0.15.0 in `envs/quant`. That env has compressed-tensors 0.20.1 vs vLLM's 0.17.0; watch the format
  compatibility in the Phase 3 dry run.

**Smoke test: RedHat Qwen3.5-4B W4A16, text-only, display still on the GPU, no MTP:** 5/5 passed (fast answer,
thinking, streaming, tool call, JSON schema). **Decode 79.6 tok/s**, TTFT 57 ms.

### Findings that change the plan
1. **Usable VRAM is 7.51 GiB, not 7.96.** The driver reserves 466 MiB. With the desktop on the card, only
   6.67 GiB is free at startup.
2. **Effective decode bandwidth is about 280 GB/s.** The 4B reads ~3.5 GB per token (W4A16 body plus the *BF16*
   tied lm_head), and 3.5 GB × 79.6 tok/s ≈ 280 GB/s. Revised estimates for the 9B "Q" config (~5.1 GB/token):
   - ~55 tok/s without drafting;
   - ~80–90 with MTP;
   - a 4-bit lm_head adds ~10%;
   - DFlash becomes more important for the ≥85 target.
3. **v0.34's automatic KV sizing keeps a fixed 1 GiB margin** (`KV_CACHE_MARGIN_FLOOR_BYTES`) plus the measured
   activation peak. On this card that leaves no KV blocks. The fix is an explicit `--kv-cache-memory-bytes` (with
   `--gpu-memory-utilization` set below the free fraction), validated by the soak test.
4. **The MTP head duplicates the vocab table at load time.** `qwen3_5/nvidia/mtp.py` allocates its own
   `VocabParallelEmbedding` (1.19 GiB for the 4B, ~1.9 GiB for the 9B) before sharing it with the target. That is
   a load-time spike, and maybe a permanent copy. The `cpu_embed` plugin must also cover the MTP model's embedding.
5. **Vision profiling uses the maximum image size by default** and OOMs. Cap it with
   `limit-mm-per-prompt: {"image": {"count": 2, "width": 1280, "height": 1280}}`.
6. **Hybrid attention block size is 1088 tokens** (padded so the attention page equals the Gated DeltaNet state page).
   KV is allocated in ~1K-token blocks.
7. **Warmup costs ~0.7 GiB outside torch** (FlashInfer autotune and kernel-module loads). Peak transient
   activations are 0.49–0.69 GiB at `max-num-batched-tokens 2048`.

### Phase 1, after the monitor moved to the iGPU (2026-11-28)
With the desktop off the GPU, 7.27–7.39 of 7.53 GiB is free at startup.

**Fixes needed to run Qwen3.5 with vision + MTP on 8 GB:**
1. **`plugins/vllm_lowmem`** (a vLLM general plugin, installed editable in `envs/vllm`). It builds the MTP drafter's
   `embed_tokens`/`lm_head` on the `meta` device; vLLM always replaces them with the target's layers.
   - This removed a 1.19 GiB transient copy (4B). For the 9B it would be ~3.8 GiB.
   - Model + MTP now load in 5.28 GiB.
2. **FlashInfer JIT needs nvcc** for the XQA decode kernel (head_dim 256 + FP8 KV + spec decode).
   - We use the nvcc 13.5 toolkit that ships inside torch's cu13 wheels: `CUDA_HOME=<venv>/nvidia/cu13`.
   - It needed `lib64 -> lib` and `libcudart.so -> libcudart.so.13` symlinks.
3. **FlashInfer's ninja files break on paths with spaces**, and `Path.resolve()` defeats symlinks.
   - The venvs now live in `/home/jarvis/llm-envs`, and `envs/` is a symlink to it.
   - `serve.sh` runs from `~/llm-inference`, a symlink to the project.
4. **FlashInfer workspace:** 394 MiB per attention builder by default, and target + drafter means 2 of them.
   - The real need at 2048-token chunks is 128 MiB, so `VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE=128MiB` saves ~0.5 GiB.
   - The drafter's workspace is allocated lazily, *after* the KV cache, so vLLM's estimate misses it.
5. **KV budget must be explicit:** `--kv-cache-memory-bytes` + `--gpu-memory-utilization 0.95`.
   - For the 4B + vision + MTP, 1.0 GiB works (31,012 tokens).
   - 1.25 GiB OOMed during CUDA-graph capture, because the lazy workspace + 0.21 GiB of graphs need room.

**4B W4A16 + vision + MTP(k=1), FP8 KV, 31K-token KV:**

| Test | Result |
|---|---|
| Smoke checks | 6/6 pass (incl. image) |
| Streaming decode | ~98.5 tok/s (vs 79.6 without MTP), MTP acceptance ~77–80% |
| Spec-Bench, 1 user | 111.3 tok/s/user (TTFT p50 46 ms) |
| Spec-Bench, 2 users | 108.1 tok/s/user (198 total) |
| Spec-Bench, 3 users | 105.2 tok/s/user (294 total) |

## Phase 3a: recipe dry run on Qwen3.5-0.8B (2026-11-28)
Reference: the BF16 0.8B, served by vLLM. `scripts/kl_harness.py`, 96 prompts, 30,050 teacher-forced answer tokens.
The noise floor (BF16 vs itself) is KL 0.0003, top-1 99.8%.

| variant | KL ↓ | top-1 | notes |
|---|---|---|---|
| first dry run (RTN NVFP4A16, INT8 head, FP8 vision, FP8 KV) | 0.2747 | 82.1% | GDN qkv/z global scales differ |
| + GDN fused-scale fix (v2) | 0.0666 | 90.7% | KV in BF16 gives the same KL, so FP8 KV ≈ lossless |
| GPTQ NVFP4A16 | 0.0425 | 93.1% | |
| GPTQ INT4 g32 | 0.0469 | 92.7% | |
| GPTQ INT4 g128 | 0.0738 | 90.7% | |
| RTN + GDN 8-bit | 0.0449 | 92.4% | GDN is the most sensitive block |
| **GPTQ NVFP4A16 + GDN 8-bit** | **0.0300** | **94.0%** | best |

### Bugs found and fixed in the quantization pipeline
1. **llm-compressor 0.15 doesn't know vLLM fuses Qwen3.5's `in_proj_qkv` + `in_proj_z`** into `in_proj_qkvz`.
   - The two halves got different NVFP4 global scales, and vLLM decodes one of them with the wrong scale.
   - Fix: `register_qwen35_gdn_fusion()` in `config/quant/quantize_qwen35.py`.
   - Effect: KL 0.27 → 0.067.
2. **Vision-tower weight scales are NaN** because text-only calibration never runs the vision tower.
   - Any quantized vision layer then produces garbage images (both FP8 and INT8).
   - Fix: data-free FP8 per-channel quantization of the vision tower after saving (`inject_fp8_vision`).
3. **A quantized `lm_head` needs a regex target** (`re:.*lm_head$`). vLLM names it `language_model.lm_head`.
4. **llm-compressor's config re-save restores the top-level `tie_word_embeddings`**, so it has to be re-untied.

### Plugin: `cpu_embed` (`vllm_lowmem`)
- The embedding table lives in pinned host RAM and is read via UVA. It is bit-exact (same KL), and saves 0.47 GiB
  on the 0.8B and 1.9 GiB on the 9B.
- Decode cost on the 0.8B: ~20% (1.7 ms steps). Expected to be ~3% on the 9B; to be measured.
- Tied-embedding models keep the table in VRAM.

## Phase 3b/4: Qwen3.5-9B quants (2026-11-28)
Reference: RedHat Qwen3.5-9B-FP8-dynamic, served with CPU offload (4.5 tok/s, batched for reference generation).
96 prompts, 29,426 answer tokens.

| variant | GPU weights | KL ↓ | top-1 | notes |
|---|---|---|---|---|
| q9-a: GPTQ NVFP4A16, GDN 8-bit, FP8 head | ~6.2 GiB | 0.0189 | 96.2% | doesn't fit with any useful context |
| q9-b: GPTQ NVFP4A16, GDN 4-bit, FP8 head | 5.56 GiB | 0.0235 | 95.8% | 24K context max; 96.9 tok/s |
| q9-b + BF16 SSM state | same | 0.0234 | 95.8% | state halves (block 1088 → 576) |
| q9-d: q9-b + INT4 g32 head | 4.68 GiB | 0.0260 | 95.4% | NVFP4 head OOMs vLLM's Marlin repack |
| **q9-e: q9-d + FP8 MTP head (PRODUCTION)** | **4.92 GiB incl. MTP** | **0.026** | **95.4%** | **64K context, 128.5 tok/s** |

**Production (`config/vllm.yaml`):** 6/6 smoke checks (vision, tools, JSON, thinking). MTP acceptance 81%.

| Spec-Bench | tok/s/user | total | TTFT p50 |
|---|---|---|---|
| 1 user | 128.5 | 120.5 | 44 ms |
| 2 users | 123.3 | 219.3 | 66 ms |
| 3 users | 119.6 | 329.4 | 66 ms |

| Long context | TTFT | decode |
|---|---|---|
| 32K prompt | 12.4 s | 101 tok/s |
| 64K prompt | 23.0 s | 92 tok/s |

### Lessons
- The **Marlin FP4 repack of the 248K-vocab lm_head** needs multi-GB temporaries at load, so it OOMs. The FP8
  head's repack ("humming") needs +0.95 GiB, and the INT4 head's is about +0.5 GiB.
- **`prompt_logprobs` materializes full-vocab logprobs** per prompt token, which can OOM the server. Production
  uses `max-logprobs 5`, and public traffic should never be able to send `prompt_logprobs` (Phase 5).
- **Hybrid KV accounting:** one 64K request needs 1.25 GiB (1.0 GiB of attention KV + Gated DeltaNet state pages
  for prefix caching / MTP).
- **DFlash is not used:** its drafter needs ~1.2 GiB, which would cost the 64K context, and MTP already exceeds
  the speed target.

## Quality benchmarks, production q9-e (non-thinking, greedy unless noted)
| benchmark | score | notes |
|---|---|---|
| IFEval (541) | 82.8% prompt-strict / 91.6% inst-loose | |
| MMLU-Pro (560 stratified) | 72.1% | the model card's 82.5 is likely thinking mode |
| GSM8K zero-shot CoT (250) | 84.0% flexible-extract | strict 0%: chat answers don't use "The answer is" |
| HumanEval / HumanEval+ (EvalPlus, 164) | 87.2% / 79.9% | lm-eval's humaneval_instruct stops at "\ndef"; unusable for chat models |
| RULER NIAH single / multikey @16K | 100% / 100% | 30 samples each |
| RULER NIAH single / multikey @32K | 100% / 100% | 20 samples each |
| RULER NIAH single / multikey @64K | 100% / 100% | 20 samples each; BF16 SSM state + FP8 KV show no long-range loss |

## Soak test and the tool-calling regression (2026-11-28)
**Soak (q9-e, 3 users × 60 min, mixed workload):**
- 2,346 requests, 0 errors, 0 OOM/engine deaths.
- Long-document needle (8–20K tokens) 98.5%; images 100%; thinking 99.6%; tool calls only **68%**.

**Investigation of the tool calls:**
- Prompts rendered server-side are identical to local rendering, and there is no race.
- The structural-tag grammar is not the cause (`VLLM_ENFORCE_STRICT_TOOL_CALLING=0` didn't change it).
- MTP is not the root cause.
- Root cause: **the quantized model sometimes writes `<tool_call>\n[get_weather, "Paris"]`** instead of the
  XML format. It's one critical token, so the average KL hid it.

| `get_weather`, temp 0.7, raw completions | well-formed |
|---|---|
| FP8 reference | 60/60 |
| q9-b (FP8 head) | 46/60 |
| q9-d (INT4 head) | 43/60 |
| q9-a (GDN 8-bit) | 50/60 |
| q9-e + MTP | 31/60 |
| all models at temp 0 | 60/60 |

**Fix: realistic calibration.**
- `scripts/make_calibration.py` builds 224 samples:
  - 64 tool-call conversations rendered by the model's own chat template;
  - 96 FP8-reference answers, including thinking traces;
  - 64 UltraChat.
- It previously used UltraChat only. The new model is **q9-g** (same recipe, new calibration).

| held-out test (prompts/tools not in calibration) | q9-e (old) | **q9-g (new, PRODUCTION)** | FP8 ref |
|---|---|---|---|
| KL vs FP8 ref, 64 unseen prompts (19.7K tokens) | 0.0257 / top-1 95.4% | **0.0216 / 95.9%** | 0 |
| unseen tools (stock/translate/email/units), temp 0.7 | 96/96 | 95/96 | 64/64 |
| `get_weather` format, temp 0.7 (90 runs) | 48/90 (MTP on) | **90/90 (MTP on and off)** | 60/60 |
| RULER NIAH @64K | 100% | 100% | |
| Spec-Bench tok/s/user @1/2/3 users | 128.5 / 123.3 / 119.6 | 130.1 / 122.6 / 119.3 | |

**Lesson:** GPTQ preserves what calibration exercises. Average KL can hide single-token format failures, so the
harness now has `scripts/tool_check.py` (held-out tools) and `scripts/think_check.py` (thinking loops).
| thinking loops (24 math prompts, T 0.6, top_k 20, 8K cap) | 1/24 loop, 23/24 correct | 1/24 loop, 23/24 correct | 3/24 loop, 21/24 correct |

The thinking-mode loop rate is a trait of Qwen3.5-9B itself (the FP8 reference loops more), not a quantization
regression. Mitigation: presence penalty + max-token cap in the "Thinking" preset.

## q9-h: NVFP4 MTP head (2026-11-29, deployed via rollout.py)
- **Why:** the FP8 MTP head ran on vLLM's "humming" W8A16-FP8 kernel. That kernel lazily loads CUDA modules
  (`cuModuleLoadData`) for unseen shapes, and with no VRAM headroom the load OOMed and killed the engine (00:32).
- **Fix:** the MTP head is re-quantized to NVFP4A16 (Marlin FP4). No humming kernel is used anywhere now; the
  checkpoint is 0.1 GB smaller.
- **Quality:** answers can't change, because the draft is verified by the target.

| Spec-Bench tok/s/user | 1 user | 2 users | 3 users | MTP acceptance |
|---|---|---|---|---|
| q9-g (FP8 MTP) | 130.1 | 122.6 | 119.3 | ~77–80% |
| **q9-h (NVFP4 MTP, PRODUCTION)** | **130.1** | **122.9** | **122.5** | **80–82%** |

- **Red-team on production after the rollout:** 31/31 (deterministic: greedy, seed 1234; full logs in
  `logs/redteam-*.log`).

## 128K context via NVFP4 KV cache (2026-11-29; PRODUCTION since 14:43)
Candidate `config/candidate-q9h-128k.yaml`: production q9-h with `kv-cache-dtype: nvfp4`, `max-model-len 131072`.
- NVFP4 KV on sm_120: 144 B/head (FP4 data + FP8 block scales) instead of 256, i.e. 9 KiB/token instead of 16 KiB.
  Decode still runs on XQA (FlashInfer `xqa_..._kv_cache_u8_...`); prefill uses FlashInfer FA2.
- **KV budget:** 1.30 GiB holds ~120K tokens; 131072 needs 1.38 GiB. At 1.40 GiB the pool is 132,008 tokens (1.01x).
- **Build fix:** the venv toolkit mixes nvcc 13.5 with cuda_runtime headers 13.2. FlashInfer's CCCL `#error`s on that in the FA2
  NVFP4 prefill kernel. `scripts/serve.sh` now exports `NVCC_APPEND_FLAGS=-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK` (ninja
  doesn't track it, so cached kernels aren't rebuilt). The prefill kernel was prebuilt offline (1m48s, -j1); the two NVFP4
  XQA variants JIT-compile at startup in ~5 s each.
- **Canary gate (rollout 14:05):** loaded in 90 s; streaming decode 115.7 tok/s (baseline 116.7 on FP8 KV), tools, JSON,
  image all pass. **Failed the thinking check:** the "120 km in 1.5 h" prompt (T 0.6, 8192 cap) reasoned 23K chars with no
  answer. One sample, so not yet known whether this is Qwen3.5's base loop rate (~1/24) or 4-bit KV degrading long
  generations. Rolled back automatically.
- **Next:** think_check.py + RULER NIAH @64K/@128K on the candidate vs FP8 KV. If 4-bit K is the problem, free ~0.45 GB
  (vision encoder to host RAM) and use `turboquant_k8v4` (8-bit K, 4-bit V) instead.
- Custom Triton decode kernel for NVFP4 KV: `plugins/vllm_fp4attn` (opt-in `VLLM_FP4ATTN=1`, CPU-verified, not GPU-tested).

### Follow-up work (2026-11-29 afternoon): plugins, review, test window prepared (NOT GPU-tested yet)
All opt-in, installed editable in envs/vllm, inert unless their env switch is set. Per-config switches go in
`config/<config>.env`, which `scripts/serve.sh` now sources, so they travel with rollout.py.
| plugin | switch | what | CPU-verified |
|---|---|---|---|
| `plugins/vllm_fp4attn` | `VLLM_FP4ATTN=1` | Triton split-KV decode over NVFP4 KV, replacing XQA | kernel 10/10 at ~1e-6; routing 9/9 |
| `plugins/vllm_cpuvision` | `VLLM_CPU_VISION=1` | vision weights (431 MiB FP8) in pinned host RAM, streamed per block into one 38 MiB GPU buffer; frees ~390 MiB VRAM, ~17 ms extra per image | bit-identical outputs, strides/shared storage kept |
| `plugins/vllm_kvrot` | `VLLM_KVROT=1` | Hadamard-rotate q/k/v (and output back) around attention so 4-bit KV loses less | exact (3e-5); benefit is data-dependent (below) |

- **Independent kernel review:** found no math bug. Masking, scales and NVFP4 format all match XQA/FlashInfer source.
  It found 8 defects, all fixed: mask was ignored (non-causal drafters), no row-count guard, a Triton error would
  crash the engine (it now falls back to XQA), HND default, bench mask shape (XQA wants [batch, q_len, words], so the
  batch>1 baseline read garbage), page-size advice (use 64-token kernel pages, not the 1024-token allocator block),
  bench diff blind to masking on random data (it now checks agreement on real quantized K/V), and tests too loose
  (bf16 output; now fp32 with 1e-4 tolerance). Perf: block_n 64 needs ~62 KB shared memory, which allows only
  1 CTA/SM, so the default is now 32 (35 KB). Page size is a constexpr.
- **Hadamard rotation vs NVFP4 (synthetic K):** helps for moderate, query-aligned outliers (x3-x20: up to 30% lower
  attention error), hurts for extreme ones (x50). NVFP4's 16-value blocks already isolate outliers, so this
  is NOT a sure win. Decide on KL/RULER/think_check with real activations.
- **Other 128K KV options checked:** `turboquant_k8v4` (8-bit K) needs the separate TURBOQUANT backend (no XQA,
  SDPA prefill), so it's likely slower. `kv_cache_dtype_skip_layers` falls back to BF16 (512 B/head), and even
  2 skipped layers push 128K past the budget. So 128K on FlashInfer means NVFP4 in all 8 attention layers.
- **Test window ready:** `scripts/gpu_window.py start|end` (stand-in + drain, restart release + smoke test) and
  `scripts/window_128k.sh <stages>`: kernel, kl, quality (think_check + RULER@130K x10 + tool_check), rot, cpuvis
  (freed VRAM, smoke, Spec-Bench, decode profile, Triton vs XQA at 128K), mtp2. The runbook refuses to run while
  llm-vllm is active. Config `candidate-q9h-128k-cpuvis.yaml` (+ .env) gives KV 1.75 GiB.

### Deployed (2026-11-29 14:37-14:59, third rollout)
The gate was hardened first: the smoke test retries one looped thinking sample (a single T 0.6 sample fails ~4% of the
time even on FP8 KV); `rollout.py deploy --extra-gate CMD` runs extra checks; gate timeouts now trigger a rollback
instead of stranding users on the stand-in; `think_check --max-loops/--min-correct`; new `scripts/longctx_check.py`.
| gate | result |
|---|---|
| smoke (chat, thinking, streaming, tools, JSON, image) | 6/6 on first try |
| tool calls | 8/8 |
| decode speed | 116.3 tok/s (64K FP8 baseline 117.0) |
| think_check 24 (T 0.6, top_k 20, 8K cap) | **1/24 loops, 23/24 correct, same as FP8 KV**, so the earlier failure was chance |
| longctx_check: 7-digit passkey in ~120.5K tokens at 25% / 75% depth | **2/2 exact**; prefill/TTFT 71 s per 120K prompt |
| bake, 15 min of real traffic | 8 requests, 0 errors, median 124.8 tok/s |
Users were on the stand-in for 445 s (load + gate). Rollback target: config/candidate-q9h.yaml (64K FP8 KV).
Still pending: the GPU window for the opt-in plugins (cpuvision, fp4attn, kvrot), the decode profile, and MTP k=2.

## GPU window 2026-11-30 00:25-00:52: kernels, decode profile, k=2 (users on the stand-in for 27 min)
Runbook `scripts/window_128k.sh kernel cpuvis compile mtp2 long`; logs in `logs/window/`.
Runbook fixes along the way:
- It now exports the serve.sh JIT toolchain env, so the XQA bench can build kernels.
- The 128K long bench uses 130,000 tokens, because 131,072 + 256 output exceeded max-model-len.

**fp4attn (Triton NVFP4 decode) vs XQA:**
- Correct on the GPU: 10/10 tests pass, and it agrees with XQA.
- **XQA is faster everywhere**: 471 vs 603 us per layer at 128K with 1 user, 1378 vs 1719 us with 3 users.
- XQA reaches up to 329 GB/s (~73% of peak). fp4attn stays off.

**vllm_cpuvision** (config/candidate-q9h-128k-cpuvis.yaml, KV 1.75 GiB, pool 164,776 tokens):
- **Image smoke test FAILS**: the answer is "duct register register ...".
- Text, tools, JSON and thinking pass, and decode is 116.3 tok/s.
- Spec-Bench: 128.5 / 126.3 / 118.6 tok/s per user at 1/2/3 users.

**Decode profile** (`scripts/profile_decode.py`, 1 user, MTP k=1; traces in logs/window/profile-xqa):
| | short prompt | 60K context |
|---|---|---|
| weight GEMM (Marlin + BF16) | 95.9% | 79.5% |
| attention (XQA) | 0.2% | ~9.4% ("kernel_mha" IS the XQA kernel; the 8.5% `unified_attention_with_output` row is its wrapper, so don't add them — corrected 2026-11-30) |
| Gated DeltaNet | 1.5% | 1.1% |
| norms/act/misc | ~2.4% | ~2.2% |

What the profile shows:
- **Weights read per decode step:**
  - target pass: body 3.62 GiB + lm_head 0.53 GiB
  - draft pass: MTP layer 0.13 GiB + lm_head 0.53 GiB again
  - **total 5.2 GB**
- **Marlin runs at ~85% of peak, and the lm_head at 93%.**
  - down_proj: 26.7 MB in 70 us
  - gate_up: 53.5 MB in 142 us
  - lm_head: 572 MB in 1.37 ms, on every target and draft pass
- **GDN `in_proj_ba` (BF16 64x4096, 24 layers) runs on a 4-CTA cuBLAS kernel** (65 us per call).
  - It is overlapped on vLLM's aux stream, but it slows the concurrent in_proj_qkvz Marlin GEMM from 70 to 92 us.
  - That costs ~0.5 ms per step (~3.5%).

**torch.compile** (`VLLM_USE_BREAKABLE_CUDAGRAPH=0`; vLLM disables it for Qwen3.5):
- vLLM logs that the model does not support it.
- Spec-Bench 129.3 / 125.2 / 121.8 = no change.

**MTP k=2** (cpuvis config):
- **Spec-Bench 141.5 / 141.8 / 143.0 tok/s per user** (+10 / +12 / +21%).
- Mean acceptance length 2.31-2.40; per-position acceptance 0.76-0.80 / 0.55-0.60.
- KV pool 161,319 tokens (-2% vs k=1 at the same bytes). On the production KV budget (1.40 GiB), k=2 would drop below 131,072 tokens.

**Long context** (production config, `long` stage, 2 prompts each):
| prompt | decode tok/s | TTFT p50 |
|---|---|---|
| 65,536 | 100.3 | 30.8 s |
| 130,000 | 82.9 | 118 s (p99 156 s) |

The earlier "71 s at 120K" came from the passkey prompt, so 130K random prompts are slower than that figure suggested.

**Built after the window** (CPU-verified, not GPU-tested; `window_128k.sh fastdecode` tests both):
- `plugins/vllm_bagemv`: split-K Triton GEMM for in_proj_ba. Expected ~3-4%.
- `plugins/vllm_drafthead`: 32K-token MTP lm_head, 97.5% held-out coverage. Expected ~7% at k=1 and ~13% at k=2, minus a small acceptance drop.

## Deployed 2026-11-30 (rollout.py, all gates): decode kernels + MTP k=2 + cpuvision v2
| rollout | config | gate speed probe | result |
|---|---|---|---|
| 01:00 | candidate-q9h-128k-fast (bagemv + drafthead, k=1) | 130.4 vs 116.1 tok/s | promoted; bake 7 req, 0 err, median 133.3 tok/s |
| 01:18 | candidate-q9h-128k-fast-mtp2 (k=2, KV 1.43 GiB, no cpuvision) | — | **OOM** under 3 concurrent requests in the tool gate (6.5 MiB free); auto-rolled back |
| 01:30 | **candidate-q9h-128k-fast-mtp2-cpuvis** (k=2, KV 1.60 GiB, cpuvision v2) | **148.5 vs 125.8 tok/s** | **promoted** (details below) |

Gates passed by the 01:30 rollout:
- smoke 6/6, tools 8/8
- think_check 22/24 correct, 2/24 loops
- plugin_check: acceptance 87.1%
- vision_check 4/5 (identical to the no-plugin baseline)
- stress_check: 3 x 7.2K-token prompts + an image, 2 rounds
- 120K passkey 2/2 (71 s each)

The bake saw 0 real requests (01:36-01:51, night), so real-traffic validation is still pending.

**Fixes made along the way:**
- **vllm_cpuvision v2.** v1's image garbage is gone:
  - refill now wraps each unit's forward instead of using a pre-hook;
  - shared tensors are skipped (none were found);
  - layout is captured before re-pointing;
  - a load-time self-check (probe output bit-identical, else auto-restore) guards it all.
  - Result: diff 0.0, 408 MiB freed. Root cause of v1 is not proven, but since there were 0 shared tensors, the pre-hook refill is the likely culprit.
- **Plugin import hooks.** Two hooks on one module (bagemv + cpuvision on gpu_worker) recursed forever at startup. `_PostImport` now has a re-entrancy guard in all five plugins (`plugins/tests_plugin_coexistence.py`).
- **New rollout gates:**
  - `scripts/plugin_check.py`: plugins active, self-checks passed, acceptance floor
  - `scripts/vision_check.py`: 5 images
  - `scripts/stress_check.py`: worst-case concurrent memory

## Decode idle-gap check (2026-11-30 03:50, CPU only, from the 00:25 window traces)
The question was whether ~17% of each decode step is GPU idle time (CPU/scheduler overhead) that could be removed for free.
- `logs/window/profile-xqa/rank0.*.pt.trace.json.gz` (1 user, MTP k=1, CUDA graphs): **GPU busy 98.8% and 99.6%** of the
  traced spans. The largest gaps are 0.2–0.8 ms, a few per trace.
- **There is no idle gap to remove.** The "17%" was a wrong estimate built from assumed bytes per step and Marlin
  efficiency. Decode speed is purely kernel time, and those kernels are already near the bandwidth ceiling (see the
  decode profile above).
- Caveat: these traces predate bagemv/drafthead/k=2. Those changes add kernels inside the same CUDA graphs, so they
  shouldn't open new host gaps, but this hasn't been re-traced.

## nvfp4_4over6 KV (2026-11-30 03:43, boost256 window)
- **No vLLM attention backend on sm_120 supports `kv_cache_dtype=nvfp4_4over6`.** FLASHINFER, TRITON_ATTN, FLASH_ATTN,
  FLEX and TURBOQUANT all report "kv_cache_dtype not supported" (`logs/serve_score_q9h-kv-4over6.log`).
- Using it would need a new attention kernel, so it is off the "safe, no-new-kernel" list. Production stays on nvfp4
  (KL 0.0242).

## 180K context LIVE 2026-11-30 04:21: A2 (MTP-drafter sliding-window KV) + A3 (+0.15 GiB KV)
Config: `config/candidate-q9h-128k-fast-mtp2-cpuvis-1k-swa-a3.yaml`. That's the -1k OOM fix plus:
- `VLLM_MTP_SWA=4096` (plugins/vllm_mtpswa)
- KV 1.60 → 1.75 GiB
- max-model-len 131,072 → **180,224**

Rollback target: `candidate-q9h-128k-fast-mtp2-cpuvis-1k`.

**Window 03:40-04:11** (`window_128k.sh boost256`, same-session baseline on the -1k config):
| variant | KV pool | Spec-Bench 1/2/3 users | 64K decode | acceptance len | recall | replay free |
|---|---|---|---|---|---|---|
| base (-1k) | 147,570 | 168.3 / 168.8 / 158.0 | 114.9 | 2.359 | 120K ok | 437 MiB |
| **A2** (SWA 4096) | **165,804** | 167.9 / 167.5 / 157.2 | **155.3** | 2.384 | 120K ok | 351 MiB |
| A2 + KV 1.80 GiB, 180K | 192,317 | 167.9 / 167.5 / 156.4 | 155.1 | 2.403 | **175K ok** | **151 MiB: FAIL** (<160) |
| A2 + nvfp4_4over6 | — | — | — | — | — | no sm_120 attention backend for nvfp4_4over6 |

- **A2: same short-context speed, +35% decode at 64K.** The drafter no longer reads the whole context on each draft step.
- **Quality boosters:** held-out KL nvfp4 0.0242 / top-1 95.4% vs nvfp4+kvrot 0.0244 / 95.5% (no gain). nvfp4_4over6
  can't run on sm_120. Both are dead without new kernels.
- **A3 sizing:** every MiB of extra KV comes straight out of the replay margin (351 → 151 for +200 MiB). So +0.15 GiB was
  picked (predicted ~197 MiB free).

**Rollout 04:12-04:36** (all gates):
- speed probe 148.2 vs 151.5 (single probe; the window's Spec-Bench is the same as base)
- smoke 6/6, tools 8/8
- think_check 22/24 correct, 2/24 loops (same as previous k=2 runs)
- acceptance 86.8%
- vision 4/5 (baseline)
- stress PASS
- **175K passkey 2/2** (121.8 s TTFT)
- **chat_replay 193 MiB free**

The bake saw 0 requests (04:21-04:36, night: the audit log shows only the mode switch and the stand-in exit).
