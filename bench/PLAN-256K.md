# Road to 256K context (research, 2026-11-30, no GPU time used)

Written while the `candidate-q9h-128k-fast` rollout (bagemv + drafthead) was baking. Every number here
comes from the vLLM 0.34 startup log, the model config, vLLM source in `envs/vllm`, or measurements already
in REPORT.md. Items marked *estimate* still need a GPU window.

## 1. The bill: 256K needs about +1.4 GiB of KV memory

| fact | source |
|---|---|
| Qwen3.5-9B `max_position_embeddings` = **262,144**, plain rope (theta 1e7), no YaRN | models/q9-h-mtp4/config.json |
| attention layers: 8 target + 1 MTP = 9 layers × 4 KV heads × K,V × 144 B (NVFP4) = **10.4 KB/token** | config + log ("kv cache group sizes" ×4, 3 padding layers) |
| real pool cost incl. GDN state blocks and padding: **~11.4 KB/token** | measured: 1.40 GiB → 132,008 tok, 1.75 GiB → 164,776 tok |
| GPU after CUDA context: 7.27 GiB free = weights 4.9 + KV 1.40 + graphs 0.11 + **~0.86 GiB activations/workspace/margin** | startup log 01:02 |

262,144 tokens × 11.4 KB ≈ **2.8 GiB of KV pool, against 1.40 GiB today.** The earlier 9 KiB/token figure left out
the MTP layer's KV and the hybrid-allocator overhead, so the gap is bigger than previously thought.

## 2. Where the memory can come from

### Tier A: zero intelligence change (gets to roughly 200K)
| lever | frees | effort / status |
|---|---|---|
| **A1. `vllm_cpuvision`**: vision weights in pinned host RAM | **+0.35 GiB** (measured: the KV budget went from 1.40 to 1.75 GiB) | built; the GPU image path is broken ("duct register register"). Debug on CPU first, then retest |
| **A2. MTP drafter KV as a sliding window** (e.g. 2K tokens): only the draft layer; the target still attends to all 256K | **~0.3 GiB at 256K**: 1 of 9 attention layers; also removes the 3 padding layers | new plugin. Outputs can't change (the target verifies every draft). Long-range acceptance may dip a little, so measure it |
| **A3. Trim measured headroom**: measure peak `torch.cuda` memory on the worst case (130K prefill + 2 max-size images); possibly also max-num-batched-tokens 2048→1536 | *estimate* 0.1–0.25 GiB | GPU-window measurement. Keep a margin for lazy CUDA module loads (one OOM'd prod on 11-29) |

A1+A2+A3 → KV ≈ 1.95 GiB at ~10.1 KB/token (8 layers) ≈ **~200K tokens**, with identical answers.

### Tier B: the last ~0.5 GiB to 262,144 (pick one)
| lever | frees | speed | intelligence | effort |
|---|---|---|---|---|
| **B1. Host-RAM KV tail**: tokens beyond ~200K live in pinned RAM; partial attention is merged with the GPU part (HGCA-style) | as much as needed (6 GiB RAM available) | unchanged below ~200K; past that, PCIe 5.0 x8 (~25 GB/s) adds ~20 ms/step → *est.* 35–40 tok/s | **unchanged** (exact attention) | high: allocator + attention plugin |
| **B2. ~3.5-bpw MLP weights** (trellis/vector quant, EXL3/QTIP-style) instead of NVFP4 (4.5 bpw) | ~0.55 GiB | **+10–15% decode everywhere** (fewer bytes per step) | **risk**: needs the KL harness vs today's 0.0216 plus think_check; likely measurable | very high: quantizer + decode GEMV + prefill GEMM plugin |

Recommendation: **B1**, because it keeps intelligence exact and only slows the rare >200K request. B2 is the
only item on this page that makes everything faster, but it touches the weights, which the user has ruled
against twice.

MTP k=2 (+10–21% decode, measured) needs ~2% more pool on top; budget for it in Tier A.

## 3. Intelligence at 256K
- **Native length.** 256K is inside the trained range, so no rope scaling is needed.
- **`kv-cache-dtype: nvfp4_4over6` (new in this vLLM).** Same bytes and same layout as nvfp4, and the same XQA
  decode kernel; it's listed in FlashInfer `supported_kv_cache_dtypes`. Each 16-value block picks a max/6 or max/4
  scale by squared error (Four Over Six, arXiv 2512.02010). The only extra cost is at KV write time. 4-bit KV
  error adds up over 256K, so this is the cheapest fidelity gain available. **A/B first:** KL harness,
  RULER@128K, think_check, decode speed.
- **`vllm_kvrot`** (Hadamard) is still untested on real activations; run it in the same window.

## 4. Speed at 256K: the physics
- **Short and normal chats:** no change. Attention cost follows the actual context, not max-model-len.
- **Decode with 256K actually in context:** each step reads ~2.6 GB of KV plus 5.2 GB of weights.
  - 130K measured 82.9 tok/s, so 256K is *est.* **55–65 tok/s**.
  - Full attention can't avoid this. Only sparse attention reads less.
  - **Quest-style page selection** (per-page min/max key summaries, top-k pages per KV head) could bring
    long-context decode back to ~110 tok/s. It is approximate, though, so it needs a RULER/passkey gate and stays opt-in.
  - vLLM's built-in HiSparse offload only works with models that ship a learned sparse indexer (deepseek_v32,
    kimi_k3), so not Qwen3.5.
- **Time to first token:** 65K 30.8 s, 120K 71 s (passkey), 130K 118 s (random). Extrapolated, 256K is **~4–8 min**.
  This is the speed users would actually feel.
  - (a) **Prefill attention:** SageAttention-style low-precision kernels (INT8/FP8 QK·PV, or SageAttention3 FP4,
    reported 5× FA2 on an RTX 5090, sm_120). The quadratic part dominates at 256K. Prefill only, so gate on KL.
  - (b) **Prefill GEMMs:** FP8 activations × FP4 weights on sm_120 block-scaled tensor cores, replacing
    Marlin's BF16 dequant path for big chunks. Decode keeps Marlin. Whether a CUTLASS sm_120 kernel supports
    mixed FP8×FP4 is **unverified**.
  - Check that the gateway/WebUI timeouts allow an ~8 min TTFT before advertising 256K.

## 5. Checked and ruled out
- **JAX / XLA / Pallas** (asked again 11-30; rejected 11-30 earlier).
  - The 256K limit is VRAM bytes and memory bandwidth. A different compiler changes neither.
  - Our hot kernels already run at 85–93% of peak (Marlin, lm_head) and 73% (XQA).
  - JAX has no paged NVFP4-KV attention, no Marlin-class W4A16 GEMV, no GDN kernels and no MTP serving
    stack for sm_120, so moving would mean rebuilding everything vLLM gives us.
- **TurboQuant 3-bit KV** (`turboquant_k3v4_nc` / `turboquant_3bit_nc`): +10.6% / +20.6% perplexity by vLLM's own
  docstring. `turboquant_4bit_nc` is no smaller than NVFP4; `turboquant_k8v4` is bigger.
- **`octave_k3v3*`:** ROCm-only backend.
- **`int4_per_token_head`:** one scale per 256 values, much coarser than NVFP4's per-16 FP8 scales.
- **Sliding-window / DuoAttention on target layers:** only 8 global-attention layers carry all long-range
  recall in this hybrid, so it would cut long-document intelligence.
- **`--cpu-offload-gb` for weights:** streams weights over PCIe on every step, so it slows every request.
- **Bigger FlashInfer workspace savings:** serve.sh already trims it from 394 to 128 MiB.

## 6. Proposed order
1. **GPU window, ~40 min (stand-in covers users):** nvfp4_4over6 A/B + kvrot A/B, worst-case activation-peak
   measurement, and a cpuvision retest after the CPU-side image fix.
2. **Build `vllm_mtpswa`** (A2) on CPU, then ship a **~192–200K config** via `rollout.py` with
   `longctx_check` at ~190K and the usual think_check gate.
3. **Decide Tier B** (B1 host tail recommended), then 262,144.
4. **Separately:** prefill-attention kernel for TTFT, Quest sparse decode (opt-in), MTP k=2.

Sources: [Four Over Six](https://arxiv.org/abs/2512.02010), [SageAttention3](https://arxiv.org/abs/2505.11594),
[HGCA hybrid GPU-CPU attention](https://arxiv.org/html/2507.03153v1),
[vLLM HiSparse offloading](https://vllm.ai/blog/2026-09-08-glm53-part1-hybrid-sparse-offloading),
[vLLM tiered KV offloading](https://vllm.ai/blog/2026-09-10-tiered-kv-offloading).

## 7. Update 2026-11-30 02:30, after the 01:36 deployment (kernels + MTP k=2 + cpuvision v2)
The budget moved, so here it is again from the live startup log:
- **Live now:** KV 1.60 GiB → **147,570 tokens at k=2 = 11,642 B/token**.
  - The attention pool has 9 layers: 8 target + 1 MTP.
  - The 3 padding layers are in the GDN groups, not the attention group, so A2 saves 1/9 of each token's cost, not 1/3.
- **A1 (cpuvision) is spent.** Its 408 MiB is what let k=2 fit; k=2 without it OOMed at 01:21.
- **A3 headroom is small.** The OOM config ran at 1.43 GiB KV; today's 1.60 GiB has ~0.23 GiB more free room than that,
  which the stress gate proved. Realistic trim: ≤0.1 GiB, accepted only if `stress_check` passes.

| step | KV budget | B/token | max context | intelligence |
|---|---|---|---|---|
| today | 1.60 GiB | 11,642 | 147K (128K served) | — |
| + A2 MTP-drafter sliding-window KV | 1.60 | 10,348 | ~166K | unchanged (target verifies every draft) |
| + A3 trim (if stress passes) | ~1.70 | 10,348 | **~176K** | unchanged |
| + B1 host-RAM KV tail (~86K tokens, ~0.83 GiB pinned RAM) | 1.70 GPU + 0.83 host | — | **262,144** | unchanged (exact attention) |

So **256K with zero intelligence change means building B1** (and A2). A2 + A3 alone stop at ~176K.

Things that don't change outputs but are still worth confirming:
- **Long-context fidelity of 4-bit KV.** Measure RULER/passkey at 128K → 176K → 256K, and A/B `nvfp4_4over6`
  (same bytes, better scales).
- **Gateway timeout:** httpx read timeout is None, so a multi-minute TTFT isn't cut off there. Open WebUI's
  client timeout still needs checking.

## 8. A3 (trim headroom) checked 2026-11-30 03:00: NOT possible now
Every hard measurement says production has no spare VRAM, so there is nothing to trim:
| moment | torch allocated | free | reserved but unallocated |
|---|---|---|---|
| 01:21 OOM (k=2, KV 1.43, no cpuvision) | 6.98 GiB | 6.5 MiB | 123 MiB |
| 02:30 OOM (**production**, KV 1.60, 2,048-token prefill chunk of an 11K chat) | 6.78 GiB (+96 MiB asked) | 86.5 MiB | 244 MiB (fragmented) |
| 02:55 `chat_replay_check` on -es (expandable_segments) | — | **55 MiB** after replay (gate: >= 160) | — |
Plus 13 warning-only allocator OOMs (cache freed and retried) logged today.
- **What A3 needs first:** a deployed OOM fix that passes `chat_replay_check` with margin. The candidates are the Boston-session
  rollout (`-1k` / `-b1k`: 1,024-token prefill chunks) and/or A2 with a smaller KV budget at the same 131,072 tokens.
- **Whatever headroom shows up above 160 MiB after replay can then go to the KV pool, and only that.**
- **Order:** OOM fix → re-measure the replay margin → A3 = margin − 160 MiB (expected ~0 to 0.15 GiB).
- **KL (held-out, partial window 02:58):** production nvfp4 KV = **0.0242 / top-1 95.4%**, vs 0.0216 with FP8 KV. The
  4-bit KV costs a little, which makes the `nvfp4_4over6` A/B worth finishing.

## 9. Status 2026-11-30 04:36: 180K LIVE (A2 + A3), quality boosters dead
- **A2 shipped**, and it is faster at long context (64K decode 155 vs 115 tok/s).
- **A3 shipped at +0.15 GiB.** +0.20 failed the replay floor.
- nvfp4_4over6: no sm_120 backend. kvrot: no KL gain.
- **Remaining to 262,144:** ~0.83 GiB more KV equivalent (≈ 82K tokens at 10.35 KB/token). Without a bigger GPU, that
  needs B1 (host-RAM KV tail: exact, slower only past ~180K) or something that costs quality.
