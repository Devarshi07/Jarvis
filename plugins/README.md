# Kernel and injection inventory

Check this list before writing a new kernel or patch, so nothing gets written twice. Last audited: 2026-11-30.

## How injection works here
- Every plugin is a vLLM **general plugin**: an entry point under `vllm.general_plugins` in its `pyproject.toml`.
- Each plugin is installed editable into `envs/vllm` (`uv pip install --python envs/vllm/bin/python --no-deps -e plugins/<name>`).
- vLLM calls `register()` in every process (API server and engine core).
- Most plugins patch with a `_PostImport` meta-path hook, so the target module is patched right after vLLM imports it. `vllm_lowmem` imports its targets directly instead.
- Switches go in `config/<config>.env`, which `scripts/serve.sh` sources. They travel with `rollout.py`.
- No vLLM or FlashInfer source files are edited in site-packages.
- The audit found no other kernels anywhere under `~`, including `~/venvs/vllm`, an older unused venv.
- **Import hooks:** several plugins may hook the same module (bagemv and cpuvision both hook `gpu_worker`). `_PostImport.find_spec` carries a re-entrancy guard (`_busy`); without it, two hooks recurse forever at startup. Regression test: `plugins/tests_plugin_coexistence.py` (all plugins on, real vLLM imports).
- **Logging:** name plugin loggers `vllm.plugins.<name>`. vLLM only installs handlers on `vllm.*`, so a top-level logger's INFO lines are dropped. That's why `vllm_lowmem`'s lines never show in the journal.

## Ours

| Plugin | Switch | Live in prod? | Patches | What it does | Status (GPU-tested 2026-11-30 unless noted) |
|---|---|---|---|---|---|
| `vllm_lowmem` | on by default (`VLLM_LOWMEM_DISABLE=1` / `VLLM_LOWMEM_CPU_EMBED=0`) | **yes** | `qwen3_5.nvidia.mtp`, `qwen3_5.nvidia.model` | MTP drafter vocab layers built on `meta` (no ~3.8 GiB transient copy); 9B input embeddings (1.9 GiB BF16) in pinned host RAM via UVA | in production since day 1; the 9B doesn't fit without it |
| `vllm_fp4attn` | `VLLM_FP4ATTN=1` | no | wraps `flashinfer_xqa_batch_decode_with_kv_cache` | **Triton split-KV decode kernel** over the NVFP4 paged KV cache (replaces XQA) | Correct on the GPU (10/10, agrees with XQA), but **XQA is 13-28% faster** at every length / batch (128K: 471 vs 603 us per layer; XQA ~73% of peak). **Keep off.** |
| `vllm_kvrot` | `VLLM_KVROT=1` | no | `Qwen3NextAttention.__init__` (wraps `attn.forward`) | Hadamard rotation of q/k/v/out so 4-bit KV loses less (plain torch matmuls) | CPU-exact; not GPU-tested; benefit unproven (128K NVFP4 already passes the quality gate) |
| `vllm_cpuvision` | `VLLM_CPU_VISION=1` | **yes** (since 2026-11-30 01:36) | `gpu_worker.Worker.load_model` (wraps each vision unit's forward) | Vision tower weights (432 MiB) in pinned host RAM, streamed per unit into one 38 MiB GPU buffer; **frees 408 MiB VRAM** (KV 1.40 -> 1.60 GiB, which is what lets k=2 fit) | **v2 fixed 2026-11-30.** v1 gave garbage images. v2 refills via forward wrappers (not pre-hooks), skips shared tensors, and **self-checks at load** (probe image before vs after, bit-identical, else auto-restore). GPU: diff 0.0, 6/6 smoke, 5-image check identical to no-plugin. |
| `vllm_bagemv` | `VLLM_BAGEMV=1` | **yes** (since 2026-11-30 01:03) | `gpu_worker.Worker.load_model` (wraps each `*.in_proj_ba` forward) | **Triton split-K GEMM** for GDN `in_proj_ba` (BF16 64x4096, 24 layers) at M <= 16; cuBLAS fallback otherwise | CPU 22/22; live, with drafthead: speed probe 130.4 vs 116.1 tok/s at k=1 |
| `vllm_drafthead` | `VLLM_DRAFTHEAD_VOCAB=$ROOT/config/drafthead-vocab-32k.json` | **yes** (since 2026-11-30 01:03) | `MTPSpeculator.load_draft_model` (drafter instance's `compute_logits` / `get_top_tokens`) | **Trimmed MTP lm_head**: 32K most frequent tokens (97.5% held-out coverage) via vLLM's INT4 g32 Marlin path; full-width -inf scatter; load-time self-check vs full head (rel err 3.2e-4, 72 MiB) | CPU 14/14; live: acceptance 90.7% at k=1 (91.3% before), 87.1% at k=2 |
| `vllm_mtpswa` | `VLLM_MTP_SWA=4096` | **yes** (since 2026-11-30 04:21) | `Attention.__init__` (drafter prefix `mtp.layers.N.self_attn.attn` only) | **Sliding-window KV for the MTP drafter layer only** (target layers keep full attention; the target verifies every draft) | CPU 9/9. GPU: pool +12% (147,570 -> 165,804 at 1.60 GiB), Spec-Bench same as base, **64K decode 155 vs 115 tok/s**, acceptance 2.38 vs 2.36. Enabled 180K context with A3 |

Hand-written GPU kernels:
- `vllm_fp4attn/vllm_fp4attn/kernel.py` (CUDA-graph safe; slower than XQA, off):
  - `_dequant_nvfp4`: branch-free E2M1 + E4M3 dequant
  - `_fp4_decode_split_kernel`: flash-decoding
  - `_fp4_decode_combine_kernel`
- `vllm_bagemv/vllm_bagemv/kernel.py`:
  - `_splitk_partial`: grid (N/BLOCK_N, SPLIT_K), fp32 partials
  - `_splitk_reduce`: fixed-order sum, deterministic

`vllm_drafthead` adds no new GPU kernel. It reuses vLLM's Marlin on fewer rows.

Vocab lists for `vllm_drafthead` come from `plugins/vllm_drafthead/build_vocab.py`, which counts 39M tokens of UltraChat/GSM8K/HumanEval/MMLU-Pro plus half the calibration set:
- `config/drafthead-vocab-32k.json`: 97.50% coverage
- `config/drafthead-vocab-48k.json`: 98.99% coverage

Not a serving plugin: `config/quant/quantize_qwen35.py:register_qwen35_gdn_fusion()` patches llm-compressor at quantization time. It gives `in_proj_qkv` and `in_proj_z` one shared NVFP4 global scale.

## Stock kernels production runs on (vLLM 0.34 / FlashInfer 0.7.3; not ours)
| Path | Kernel | Measured 2026-11-30 (decode, 1 user, `logs/window/profile-xqa`) |
|---|---|---|
| NVFP4 weight GEMMs (body, MTP head) | `MarlinNvFp4LinearKernel` (weight-only FP4, BF16 math) | 85% of decode GPU time; **~85% of the 448 GB/s peak**: little left to gain |
| INT4 g32 lm_head | `MarlinLinearKernel` | 1.37 ms per call at **93% of peak**; runs on the target pass AND every draft pass |
| GDN `in_proj_ba` (BF16 64x4096) | cuBLAS `cutlass_80_wmma ... 16x16_128x1`, **4 CTAs** | 65 us per call, overlapped on vLLM's aux stream; slows the concurrent qkvz Marlin GEMM 70 -> 92 us (~0.5 ms per step) |
| Attention decode (NVFP4 KV, MTP) | FlashInfer XQA | 0.2% at short context; 9.4% at 60K context |
| Attention prefill | FlashInfer FA2 NVFP4 | prefill only |
| Gated DeltaNet | FlashInfer GDN prefill; CUDA `gdn_decode_post_conv_mtp`; Triton conv1d update | ~1.5% |
| Norms / act / misc | flashinfer fused_add_rmsnorm, vllm act_and_mul, ... | ~3% combined, ~210 kernels per graph replay |
| Vision attention | FLASH_ATTN | — |

Related findings:
- **Not available here:** vLLM's own CuTe-DSL skinny GEMM (`use_skinny_gemm`) only has plans for sm_121 (DGX Spark), not sm_120.
- **No effect:** torch.compile (`VLLM_USE_BREAKABLE_CUDAGRAPH=0`). vLLM says the model is unsupported, and speed was unchanged.
- **Known runtime JIT spike:** `store_cache_checkpoints_kernel` (Triton) compiles on first use, not in warmup.

## Production since 2026-11-30 01:36: `config/candidate-q9h-128k-fast-mtp2-cpuvis.yaml` (+ `.env`)
- Plugins: bagemv + drafthead + cpuvision. MTP k=2, KV 1.60 GiB, 128K context.
- Gates passed:
  - speed probe **148.5 tok/s** (116.1 on this morning's config)
  - acceptance 87.1%
  - think_check 22/24 correct, 2/24 loops (limit is 2; k=1 run had 0/24; FP8 reference 3/24)
  - vision 4/5 (same as without plugins)
  - stress (3 x 7.2K prompts + image, 2 rounds)
  - 120K passkey 2/2
- Rollback: `scripts/rollout.py rollback` goes to candidate-q9h-128k-fast (k=1, 130 tok/s).
- k=2 **without** cpuvision (KV 1.43 GiB) OOMed under 3 concurrent requests (01:21) and auto-rolled back. Don't retry that.

## Candidates not written yet (ranked by measured payoff)
- **Fused GDN decode step** (conv1d update + post-conv + gating + add-RMSNorm): ~3% of step time is small kernels, so the realistic gain is ~1-2%.
- **Long-prompt TTFT** (130K prompt: 118 s p50): not profiled yet. Needs a prefill profile first.
- **Custom W4A16 GEMV to replace Marlin:** skip (Marlin is at ~85% of peak, so at most ~5% gain).
