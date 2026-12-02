# vllm-fp4attn: opt-in Triton decode for the NVFP4 KV cache

A drop-in replacement for vLLM's XQA decode kernel, used only when the KV cache is
`nvfp4` (the 128K candidates). Prefill, the KV write and all other paths are unchanged.
Calls it can't handle fall through to XQA: ragged batches, non-causal draft masks, sinks,
sliding window, non-NVFP4 KV, and row-count mismatches. If the Triton path ever raises, the
plugin logs it once and uses XQA for the rest of the process.

| File | Purpose |
|---|---|
| `vllm_fp4attn/kernel.py` | Triton split-KV kernel + combine kernel, `nvfp4_paged_decode()` |
| `vllm_fp4attn/__init__.py` | vLLM plugin; wraps the XQA call when `VLLM_FP4ATTN=1` (lazy import hook) |
| `tests/test_kernel.py` | kernel vs fp32 reference: CPU via the Triton interpreter (tol 1e-4), or `--cuda` (tol 1e-2) |
| `tests/test_wrapper.py` | routing: when Triton is used and when it must fall back to XQA |
| `bench.py` | GPU: agreement with XQA on real quantized K/V, then speed A/B inside CUDA graphs |

## Status
- Installed editable into `envs/vllm` (entry point `vllm_fp4attn:register`). **Inert unless `VLLM_FP4ATTN=1`.**
- CPU: kernel 10/10 cases pass at ~1e-6 error (HND/NHD, MTP q_len 1-3, GQA 4 and 8, page 16/64,
  padding rows, 1-64 splits, block_n 16-64). Wrapper routing 9/9.
- An independent review (2026-11-29) confirmed the masking, scale and format semantics against the XQA
  and FlashInfer sources. Its 8 findings are fixed: mask check, row-count guard, fallback on error,
  NHD default, bench mask shape, page-size advice, bench agreement check, test tolerance.
- **Not yet run on the GPU**, so speed is unknown. XQA is a tuned CUDA kernel, so expect at best a
  small win at long context. Defaults: block_n 32 (35 KB shared memory, 2 CTAs/SM), 4 warps.

## Page size
vLLM's hybrid allocator uses 1024-token blocks for this model, but FlashInfer views them as
**64-token kernel pages**. That is what XQA and this kernel see, so `bench.py --page 64` (the
default) is right. Don't use the 1024 from the startup log.

## Running it
GPU tests run inside a GPU window (users on the stand-in): `scripts/window_128k.sh kernel`
runs `test_kernel.py --cuda` and the bench sweep. End-to-end: the `cpuvis` stage serves the
128K config with and without `VLLM_FP4ATTN=1` and compares Spec-Bench and 128K decode.
Keep the kernel only if it wins end-to-end.

To enable it for a config, put `VLLM_FP4ATTN=1` in `config/<config>.env` (read by `serve.sh`).

## Removing it
Unset `VLLM_FP4ATTN` (instant), or remove it entirely:
`uv pip uninstall --python envs/vllm/bin/python vllm-fp4attn` and delete this folder.
