# Inkling-2-Mini on vLLM with 8 GB GGUF weights (RTX 5060 Ti 8 GB)

Runs **thinkingmachines/Inkling-2-Mini** (26.4B MoE, 3.4B active, 3-pass looped core) in **vLLM nightly**
on an 8 GB card, using the quantized weights of **drofn/Inkling-2-Mini-8GB-GGUF** (the llama.cpp
"8 GB" build). Everything lives in `LLM Inference (Copy 1)`; the original stack is untouched.

## How it works

vLLM nightly (0.34.1rc1.dev436) has Inkling 2 support, but only for the 20 GB NVFP4/MXFP8 checkpoint,
which can't fit in 8 GB. vLLM has no GGUF loader any more. The `vllm_inkgguf` plugin (a vLLM general
plugin, installed only into `envs/vllm-nightly`) keeps **all of vLLM's own Inkling 2 code and kernels**
(loop, attention residuals, controllers, relative-bias attention, sconv, KV caches for 48 layer visits,
CUDA graphs, reasoning/tool parsers). It swaps in only the large matrices:

| Weights | Source | Format | Kernel |
|---|---|---|---|
| routed experts gate/up | GGUF | IQ1_S / IQ2_XXS / IQ2_XS (+ per-expert scales) | Triton, `vllm_inkgguf/dp4a.py` (decode), `kernels.py`/`dp4a.py` (prefill) |
| routed experts down | GGUF | Q2_0 | same |
| attention q/r/gate/k/v/out | GGUF | Q4_K | same |
| lm_head | GGUF | IQ4_XS | same |
| token embedding | original checkpoint | bf16, **pinned host RAM via UVA** (0 VRAM) | vLLM's embedding |
| everything small (norms, router, controllers, convs, queries, sinks) | original checkpoint | bf16/fp32 exact | vLLM |

The kernels:
- **Decode** uses llama.cpp-style integer dot products: activations are quantized to int8 per 32
  values, weights are decoded to packed int8 words (one codebook lookup per 8 weights, signs applied
  with byte masks), and `dp4a` does 4 multiply-adds per instruction.
- **Prefill** uses bf16 tensor-core tiles or multi-row dp4a, whichever is faster for each format.

**Correctness:**
- Dequantization of all 6 block types is bit-exact against llama.cpp's `gguf-py`
  (`tests/test_kernels.py`).
- Perplexity on the same text matches llama.cpp running the same GGUF: **2.0792 (vLLM) vs
  2.0786 ± 0.033 (llama.cpp b12622)** (`tests/ppl_vllm.py`).

**4-bit KV cache** (`VLLM_INKGGUF_KV4=1`, `vllm_inkgguf/kv4.py`): Inkling's attention runs on its own
Triton kernels, so vLLM's generic KV quantization doesn't apply. The plugin stores each (token, KV head)
in 144 bytes instead of 256:
- K and V are 4-bit, with one fp16 scale per 32 values (Q4_0-style).
- Before quantization, K and V are rotated by a 128x128 Hadamard matrix, which spreads outlier channels.
  q is rotated the same way inside the attention kernel, and the output is rotated back.
- vLLM's prologue (short conv, K clip, V RMS norm, relative logits) is unchanged. It writes to a bf16
  staging buffer, and a store kernel quantizes that buffer into 112-token pages.
- The attention kernel is vLLM's SM12x relative-bias kernel, reading 4-bit entries.
- Against vLLM's kernel on the same dequantized values, it matches bit-exactly without rotation and
  within bf16 rounding (~0.4%) with it (`tests/test_kv4.py`).
- Perplexity is unchanged: 2.0791 vs 2.0792 at a 512-token window, and 1.2473 vs 1.2458 (+0.12%) at a
  4,096-token window.
- It holds 1.8x the tokens of fp8.

**Expert offload** (`VLLM_INKGGUF_OFFLOAD`): the experts of once-per-token layers (prelude 0-5, coda
18-23) can sit in pinned host RAM.
- **Decode:** the GPU reads them over PCIe 5.0 x8 (~20 GB/s from the kernel), about 1 ms per layer per
  token.
- **Prefill:** they are copied 8 experts at a time into a small VRAM staging buffer with the copy engine
  (full PCIe speed), then the VRAM kernel runs on the copy. That is 2.2x faster prefill than reading
  them directly.
- Loop-core layers (6-17) run 3 times per token and are never offloaded as whole layers.

`cold:X` instead places the X GiB of least-routed experts from *any* layer in RAM. The router rows are
permuted so each layer's hot and cold experts form two contiguous id ranges, and every expert kernel
takes an expert range. It works, and perplexity is unchanged. But which experts are cold depends on the
content: a plan built from document text cut RAM reads by 2.6x on that text, yet caused *more* RAM reads
than whole-layer offload on generated stories and chat. So it is not the default.

**Decode with experts in RAM: expert cache** (`VLLM_INKGGUF_CACHE`, `vllm_inkgguf/ecache.py`):
- **Why it works:** routing has strong temporal locality. Of the experts a token picks in a
  once-per-token layer, 24-60% were picked by the previous token, and 79-89% by one of the last 16.
- **How it works:** each host-RAM layer gets C VRAM slots, managed as a device-side LRU (one small
  kernel), so it replays inside CUDA graphs.
  - Hits are free.
  - Misses are copied from pinned RAM by a kernel doing wide contiguous reads, at about 26 GB/s, the
    link's limit. The direct UVA GEMV reached about 18 GB/s.
  - The VRAM GEMV then runs on the slots.
- **Default:** 9 host layers (prelude 0-2, coda 18-23), 27 slots each, 0.48 GiB. The 2 extra host
  layers pay for the cache, so the KV pool stays above 200K, while PCIe traffic drops from ~118 to
  ~44 MiB per token.
- **Overlap:** cache misses are copied on a side stream while the main stream computes the hits.
  The main stream then computes the misses once their gate/up copy lands, and the down projection
  once its copy lands. Fork and join use events, so this also runs inside CUDA graphs.
  - The copy kernel uses only 4 programs of 4 warps per missed expert. That's enough to saturate
    PCIe (~25 GB/s) and leaves the SMs to the compute kernels.
  - Two rows routed to the same uncached expert in one step are both computed after its copy.
    Before this fix, the second one could read a half-copied slot.
  - Greedy outputs are token-identical to the serial path (`VLLM_INKGGUF_CACHE_OVERLAP=0`).
- **Fallback:** with no cache (`CACHE=0`), host experts are still copied with the same wide reads
  (`vllm_inkgguf/fetch.py`).

**Prefill staging is double-buffered:** the next 8 host experts are copied on a side stream while the
current 8 compute, which makes prefill 15% faster.

**Decode kernel details:**
- **IQ codebooks:** looked up with one 8-byte load per 8 weights.
- **Sign masks:** computed from the 7-bit index (bit 7 is the parity), not looked up. That's 14% faster
  on IQ2_XXS, and bit-identical.
- **Activation quantization:** done inside the GEMVs (bit-identical to the separate kernel), saving
  ~230 launches per token.
- **Local attention:** projections run as one launch that skips the sink columns.

**Several users at once:** for 2-4 decode rows, the 238 MiB output layer is read once for all rows
(1.57x faster at 3 users). Matrices that fit in the 32 MB L2 cache stay faster per row.

## Measured on this machine: 4-bit KV (current default)

128-token prefill chunks, GPU memory utilisation 0.94. Decode speed is single-stream on short
contexts; prefill was measured on a 4K-token prompt; "3 users" is the total for 3 concurrent streams.

| GGUF file | offload | KV pool (tokens) | decode | prefill | 3 users |
|---|---|---|---|---|---|
| 32K (best) | coda:6,prelude:3 + 27-slot expert cache (**default**, 2.5 GiB RAM) | 210K (206.5K when serving 3 users) | **101 tok/s** | 544 tok/s | 158 tok/s (API) |
| 32K (best) | coda:6,prelude:1, no cache (before the decode optimizations) | 218K (212K serving) | 63.7 tok/s | 509 tok/s | 74 tok/s |
| 32K (best) | coda:6 (1.63 GiB RAM) | 194K | 67.6 tok/s | 529 tok/s | 77 tok/s |
| 32K (best) | coda:4 (1.09 GiB RAM) | 131K | | | |
| 64K | coda:6 (1.31 GiB RAM) | 232K | 69.9 tok/s | 555 tok/s | 88 tok/s |
| 64K | coda:4 | 181K | 68.6 tok/s | | 98 tok/s |

The 3-user totals come from a test that profiled the run, so they are a little pessimistic.

Through the API with the default setup (`tests/server_users.py`, `tests/api_test.py`), with a pool
of 206,520 tokens:
- **Concurrent users:** 1 user gets 105.9 tok/s, 2 users get 70.0 tok/s each (132.5 total), and 3 users
  get 55.2 tok/s each (158.2 total).
- **Hidden code at 194,866 tokens:** found. Prefill took 432 s, and decode at that context ran at
  57 tok/s.
- **Other checks:** the reasoning split, streaming (95.6 tok/s) and tool calls work.
- **Perplexity:** unchanged at 2.0791 (512-token window) and 1.2473 (4,096-token window).

Before the decode optimizations (7 host layers, no cache): 65.6 tok/s for 1 user, 27.5 each for 3
users, and 44 tok/s at 195K.

Long contexts decode more slowly than short ones, because every token reads the whole 4-bit cache:
200K tokens x 9.2 KB is about 1.8 GB per token.

Larger prefill chunks are not worth it: with chunk 256 the pool drops from 194K to 168K for +18% prefill
speed, and with chunk 512 it drops to 116K.

## Measured on this machine: fp8 KV (128-token prefill chunks, GPU memory utilisation 0.94)

**Max context** (vLLM's own estimate, from requesting a 1M-token context):

| GGUF file (quality) | no offload | coda:2 | coda:4 | coda:6 |
|---|---|---|---|---|
| 32K (KLD 0.086, top-1 90.6%, PPL 2.079) | 2.4K | 38K | 73K | 108K |
| 48K (KLD 0.104, top-1 89.8%, PPL 2.106) | 24K | 57K | 91K | 122K |
| 64K (KLD 0.130, top-1 88.6%, PPL 2.134) | 45K | 73K | 101K | 131K |

KLD and top-1 are drofn's measurements against the original model. PPL is ours, on `eval/ppl_text.txt`.

**Speed** (single stream; prefill measured on a 4K-token prompt):

| config | decode | prefill |
|---|---|---|
| 32K file, no offload | 113.6 tok/s | 747 tok/s |
| 32K file, coda:2 | 92.5 tok/s | 442 tok/s |
| 32K file, coda:4 | 77.9 tok/s | 310 tok/s |
| 32K file, coda:6 | 68.0 tok/s | 242 tok/s |
| 48K file, no offload | 115.1 tok/s | 730 tok/s |
| 64K file, no offload | 114.5 tok/s | 750 tok/s |

For comparison, drofn measured llama.cpp on an RTX 4060 8 GB at 32K context and about 50 tok/s.

## Run it

```bash
scripts/serve-inkgguf.sh   # best-quality file, 4-bit KV, 200K per request, 3 users, API on 127.0.0.1:8020
GGUF=models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-64K.gguf OFFLOAD=coda:6 scripts/serve-inkgguf.sh  # 232K, faster
GGUF=models/inkling-2-mini-8gb-gguf/Inkling-2-Mini-8GB-64K.gguf OFFLOAD= CTX=80000 scripts/serve-inkgguf.sh  # all in VRAM, fastest
```

The 3 users share the KV pool: any mix of conversations whose lengths add up to the pool fits. Three
conversations that are each 200K tokens long at the same time would need about 600K tokens, which 8 GB
can't hold. Prefix caching is on, so later turns of a conversation only prefill the new tokens.

Thinking effort goes in `"chat_template_kwargs": {"reasoning_effort": "low"}` (`none`, `minimal`,
`low`, `medium`, `high`, `xhigh`). The reasoning comes back separately from the answer, and tool calls
use the `inkling` parser.

### Images (vision)

On by default (`IMAGES=2`; `IMAGES=0` gives the old text-only server with GPU utilisation 0.94).

- **Weights:** `vllm_inkgguf/vision.py` keeps the vision encoder's 607 MiB of bf16 weights in pinned
  host RAM. They are the `model.visual.*` tensors of the NVFP4 checkpoint, extracted unchanged to
  `models/inkling-2-mini-inkgguf/vision.safetensors`.
- **Running an image:** each linear copies its weight to VRAM in 8 MiB column blocks and runs vLLM's
  own sm_120 linear on them. Rows are processed in blocks of 512.
- **Memory:** a 1280x1280 image peaks at 83 MiB of VRAM (142 MiB with 2048-row blocks) and takes about
  0.25 s.
- **GPU budget:** with images on, utilisation is 0.95 instead of 0.94, which gives the encoder's
  profile peak back to the KV pool. The pool is 203,211 tokens (206,520 text-only), and decode speed is
  unchanged: 104 / 70 / 56.7 tok/s for 1 / 2 / 3 users.
- **Image budget:** one token per started 40x40 cell, so a 1568x1045 screenshot is 1,080 tokens,
  more than a 1280x1280 square (1,024). `IMAGE_SIDE=1440` sizes the budget at 1,296 tokens, at a cost
  of ~3.5K pool tokens.
- **Tested:** describing a scene, reading an invoice's number, customer and total, reading a bar
  chart, two images in one message, a 1908x995 screenshot transcription and a 420x3000 list. All passed both directly and through the gateway.

### In Open WebUI (with the production guardrails)

```bash
systemctl --user stop llm-vllm                          # the 8 GB GPU holds one model at a time
systemctl --user start llm-inkling llm-gateway-inkling  # Inkling on :8020, its gateway on :8021
# back to production:
systemctl --user stop llm-inkling llm-gateway-inkling && systemctl --user start llm-vllm
```

- **`llm-inkling`** (`systemd/llm-inkling.service`) runs `scripts/serve-inkgguf.sh`.
- **`llm-gateway-inkling`** (`scripts/gateway-inkling.sh`) runs production's guardrail gateway binary
  with its own root, `gateway-inkling/`. It has the same moderation sidecar, rate limits, audit and
  keys as production.
  - Its policy, `gateway-inkling/gateway/policy.toml`, lifts the request text limit to ~195K tokens
    and uses Inkling's sampling.
  - Its audit log is in `gateway-inkling/logs/`.
- Both units are linked into `~/.config/systemd/user` and are not enabled at boot.
- Open WebUI has a second connection, `http://127.0.0.1:8021/v1`, and the model `inkling-2-mini` is
  Public with Vision on.
  - The Jarvis UI shows the model name as a fixed label, so open a chat with
    `/?model=inkling-2-mini` to use Inkling.
- The gateway only forwards `enable_thinking`. `chat_template.jinja` maps `enable_thinking: false` to
  effort `none` (original in `chat_template.jinja.orig`). Low, Medium and High think at Inkling's
  default effort.
  - Inkling still writes some reasoning even at effort `none`.

## Layout

- `vllm_inkgguf/patches.py`: patches to vLLM's Inkling 2 (experts, attention projections, lm_head,
  UVA embedding, loader, offload).
- `vllm_inkgguf/gguf_tensors.py`: GGUF reader and lossless repack into kernel-friendly arrays.
- `vllm_inkgguf/dp4a.py`: int8 dot-product GEMV (decode) and multi-row dp4a (prefill).
- `vllm_inkgguf/kernels.py`: bf16 tensor-core prefill GEMM and the dequant used for tests.
- `vllm_inkgguf/situ.py`: SiTU activation for GGUF's [gate | up] row order.
- `vllm_inkgguf/kv4.py`: 4-bit KV cache (store kernel, attention kernel, vLLM integration).
- `vllm_inkgguf/ecache.py`: VRAM LRU cache of host-RAM experts for decode.
- `vllm_inkgguf/fetch.py`: wide-read copy of routed host experts (used when the cache is off).
- `scripts/build_slim.py`: builds `models/inkling-2-mini-inkgguf` (config, tokenizer and the
  original's small tensors).
- `tests/`: correctness, perplexity, long-context needle, benchmarks.

## What else was tried (fixed 200K context and quality)

- **Speculative decoding:** not viable here.
  - The DSpark drafter (`mtp.safetensors`) needs about 0.6 GB in bf16, plus a bf16 copy of the
    output layer (0.93 GB), plus its own KV. That would shrink the pool to about 50K.
  - Verifying k tokens of a MoE reads about k times the experts, the same as k users, so a step
    checking 3 drafted tokens costs about as much as 3 tokens decoded one at a time.
- **Static cold-expert placement** (`cold:X`): routing popularity depends on the content, so on chat
  it read more from RAM than whole-layer offload. The LRU cache adapts instead.
- **Larger prefill chunks:** cost far more KV than they gain.
- **Per-layer cache sizes from the trace:** 1% fewer misses than uniform; not worth it.
- **Q2_0 down projection:** neither a word-wise decode (4 int32 loads plus a shift/mask, with a byte
  transpose of the activations) nor 32-byte two-block loads beat the plain byte decode. One was
  slower, the other 4% faster but not bit-identical.
- **GEMV pipelining (`num_stages`) and tile re-tuning:** no gain. The IQ decode is limited by
  arithmetic (IQ2_XXS ~227 GB/s, IQ1_S ~139 GB/s, Q2_0 ~193 GB/s), not by memory latency.
- **Fusing vLLM's small kernels** (`vllm_inkgguf/fuse.py`, off by default, `VLLM_INKGGUF_FUSE=1`):
  - A decode step runs ~1225 kernels: 258 GEMVs, plus vLLM's conv, AttnRes mix, router, loop
    controller and norm kernels (~2.3 ms together).
  - vLLM's native fused conv+mix op has no sm_120 build ("no kernel image").
  - A Triton kernel that does the hidden-stream short conv and the next AttnRes mix in one
    launch is bit-identical to vLLM's two kernels (1,056 of 1,056 calls in
    `tests/test_fuse_small.py`). It removes 86 launches per token, but it is slower: 6.9 us
    against 2.5 + 3.0 us. The two vLLM kernels already overlap through programmatic dependent
    launch (PDL) inside the CUDA graph.
  - The remaining small kernels are latency chains, not launch overhead, so fusing them gives
    no gain. The router (k-group partials + select), the loop controller (pair norm, two bf16
    GEMVs, blend norm) and the KV-store fusions were analysed and dropped for the same reason.
    The only real headroom, in the controller GEMVs (~240 GB/s), would need a different
    reduction order, so the outputs would no longer be identical.
- **Ceiling with these weights:** a token reads about 1.67 GB from VRAM, which takes 4.3 ms at the
  card's ~390 GB/s. vLLM's own attention and norm kernels add ~2.5 ms, and RAM misses add ~1.8 ms.
  That puts the practical ceiling near 110-120 tok/s for one user. Going further would take a
  different quantization: smaller weights at the same quality (e.g. trellis/QTIP-style), which needs
  re-quantizing the original checkpoint.

## Known limits

- Images: at most 2 per request (`IMAGES`). Each may take up to 1,296 tokens (`IMAGE_SIDE=1440`).
  The gateway caps images at 1.64 MP, which is at most about 1,110 tokens, even for wide or tall
  images. Larger images sent straight to :8020 are refused with an encoder-cache error.
- No speculative decoding yet. The DSpark drafter needs about 0.6 GB in bf16.
- Prefill is bound by decoding every expert once per 128-token chunk, plus copying the offloaded
  experts in. A 200K-token prompt takes several minutes to read the first time.
- With experts in host RAM, each extra concurrent user adds its own cache misses. 3 users get about
  53 tok/s each.
- The first request after startup JIT-compiles a few kernels (a one-time delay of a few seconds).
- TP=1 only.
