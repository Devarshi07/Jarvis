#!/usr/bin/env python3
"""Quality-first quantization of Qwen3.5 (dense, multimodal) for vLLM on an 8 GB GPU.

One script builds every variant in the plan by flags:

  --weights   decoder Linear scheme: nvfp4a16 (FP4 weights, 16-bit activations, default),
              nvfp4 (W4A4), w4a16 (INT4 g128), w4a16g32 (INT4 g32)
  --algo      rtn (data-free round-to-nearest) or gptq (error-correcting, needs calibration)
  --gdn       Gated DeltaNet projections (in_proj_qkv / in_proj_z / out_proj): 4bit | 8bit | bf16
  --lm-head   fp8 (data-free FP8 weight-only W8A16, default) | bf16
  --vision    fp8 (data-free FP8 per-channel, applied after calibration; default) | bf16
  --kv        fp8 (calibrated FP8 KV-cache scales, default) | none
  --keep8     file of exact module names to keep at 8-bit (from the sensitivity scan)
  --untie     give a tied-embedding model (0.8B/2B/4B) its own lm_head, like the 9B

Always kept in BF16: embed_tokens (served from host RAM by the vllm_lowmem plugin),
GDN in_proj_a / in_proj_b (tiny), norms, the vision patch embed, and the MTP head (copied
from the source checkpoint unchanged, as RedHat does; transformers does not load it).

Example (0.8B dry run):
  envs/quant/bin/python config/quant/quantize_qwen35.py \
      --model models/qwen3.5-0.8b-bf16 --out models/q35-0.8b-dryrun --untie --calib 64
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

LANG = r"model\.language_model\.layers\.\d+\."
PATTERNS = {
    "mlp": re.compile(LANG + r"mlp\.(gate|up|down)_proj$"),
    "attn": re.compile(LANG + r"self_attn\.(q|k|v|o)_proj$"),
    "gdn": re.compile(LANG + r"linear_attn\.(in_proj_qkv|in_proj_z|out_proj)$"),
    "lm_head": re.compile(r"^lm_head$"),
    "vision": re.compile(r"^model\.visual\.(blocks\.\d+\.(attn\.(qkv|proj)|mlp\.linear_fc[12])|merger\.linear_fc[12])$"),
}
W4_PRESET = {"nvfp4a16": "NVFP4A16", "nvfp4": "NVFP4", "w4a16": "W4A16"}


def w4_scheme(kind: str) -> dict | str:
    if kind == "w4a16g32":
        return {"weights": {"num_bits": 4, "type": "int", "symmetric": True,
                            "strategy": "group", "group_size": 32}}
    return W4_PRESET[kind]


def preset_dict(name_or_dict) -> dict:
    """Expand a preset name into its scheme dict so we can attach explicit targets."""
    if isinstance(name_or_dict, dict):
        return dict(name_or_dict)
    from compressed_tensors.quantization.quant_scheme import PRESET_SCHEMES
    return {k: (v.model_dump(mode="json") if hasattr(v, "model_dump") else v)
            for k, v in PRESET_SCHEMES[name_or_dict].items()}


def classify(model, args, keep8: set[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {"w4": [], "w8": [], "fp8": []}
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        if name in keep8:
            groups["w8"].append(name)
        elif PATTERNS["mlp"].search(name) or PATTERNS["attn"].search(name):
            groups["w4"].append(name)
        elif PATTERNS["gdn"].search(name):
            if args.gdn != "bf16":
                groups["w4" if args.gdn == "4bit" else "w8"].append(name)
        elif PATTERNS["lm_head"].search(name):
            pass  # quantized data-free after saving (see inject_fp8); never in oneshot
        elif PATTERNS["vision"].search(name):
            # Never inside oneshot: text-only calibration never runs the vision tower, so
            # llm-compressor leaves its scales as NaN (found on the 0.8B: garbage image
            # answers). --vision fp8 is applied data-free after saving instead.
            groups["fp8"].append(name)
    return groups


FP8_WEIGHT_ONLY = {"weights": {"num_bits": 8, "type": "float", "symmetric": True,
                               "strategy": "channel", "dynamic": False},
                   "input_activations": None}


def inject_fp8(src: Path, out: Path, names: dict[str, str], group: str, weight_only: bool,
               filename: str) -> None:
    """Data-free FP8 (E4M3) per-output-channel quantization of layers kept out of oneshot.

    names maps the module name to use as a config target -> the BF16 source tensor name.
    Written in the compressed-tensors "float-quantized" layout RedHat's FP8 checkpoints use
    (weight fp8 + weight_scale bf16 [out,1]). weight_only=True gives W8A16-FP8 (16-bit
    activations, Marlin FP8 in vLLM); False gives FP8_DYNAMIC (per-token FP8 activations).
    Used for the vision tower (text-only calibration never runs it, so llm-compressor left
    NaN scales) and the lm_head (its 1.9 GiB weight + logits OOM the sequential pipeline)."""
    srcmap = {v: k for k, v in names.items()}
    fp8: dict[str, torch.Tensor] = {}
    for f in sorted(src.glob("*.safetensors")):
        with safe_open(f, "pt") as s:
            for k in s.keys():
                if k in srcmap:
                    w = s.get_tensor(k).float()
                    scale = (w.abs().amax(dim=1, keepdim=True) / 448.0).clamp(min=1e-12)
                    base = srcmap[k]
                    fp8[f"{base}.weight"] = (w / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    fp8[f"{base}.weight_scale"] = scale.to(torch.bfloat16)
    assert len(fp8) == 2 * len(names), f"found {len(fp8) // 2} of {len(names)} weights for {group}"
    wanted = {f"{n}.weight" for n in names}
    # Drop the BF16 copies the main save wrote, so each tensor exists exactly once.
    idx_path = out / "model.safetensors.index.json"
    idx = json.loads(idx_path.read_text())
    for shard in sorted({idx["weight_map"][k] for k in wanted if k in idx["weight_map"]}):
        with safe_open(out / shard, "pt") as s:
            keep = {k: s.get_tensor(k) for k in s.keys() if k not in wanted}
        save_file(keep, str(out / shard), metadata={"format": "pt"})
    save_file(fp8, str(out / filename), metadata={"format": "pt"})
    for k in wanted:
        idx["weight_map"].pop(k, None)
    for k in fp8:
        idx["weight_map"][k] = filename
    idx_path.write_text(json.dumps(idx, indent=2))
    cfg_path = out / "config.json"
    cfg = json.loads(cfg_path.read_text())
    scheme = dict(FP8_WEIGHT_ONLY) if weight_only else preset_dict("FP8_DYNAMIC")
    # vLLM names the lm_head "language_model.lm_head" inside the multimodal wrapper; a regex
    # target matches both namings.
    targets = ["re:.*lm_head$" if n == "lm_head" else n for n in names]
    qc = cfg["quantization_config"]
    qc["config_groups"][group] = {**scheme, "targets": targets, "format": "float-quantized"}
    # llm-compressor lists every Linear it left unquantized in `ignore`, which wins over targets.
    qc["ignore"] = [n for n in qc.get("ignore", []) if n not in set(names)]
    cfg_path.write_text(json.dumps(cfg, indent=2))
    print(f"{group}: {len(names)} Linear layers -> FP8 per-channel, "
          f"{'weight-only' if weight_only else 'dynamic activations'} (data-free)")


def register_qwen35_gdn_fusion() -> None:
    """Teach llm-compressor that vLLM packs Qwen3.5's in_proj_qkv + in_proj_z into one
    `in_proj_qkvz` GEMM. Packed NVFP4 layers must share one global scale; llm-compressor
    0.15 lists Kimi's delta-attention packing but not Qwen3.5/Qwen3-Next's, so without
    this the two halves get different global scales and vLLM decodes one of them wrong
    (found on the 0.8B dry run: KL 0.27 vs the BF16 model)."""
    from llmcompressor.observers import fused_mappings as fm

    mapping = fm.FusedMapping("in_proj_qkvz", ("in_proj_qkv", "in_proj_z"))
    if mapping not in fm.FUSED_MODULE_MAPPINGS:
        fm.FUSED_MODULE_MAPPINGS = fm.FUSED_MODULE_MAPPINGS + (mapping,)
        fm.FUSED_MODULE_NAMES = frozenset(fm.FUSED_MODULE_NAMES | set(mapping.names))


def calibration_dataset(tokenizer, n: int, seq_len: int, path: str | None):
    from datasets import Dataset, load_dataset

    if path:  # JSONL from scripts/make_calibration.py ({"input_ids"}) or {"messages": [...]}
        rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()][:n]
        if rows and "input_ids" in rows[0]:
            ids = [r["input_ids"][:seq_len] for r in rows]
            return Dataset.from_dict({"input_ids": ids, "attention_mask": [[1] * len(x) for x in ids]})
        convs = [r["messages"] for r in rows]
    else:
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split=f"test_sft[:{n}]")
        convs = [r["messages"] for r in ds]
    texts = [tokenizer.apply_chat_template(c, tokenize=False) for c in convs]
    enc = tokenizer(texts, max_length=seq_len, truncation=True, padding=False)
    return Dataset.from_dict({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})


def copy_mtp_and_finalize(src: Path, out: Path, untied: bool = False) -> None:
    """Copy the BF16 MTP head + processor files from the source checkpoint; mark mtp ignored."""
    tensors = {}
    for f in sorted(src.glob("*.safetensors")):
        with safe_open(f, "pt") as s:
            for k in s.keys():
                if k.startswith("mtp."):
                    tensors[k] = s.get_tensor(k)
    if tensors:
        save_file(tensors, str(out / "model_mtp.safetensors"), metadata={"format": "pt"})
        idx_path = out / "model.safetensors.index.json"
        if idx_path.exists():
            idx = json.loads(idx_path.read_text())
        else:  # single-file save: build an index so vLLM sees both files
            idx = {"metadata": {}, "weight_map": {}}
            with safe_open(out / "model.safetensors", "pt") as s:
                for k in s.keys():
                    idx["weight_map"][k] = "model.safetensors"
        for k in tensors:
            idx["weight_map"][k] = "model_mtp.safetensors"
        idx_path.write_text(json.dumps(idx, indent=2))
    cfg_path = out / "config.json"
    cfg = json.loads(cfg_path.read_text())
    if untied:  # llm-compressor's resave_config restores the original top-level flag
        cfg["tie_word_embeddings"] = False
        cfg.setdefault("text_config", {})["tie_word_embeddings"] = False
    qc = cfg.get("quantization_config", {})
    if "re:^mtp.*" not in qc.get("ignore", []):
        qc.setdefault("ignore", []).append("re:^mtp.*")
    cfg_path.write_text(json.dumps(cfg, indent=2))
    for name in ("chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json",
                 "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                 "generation_config.json"):
        if (src / name).exists() and not (out / name).exists():
            shutil.copy2(src / name, out / name)
    print(f"copied {len(tensors)} MTP tensors (BF16) and processor files")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="nvfp4a16", choices=["nvfp4a16", "nvfp4", "w4a16", "w4a16g32"])
    ap.add_argument("--algo", default="rtn", choices=["rtn", "gptq"])
    ap.add_argument("--gdn", default="4bit", choices=["4bit", "8bit", "bf16"])
    ap.add_argument("--lm-head", default="fp8", choices=["fp8", "bf16"])
    ap.add_argument("--vision", default="fp8", choices=["fp8", "bf16"])
    ap.add_argument("--kv", default="fp8", choices=["fp8", "none"])
    ap.add_argument("--keep8", help="file with one module name per line to keep at W8A16")
    ap.add_argument("--untie", action="store_true")
    ap.add_argument("--calib", type=int, default=128, help="calibration samples")
    ap.add_argument("--calib-path", help="JSONL calibration conversations (default: ultrachat)")
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--offload-folder", help="disk offload folder for models larger than RAM")
    ap.add_argument("--log-error", action="store_true", help="log per-layer quantization error")
    ap.add_argument("--dry-groups", action="store_true", help="print the layer groups and exit")
    args = ap.parse_args()

    from transformers import AutoProcessor, AutoTokenizer, Qwen3_5ForConditionalGeneration

    src, out = Path(args.model), Path(args.out)
    if args.offload_folder:
        # Models bigger than RAM (the 9B is 18 GiB BF16 vs 16 GB RAM): compressed-tensors'
        # offloaded loading keeps what fits in CPU RAM (reserving 5 GB for everything else)
        # and puts the rest in the disk offload folder; the sequential pipeline then onloads
        # one decoder layer at a time to the GPU.
        from llmcompressor.utils.dev import load_context

        with load_context(Qwen3_5ForConditionalGeneration, load_mtp=False):
            model = Qwen3_5ForConditionalGeneration.from_pretrained(
                src, dtype=torch.bfloat16, device_map="auto_offload",
                offload_folder=args.offload_folder)
    else:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(src, dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(src)
    processor = AutoProcessor.from_pretrained(src)

    if args.untie:
        emb = model.get_input_embeddings().weight
        model.lm_head.weight = torch.nn.Parameter(emb.detach().clone(), requires_grad=False)
        model.config.tie_word_embeddings = False
        model.config.text_config.tie_word_embeddings = False

    keep8 = set(Path(args.keep8).read_text().split()) if args.keep8 else set()
    groups = classify(model, args, keep8)
    print({k: len(v) for k, v in groups.items()})
    if args.dry_groups:
        for k, v in groups.items():
            print(k, v[:6], "..." if len(v) > 6 else "")
        return

    # vLLM looks the lm_head up as "language_model.lm_head" inside the multimodal wrapper,
    # so an exact "lm_head" target never matches there; a regex matches both names.
    groups = {k: ["re:.*lm_head$" if n == "lm_head" else n for n in v] for k, v in groups.items()}

    config_groups = {}
    if groups["w4"]:
        config_groups["w4"] = {**preset_dict(w4_scheme(args.weights)), "targets": groups["w4"]}
    if groups["w8"]:
        config_groups["w8"] = {**preset_dict("W8A16"), "targets": groups["w8"]}
    kv_scheme = ({"num_bits": 8, "type": "float", "strategy": "tensor", "dynamic": False,
                  "symmetric": True} if args.kv == "fp8" else None)

    from llmcompressor import oneshot
    from llmcompressor.modifiers.gptq import GPTQModifier
    from llmcompressor.modifiers.quantization import QuantizationModifier

    register_qwen35_gdn_fusion()
    Modifier = GPTQModifier if args.algo == "gptq" else QuantizationModifier
    extra = dict(dampening_frac=0.05, actorder="static") if args.algo == "gptq" else {}
    recipe = Modifier(config_groups=config_groups, ignore=["re:.*embed_tokens$"],
                      kv_cache_scheme=kv_scheme, **extra)

    needs_data = args.algo == "gptq" or kv_scheme is not None or args.weights == "nvfp4"
    ds = calibration_dataset(tokenizer, args.calib, args.seq_len, args.calib_path) if needs_data else None
    # Calibration only needs the decoder layers' activations. llm-compressor's sequential
    # pipeline keeps modules outside the traced subgraphs on the GPU for the whole run and
    # executes the 1.9 GiB lm_head on every sample, which OOMs 8 GB for the 9B. Swap the
    # vision tower and lm_head for no-op stubs during calibration and restore them after.
    real_visual, real_head = model.model.visual, model.lm_head
    model.model.visual, model.lm_head = torch.nn.Identity(), torch.nn.Identity()
    oneshot(
        model=model,
        processor=processor,
        recipe=recipe,
        dataset=ds,
        num_calibration_samples=args.calib,
        max_seq_length=args.seq_len,
        sequential_targets=["Qwen3_5DecoderLayer"],
        log_sequential_error=args.log_error,
        tie_word_embeddings=True,  # skip oneshot's untie step (we untie ourselves; lm_head is stubbed)
    )
    model.model.visual = real_visual
    if args.lm_head == "bf16":
        model.lm_head = real_head
    # else: keep the stub through save_pretrained. The FP8 lm_head is injected from the
    # source weights afterwards, and llm-compressor's save-time _retie_embeddings would
    # otherwise compare (and, for an untied copy of a tied model, silently re-tie) the head.
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, save_compressed=True)
    processor.save_pretrained(out)
    copy_mtp_and_finalize(src, out, untied=args.untie)
    if args.vision == "fp8":
        inject_fp8(src, out, {n: f"{n}.weight" for n in groups["fp8"]}, "fp8_vision",
                   weight_only=False, filename="model_vision_fp8.safetensors")
    if args.lm_head == "fp8":
        head_src = "model.language_model.embed_tokens.weight" if args.untie else "lm_head.weight"
        inject_fp8(src, out, {"lm_head": head_src}, "fp8_lm_head",
                   weight_only=True, filename="model_lm_head_fp8.safetensors")
    size = sum(f.stat().st_size for f in out.glob("*.safetensors")) / 2**30
    print(f"saved {out} ({size:.2f} GiB of safetensors)")


if __name__ == "__main__":
    main()
