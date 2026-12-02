#!/usr/bin/env python3
"""Re-quantize the "tail" of a finished Qwen3.5 checkpoint, data-free, from the BF16 source.

  --head  nvfp4a16 | w4a16g32 | fp8   lm_head scheme (fp8 = W8A16-FP8 weight-only)
  --mtp   fp8 | nvfp4a16 | bf16       MTP drafter Linear layers (drafter precision changes
                                      only the speculative acceptance rate, never the output)

Writes a new checkpoint dir (hard-linking unchanged shards) so the original stays intact.
Uses llm-compressor's model_free_ptq on a staging folder that holds only the tensors being
re-quantized, then splices them in and merges the quantization config groups.

Example:
  envs/quant/bin/python config/quant/requant_tail.py --src models/qwen3.5-9b-bf16 \
      --ckpt models/q9-b-gdn4 --out models/q9-c --head nvfp4a16 --mtp fp8
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

MTP_LINEAR_SUFFIXES = (".q_proj.weight", ".k_proj.weight", ".v_proj.weight", ".o_proj.weight",
                       ".gate_proj.weight", ".up_proj.weight", ".down_proj.weight")
SCHEMES = {"nvfp4a16": "NVFP4A16", "fp8": "FP8_WEIGHT_ONLY",
           "w4a16g32": {"weights": {"num_bits": 4, "type": "int", "symmetric": True,
                                    "strategy": "group", "group_size": 32}}}


def scheme_obj(kind: str):
    from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
    from compressed_tensors.quantization.quant_scheme import PRESET_SCHEMES

    if kind == "fp8":
        return dict(weights=QuantizationArgs(num_bits=8, type="float", symmetric=True,
                                             strategy="channel", dynamic=False))
    spec = SCHEMES[kind]
    if isinstance(spec, str):
        return dict(PRESET_SCHEMES[spec])
    return {k: QuantizationArgs(**v) for k, v in spec.items()}


def read_tensors(src: Path, want) -> dict[str, torch.Tensor]:
    out = {}
    for f in sorted(src.glob("*.safetensors")):
        with safe_open(f, "pt") as s:
            for k in s.keys():
                if want(k):
                    out[k] = s.get_tensor(k)
    return out


def quantize_stage(tensors: dict[str, torch.Tensor], groups: dict[str, tuple[str, list[str]]]):
    """Run model_free_ptq on just these tensors. groups: name -> (scheme kind, targets)."""
    from compressed_tensors.quantization import QuantizationConfig, QuantizationScheme
    from llmcompressor.entrypoints.model_free import model_free_ptq

    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR_STAGE", "models")) as tmp:
        stage, outdir = Path(tmp, "stage"), Path(tmp, "out")
        stage.mkdir()
        save_file(tensors, str(stage / "model.safetensors"), metadata={"format": "pt"})
        (stage / "config.json").write_text(json.dumps({"architectures": ["Stage"]}))
        cfg = QuantizationConfig(config_groups={
            name: QuantizationScheme(targets=targets, **scheme_obj(kind))
            for name, (kind, targets) in groups.items()})
        model_free_ptq(str(stage), str(outdir), config=cfg, max_workers=1, device="cpu")
        qtensors = read_tensors(outdir, lambda k: True)
        qcfg = json.loads((outdir / "config.json").read_text())["quantization_config"]
    return qtensors, qcfg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="BF16 source checkpoint")
    ap.add_argument("--ckpt", required=True, help="finished quantized checkpoint")
    ap.add_argument("--out", required=True)
    ap.add_argument("--head", choices=list(SCHEMES))
    ap.add_argument("--mtp", choices=["fp8", "nvfp4a16", "bf16"], default="bf16")
    args = ap.parse_args()
    src, ckpt, out = Path(args.src), Path(args.ckpt), Path(args.out)

    # 1) new checkpoint dir: hard links for every file (we replace, never modify in place)
    out.mkdir(parents=True, exist_ok=False)
    for f in ckpt.iterdir():
        if f.is_file():
            os.link(f, out / f.name)
    idx_path, cfg_path = out / "model.safetensors.index.json", out / "config.json"
    idx = json.loads(idx_path.read_text())
    cfg = json.loads(cfg_path.read_text())
    qc = cfg["quantization_config"]

    groups, tensors, drop_prefixes, new_file = {}, {}, [], "model_tail.safetensors"
    if args.head:
        src_name = "lm_head.weight" if any("lm_head.weight" in k for k in idx["weight_map"]) or True else None
        t = read_tensors(src, lambda k: k == "lm_head.weight")
        if not t:  # tied source model: the head is the embedding table
            t = {"lm_head.weight": read_tensors(src, lambda k: k.endswith("embed_tokens.weight")).popitem()[1]}
        tensors.update(t)
        groups["tail_lm_head"] = (args.head, ["re:.*lm_head$"])
        drop_prefixes.append("lm_head.")
        qc["config_groups"].pop("fp8_lm_head", None)
    if args.mtp != "bf16":
        t = read_tensors(src, lambda k: k.startswith("mtp.") and (k.endswith(MTP_LINEAR_SUFFIXES) or k == "mtp.fc.weight"))
        tensors.update(t)
        groups["tail_mtp"] = (args.mtp, sorted(k[: -len(".weight")] for k in t))
        drop_prefixes += [k[: -len("weight")] for k in t]  # e.g. "mtp.fc."
        qc["ignore"] = [n for n in qc.get("ignore", []) if n != "re:^mtp.*" and n not in groups["tail_mtp"][1]]
        # keep the MTP norms etc. unquantized
        qc["ignore"].append("re:^mtp\\..*norm.*")
    if not groups:
        raise SystemExit("nothing to do (pass --head and/or --mtp)")

    qtensors, stage_qc = quantize_stage(tensors, groups)

    # 2) drop the replaced tensors from their shards (rewrite only shards that contain them)
    def replaced(k: str) -> bool:
        return any(k.startswith(p) for p in drop_prefixes)

    for shard in sorted({v for k, v in idx["weight_map"].items() if replaced(k)}):
        with safe_open(out / shard, "pt") as s:
            keep = {k: s.get_tensor(k) for k in s.keys() if not replaced(k)}
        (out / shard).unlink()  # break the hard link before writing
        if keep:
            save_file(keep, str(out / shard), metadata={"format": "pt"})
    idx["weight_map"] = {k: v for k, v in idx["weight_map"].items() if not replaced(k)}
    idx["weight_map"] = {k: v for k, v in idx["weight_map"].items() if (out / v).exists()}

    # 3) add the re-quantized tensors and merge the config groups
    save_file(qtensors, str(out / new_file), metadata={"format": "pt"})
    for k in qtensors:
        idx["weight_map"][k] = new_file
    idx_path.unlink()
    idx_path.write_text(json.dumps(idx, indent=2))
    for name, group in stage_qc["config_groups"].items():
        qc["config_groups"][name] = group
    cfg_path.unlink()
    cfg_path.write_text(json.dumps(cfg, indent=2))
    size = sum(f.stat().st_size for f in out.glob("*.safetensors")) / 2**30
    print(f"tail re-quantized: {list(groups)} -> {out} ({size:.2f} GiB of safetensors)")


if __name__ == "__main__":
    main()
