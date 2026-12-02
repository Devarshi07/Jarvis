#!/usr/bin/env python3
"""vllm_drafthead CPU tests (the GPU path is covered by the plugin's load-time self-check).

    envs/vllm/bin/python plugins/vllm_drafthead/tests/test_drafthead.py [--model models/q9-h-mtp4]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from vllm_drafthead import load_vocab, read_rows, scatter_full  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=str(ROOT / "models/q9-h-mtp4"))
ap.add_argument("--vocab", default=str(ROOT / "config/drafthead-vocab-32k.json"))
a = ap.parse_args()
fails = 0


def check(name, ok, detail=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    fails += not ok


# 1. read_rows on the real checkpoint == safetensors' own slicing, for INT32 and BF16 tensors.
from safetensors import safe_open  # noqa: E402

index = json.loads((Path(a.model) / "model.safetensors.index.json").read_text())["weight_map"]
probe = [0, 1, 17, 1000, 151643, 248044, 248319]
for key in ("lm_head.weight_packed", "lm_head.weight_scale"):
    got = read_rows(a.model, key, probe)
    with safe_open(str(Path(a.model) / index[key]), "pt") as f:
        sl = f.get_slice(key)
        ref = torch.cat([sl[i:i + 1] for i in probe])
    check(f"read_rows {key} {tuple(got.shape)} {got.dtype}", got.dtype == ref.dtype and torch.equal(got, ref))

# 2. vocab file: sorted unique, K multiple of 64, covers specials.
v = load_vocab(a.vocab)
ids = v["ids"]
check(f"vocab {Path(a.vocab).name}: K={v['k']}, coverage {100 * v['coverage_heldout']:.2f}%",
      len(ids) == v["k"] and ids == sorted(set(ids)) and max(ids) < 248320)
for tok in (248044, 248045, 248046, 248068, 248069):  # <|endoftext|>, <|im_start|>, <|im_end|>, <think>, </think>
    check(f"special id {tok} kept", tok in set(ids))
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as t:
    json.dump({"k": 3, "ids": [5, 3, 1]}, t)
try:
    load_vocab(t.name)
    check("rejects unsorted / K not multiple of 64", False)
except ValueError:
    check("rejects unsorted / K not multiple of 64", True)

# 3. Scatter + greedy: the drafted token is the best kept token, with exact token ids.
torch.manual_seed(0)
V, H, K = 4096, 64, 512
W = torch.randn(V, H)
keep = torch.sort(torch.randperm(V)[:K]).values
x = torch.randn(9, H)
full = x @ W.t()
small = x @ W[keep].t()
sc = scatter_full(small, keep, V)
check("scatter keeps values on kept ids", torch.equal(sc[:, keep], small))
mask = torch.ones(V, dtype=torch.bool)
mask[keep] = False
check("scatter is -inf elsewhere", bool(torch.isneginf(sc[:, mask]).all()))
expect = keep[full[:, keep].argmax(-1)]
check("greedy draft == best kept token", torch.equal(sc.argmax(-1), expect))
inside = torch.isin(full.argmax(-1), keep)
check("when the true argmax is kept, the draft is unchanged",
      torch.equal(sc.argmax(-1)[inside], full.argmax(-1)[inside]), f"{int(inside.sum())}/9 rows inside")
check("scatter dtype preserved (bf16)", scatter_full(small.bfloat16(), keep, V).dtype == torch.bfloat16)

print(f"\n{'ALL PASS' if not fails else f'{fails} FAILED'}")
sys.exit(1 if fails else 0)
