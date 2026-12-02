"""Build models/inkling-2-mini-inkgguf: config/tokenizer + the original's small tensors (bf16/fp32).

Dropped (served from the GGUF file instead): routed experts, attention projections,
unembed; and the vision tower / MTP drafter (text-only, no DSpark yet).
"""
import json, os, re, shutil, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models"))
SRC = f"{ROOT}/inkling-2-mini-nvfp4"
DST = f"{ROOT}/inkling-2-mini-inkgguf"
DROP = re.compile(
    r"(\.mlp\.experts\.)|(\.attn\.(wq_du|wr_du|gate_attn|wk_dv|wv_dv|wo_ud)\.weight$)"
    r"|(^model\.llm\.unembed\.)|(^model\.visual\.)"
)
os.makedirs(DST, exist_ok=True)
for name in os.listdir(SRC):
    if name.endswith(".safetensors") or name in ("files.txt", "model.safetensors.index.json", "README.md", ".gitattributes"):
        continue
    s, d = os.path.join(SRC, name), os.path.join(DST, name)
    if os.path.isdir(s):
        shutil.copytree(s, d, dirs_exist_ok=True)
    else:
        shutil.copy2(s, d)
keep, total = {}, 0
with safe_open(f"{SRC}/model-00001-of-00001.safetensors", "pt") as f:
    for k in f.keys():
        if DROP.search(k):
            continue
        t = f.get_tensor(k)
        keep[k] = t.contiguous()
        total += t.numel() * t.element_size()
save_file(keep, f"{DST}/model.safetensors", metadata={"format": "pt"})
print(f"kept {len(keep)} tensors, {total / 2**20:.1f} MiB -> {DST}")
# Open WebUI's gateway sends only enable_thinking: the patched template maps false -> effort "none"
shutil.copy2(os.path.join(os.path.dirname(__file__), "../model/chat_template.jinja"), f"{DST}/chat_template.jinja")
print("chat template: inkgguf/model/chat_template.jinja; images: run scripts/extract_vision.py")
