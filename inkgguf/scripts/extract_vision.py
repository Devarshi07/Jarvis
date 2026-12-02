"""Write models/inkling-2-mini-inkgguf/vision.safetensors: the vision encoder (model.visual.*, 607 MiB
bf16) of the NVFP4 checkpoint, unchanged. Needed for images (IMAGES > 0 in scripts/serve-inkgguf.sh);
vllm_inkgguf/vision.py keeps these weights in pinned host RAM."""
import os

from safetensors import safe_open
from safetensors.torch import save_file

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../models"))
SRC = f"{ROOT}/inkling-2-mini-nvfp4/model-00001-of-00001.safetensors"
DST = f"{ROOT}/inkling-2-mini-inkgguf/vision.safetensors"
out = {}
with safe_open(SRC, "pt") as f:
    for k in f.keys():
        if k.startswith("model.visual."):
            out[k] = f.get_tensor(k).contiguous()
save_file(out, DST, metadata={"format": "pt", "source": "inkling-2-mini-nvfp4 model.visual.*"})
print(f"{len(out)} tensors, {sum(t.numel() * t.element_size() for t in out.values()) / 2**20:.0f} MiB -> {DST}")
