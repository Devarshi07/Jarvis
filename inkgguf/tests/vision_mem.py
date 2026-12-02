"""Peak VRAM of the host-RAM vision encoder on one image (default 1280x1280), per stage."""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from vllm.config import VllmConfig, set_current_vllm_config
with set_current_vllm_config(VllmConfig()):
    from vllm.models.inkling2.nvidia.vision import Inkling2VisionEncoder
    from vllm_inkgguf import vision as V
cfg = json.load(open(os.path.join(os.path.dirname(__file__), "../../models/inkling-2-mini-inkgguf/config.json")))
side = int(os.environ.get("SIDE", "1280")); n_img = int(os.environ.get("N", "1"))
torch.set_default_device("cuda")
with set_current_vllm_config(VllmConfig()):
    enc = Inkling2VisionEncoder(cfg["vision_config"], 2304)
torch.set_default_device("cpu")
moved = V.offload(enc)
for p in enc.parameters():
    if p.device.type == "cuda": p.data.normal_(0, 0.02)
    else: p.data.normal_(0, 0.02)
torch.cuda.synchronize(); torch.cuda.empty_cache()
g = side // 40
pix = torch.rand(n_img * g * g, 40, 40, 3, device="cuda").to(torch.bfloat16) * 255
grid = torch.tensor([[1, g, g]] * n_img)
base = torch.cuda.memory_allocated()
for it in range(3):
    torch.cuda.reset_peak_memory_stats(); t = time.time()
    out = enc(pix, grid); torch.cuda.synchronize()
    dt = time.time() - t
print(f"moved {moved/2**20:.0f} MiB to host; VRAM params {sum(p.numel()*p.element_size() for p in enc.parameters() if p.device.type=='cuda')/2**20:.1f} MiB")
print(f"{n_img}x{side}px -> out {tuple(out.shape)}; peak above baseline {(torch.cuda.max_memory_allocated()-base)/2**20:.0f} MiB; {dt*1e3:.0f} ms")
