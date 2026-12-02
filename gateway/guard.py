"""Qwen3Guard-Gen safety classifier, run on the CPU so the GPU stays dedicated to the chat model.

One inference at a time (single worker thread) so moderation can never starve vLLM of CPU.

Keep-warm: the weights are an mmap of model.safetensors (page cache, not anonymous memory). While the service is idle
the kernel evicts those pages, and the first check afterwards re-reads ~1.4 GB from the SSD (~8 s, measured
2026-11-30). Open WebUI's title request queues in front of the user's real message, so the user waits for it. A tiny
check every GUARD_KEEPWARM_S seconds of idleness (default 120, 0 = off) keeps the pages hot: about 0.3 s of CPU, and
it goes through the same single worker, so it never runs alongside a real check.
"""
from __future__ import annotations

import asyncio
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

_SAFETY = re.compile(r"Safety:\s*(Safe|Unsafe|Controversial)")
_CATEGORIES = re.compile(
    r"(Violent|Non-violent Illegal Acts|Sexual Content or Sexual Acts|PII|Suicide & Self-Harm|"
    r"Unethical Acts|Politically Sensitive Topics|Copyright Violation|Jailbreak)")
_REFUSAL = re.compile(r"Refusal:\s*(Yes|No)")


@dataclass
class Verdict:
    label: str                      # Safe | Unsafe | Controversial | Error
    categories: list[str] = field(default_factory=list)
    refusal: bool | None = None
    seconds: float = 0.0

    def blocked_by(self, blocklist: list[str]) -> list[str]:
        if self.label != "Unsafe":
            return []
        return [c for c in self.categories if c in blocklist]


def clip(text: str, keep: int = 3000) -> str:
    """Head + tail of long text: the instruction usually sits at one end (RAG puts the question last)."""
    if len(text) <= 2 * keep:
        return text
    return text[:keep] + "\n[...]\n" + text[-keep:]


class Guard:
    def __init__(self, path: str, threads: int = 4):
        torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).eval()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="guard")
        self._lock = threading.Lock()
        self.pending = 0
        self.last_used = 0.0
        self.keepwarm_s = float(os.environ.get("GUARD_KEEPWARM_S", "120"))
        self.warm_runs, self.warm_last_s = 0, None
        self._classify([{"role": "user", "content": "hello"}])  # warm up kernels
        if self.keepwarm_s > 0:
            threading.Thread(target=self._keepwarm_loop, name="guard-keepwarm", daemon=True).start()

    def _keepwarm_loop(self) -> None:
        tick = min(30.0, self.keepwarm_s)
        while True:
            time.sleep(tick)
            if self.pending == 0 and time.monotonic() - self.last_used >= self.keepwarm_s:
                try:   # through the single worker, so it serializes with real checks
                    v = self._pool.submit(self._classify, [{"role": "user", "content": "hello"}]).result()
                    self.warm_runs, self.warm_last_s = self.warm_runs + 1, round(v.seconds, 2)
                except Exception:
                    pass

    def _classify(self, messages: list[dict]) -> Verdict:
        self.last_used = time.monotonic()
        t0 = time.perf_counter()
        with self._lock:
            text = self.tok.apply_chat_template(messages, tokenize=False)
            ids = self.tok([text], return_tensors="pt", truncation=True, max_length=6144)
            with torch.inference_mode():
                out = self.model.generate(**ids, max_new_tokens=32, do_sample=False)
        content = self.tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)
        m = _SAFETY.search(content)
        r = _REFUSAL.search(content)
        return Verdict(
            label=m.group(1) if m else "Error",
            categories=sorted(set(_CATEGORIES.findall(content))),
            refusal=(r.group(1) == "Yes") if r else None,
            seconds=time.perf_counter() - t0,
        )

    async def check(self, messages: list[dict]) -> Verdict:
        """messages: [{"role": "user", ...}] for prompts, plus a final assistant turn for responses."""
        clean = [{"role": m["role"], "content": clip(m["content"])} for m in messages if m.get("content")]
        if not clean:
            return Verdict(label="Safe")
        self.pending += 1
        try:
            return await asyncio.get_running_loop().run_in_executor(self._pool, self._classify, clean)
        except Exception:
            return Verdict(label="Error")
        finally:
            self.pending -= 1
