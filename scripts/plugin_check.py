#!/usr/bin/env python3
"""Rollout gate: the opt-in vLLM plugins a config enables really are active, and drafting still works.

    envs/vllm/bin/python scripts/plugin_check.py --expect bagemv drafthead [--min-accept 0.70]

Checks, against the llm-vllm instance started most recently (journal since its last "Started"):
  * each expected plugin logged its activation line (a plugin that failed to install falls back
    silently to stock vLLM, which is safe but means the config isn't what it claims);
  * no plugin logged a failure / fallback ("install failed", "Triton path failed", "disagrees");
  * the speculative-decoding acceptance rate on this server (from /metrics, so it covers the
    gate traffic that ran before this check) is >= --min-accept. A wrong token mapping in a
    trimmed draft head would show up here as a collapse, not as wrong answers.
Exit 0 = pass, 1 = fail.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import urllib.request

ACTIVE = {
    "bagemv": r"vllm_bagemv: split-K Triton GEMM on (\d+) in_proj_ba layers",
    "drafthead": r"vllm_drafthead: MTP drafter uses a (\d+)-token lm_head",
    "cpuvision": r"vllm_cpuvision: (\d+) vision units -> host RAM",
    "mtpswa": r"vllm_mtpswa: \S*mtp\.layers\.\d+\.self_attn\.attn gets a (\d+)-token sliding window",
}
# cpuvision must also have passed its load-time self-check (otherwise it restores and frees nothing).
EXTRA = {"cpuvision": r"vllm_cpuvision: self-check passed"}
FAILURES = r"vllm_(bagemv|drafthead|fp4attn|kvrot|cpuvision|mtpswa): .*(failed|disagrees|not eligible|inactive)"


def journal_since_start() -> str:
    out = subprocess.run(["journalctl", "--user", "-u", "llm-vllm", "-b", "--no-pager", "-o", "cat"],
                         capture_output=True, text=True, check=False).stdout
    idx = out.rfind("Started llm-vllm.service")
    return out[idx:] if idx >= 0 else out


def metric(text: str, name: str) -> float:
    vals = [float(m.group(1)) for m in re.finditer(rf"^{re.escape(name)}{{[^}}]*}} ([0-9.eE+-]+)$", text, re.M)]
    return sum(vals)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expect", nargs="+", choices=sorted(ACTIVE), required=True)
    ap.add_argument("--min-accept", type=float, default=0.70)
    ap.add_argument("--url", default="http://127.0.0.1:8000/metrics")
    a = ap.parse_args()

    log = journal_since_start()
    ok = True
    for name in a.expect:
        m = re.search(ACTIVE[name], log)
        print(f"  {name}: {'active (' + m.group(1) + ')' if m else 'NOT ACTIVE'}")
        ok &= m is not None
        if name in EXTRA and not re.search(EXTRA[name], log):
            print(f"  {name}: self-check line missing")
            ok = False
    for m in re.finditer(FAILURES, log, re.I):
        line = log[max(0, m.start() - 0):log.find(chr(10), m.start())]
        print(f"  plugin problem: {line[:200]}")
        ok = False

    text = urllib.request.urlopen(a.url, timeout=10).read().decode()
    drafted = metric(text, "vllm:spec_decode_num_draft_tokens_total")
    accepted = metric(text, "vllm:spec_decode_num_accepted_tokens_total")
    if drafted < 200:
        print(f"  acceptance: only {drafted:.0f} drafted tokens so far; not enough to judge")
        ok = False
    else:
        rate = accepted / drafted
        print(f"  acceptance: {rate:.1%} ({accepted:.0f}/{drafted:.0f}), need >= {a.min_accept:.0%}")
        ok &= rate >= a.min_accept
    print("plugin_check:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
