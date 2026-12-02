#!/usr/bin/env python3
"""Borrow the GPU for experiments while users stay on the CPU stand-in.

    envs/gateway/bin/python scripts/gpu_window.py start --owner "<session>"   # GPU lease, quiet wait, stand-in, drain, stop llm-vllm
    ... run experiments, e.g. scripts/window_128k.sh <stage> or scripts/serve.sh <config> on :8000 ...
    envs/gateway/bin/python scripts/gpu_window.py end      # restart the release, smoke test, users back, lease freed
    envs/gateway/bin/python scripts/gpu_window.py status   # who holds the GPU; exit 0 only while a window is open

Same building blocks as rollout.py (ensure_standby, drain, smoke test). `end` restarts the
ACTIVE release (config/release.env) and only returns users to the GPU once the smoke test
passes; if it fails, the gateway stays in drain (users stay on the stand-in) and it says so.
The gateway stays in "drain" for the whole window, so a test server on :8000 never gets user
traffic. The watchdog leaves a stopped llm-vllm alone.

GPU lease (rollout.py): one rollout or one window at a time. `start` waits for a running rollout or another
open window (--gpu-wait-min), then gives up before touching users. `end` refuses while a live rollout owns
the GPU, since killing :8000 then would wreck its canary (2026-11-30 02:58); --force overrides.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rollout as R  # noqa: E402


def start(a) -> None:
    R.acquire_lease("window", "gpu_window", a.owner, a.gpu_wait_min * 60, own_pid=False)
    try:
        if not a.now:
            R.wait_quiet(a.quiet_secs, a.max_wait_min * 60)
        R.ensure_standby()
        R.drain(a.drain_timeout)
        subprocess.run(["pkill", "-f", "vllm.entrypoints.cli.main serve"], check=False)  # stray test servers
        R.systemctl("stop", "llm-vllm.service")
    except BaseException:
        R.release_lease("window")  # nothing was taken from users (or drain was undone): free the GPU again
        raise
    R.log("GPU WINDOW OPEN: users on the stand-in; llm-vllm stopped. Close with: gpu_window.py end")
    R.history({"event": "gpu_window_start", "owner": a.owner})


def end(a) -> None:
    h = R.lease_holder()
    if h and h["kind"] == "rollout" and not a.force:
        raise R.Abort(f"a rollout owns the GPU ({R.describe(h)}): ending a window now would kill its canary "
                      "server and strand users. Let it finish (it restores users itself), or pass --force.")
    if h is None:  # window opened before the lease existed: hold the GPU while the release restarts
        R.acquire_lease("window", "gpu_window end", a.owner, 0, own_pid=False)
    try:
        subprocess.run(["pkill", "-f", "vllm.entrypoints.cli.main serve"], check=False)
        time.sleep(3)
        rel = R.read_release(R.RELEASE)
        R.ensure_standby()
        R.gw("mode", {"mode": "drain"})
        R.log(f"restarting release {rel['VLLM_CONFIG']} ({rel['VLLM_VENV']})")
        R.systemctl("start", "llm-vllm.service")
        time.sleep(5)
        R.wait_for(lambda: R.healthy(R.VLLM), a.load_timeout, "vLLM loaded and healthy", 3)
        r = R.sh(str(R.ROOT / "envs/vllm/bin/python"), "scripts/smoke_test.py", "--base-url", f"{R.VLLM}/v1",
                 check=False, timeout=900)
        if r.returncode:
            R.log("!! release fails the smoke test; gateway left in DRAIN (users stay on the stand-in)")
            R.log(r.stdout[-2000:])
            raise SystemExit(2)
        R.gw("mode", {"mode": "auto"})
        R.log("GPU WINDOW CLOSED: users are back on the GPU model")
        R.history({"event": "gpu_window_end", "owner": a.owner})
    finally:
        R.release_lease("window")  # a failed end still ends the window: a rollback must be able to run


def status(_a) -> None:
    h = R.lease_holder()
    print(f"GPU lease: {R.describe(h)}" if h else "GPU lease: free")
    raise SystemExit(0 if h and h["kind"] == "window" else 3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    owner = os.environ.get("GPU_OWNER", "")
    s = sub.add_parser("start")
    s.add_argument("--now", action="store_true")
    s.add_argument("--quiet-secs", type=int, default=60)
    s.add_argument("--max-wait-min", type=float, default=30)
    s.add_argument("--drain-timeout", type=float, default=900)
    s.add_argument("--owner", default=owner, help="who opens the window (session name), shown to anyone who finds the GPU busy")
    s.add_argument("--gpu-wait-min", type=float, default=30, help="wait this long for a rollout / other window to finish")
    e = sub.add_parser("end")
    e.add_argument("--load-timeout", type=float, default=900)
    e.add_argument("--owner", default=owner)
    e.add_argument("--force", action="store_true", help="end even while a rollout owns the GPU")
    sub.add_parser("status")
    a = ap.parse_args()
    R.LOG = None
    try:
        {"start": start, "end": end, "status": status}[a.cmd](a)
    except R.Abort as ex:
        R.log(f"aborted: {ex}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
