#!/usr/bin/env python3
"""Zero-disruption rollouts for the GPU model (new quant, new vLLM version, new flags) and the gateway.

One 8 GB GPU holds one copy of the model, so old and new can't run side by side. Instead:

  1. wait for a quiet moment (nobody mid-answer, no request for --quiet-secs)
  2. measure the current model's speed (the baseline the new one must match)
  3. start the CPU stand-in (llm-standby) and put the gateway in "drain": new chats go to the stand-in,
     answers already streaming from the GPU model finish normally
  4. switch config/release.env to the candidate and restart vLLM on it (~1.5 min, users on the stand-in)
  5. canary gate on the candidate, before any user reaches it: smoke test (chat, thinking, streaming,
     tools, JSON, image), a tool-calling sample, and decode speed >= --min-speed x baseline
  6. pass: the gateway sends users to the new model; then a bake period watches real traffic (errors,
     crashes, speed). Any failure, in the gate or the bake, rolls back automatically the same way.

Usage (run from anywhere; uses the gateway venv):
  envs/gateway/bin/python scripts/rollout.py status
  envs/gateway/bin/python scripts/rollout.py deploy config/candidate.yaml [--venv envs/vllm-next] [--now]
  envs/gateway/bin/python scripts/rollout.py rollback          # back to config/release.env.prev
  envs/gateway/bin/python scripts/rollout.py gateway           # restart the gateway on new code, safely
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import httpx
import yaml

ROOT = Path(os.environ.get("LLM_ROOT", Path.home() / "llm-inference"))
RELEASE, PREV = ROOT / "config/release.env", ROOT / "config/release.env.prev"
LOGDIR = ROOT / "logs/rollouts"
ENV = dict(l.split("=", 1) for l in (ROOT / ".env").read_text().splitlines() if "=" in l and not l.startswith("#"))
VLLM, GW, SB = "http://127.0.0.1:8000", "http://127.0.0.1:8001", "http://127.0.0.1:8010"
VKEY, AKEY = ENV["VLLM_API_KEY"], ENV.get("GATEWAY_ADMIN_KEY", "")
LOG = None


class Abort(Exception):
    pass


# ---------------------------------------------------------------- helpers
def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG:
        with LOG.open("a") as f:
            f.write(line + "\n")


def sh(*cmd: str, check: bool = True, timeout: int | None = None) -> subprocess.CompletedProcess:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=ROOT)
    except subprocess.TimeoutExpired as e:  # an Abort triggers the rollback; a raw exception would strand users
        raise Abort(f"{' '.join(cmd)} timed out after {timeout}s") from e
    if check and r.returncode:
        raise Abort(f"{' '.join(cmd)} failed: {r.stderr.strip()[-400:]}")
    return r


def systemctl(*args: str) -> None:
    sh("systemctl", "--user", *args)


def nrestarts() -> int:
    out = sh("systemctl", "--user", "show", "llm-vllm", "-p", "NRestarts", "--value", check=False).stdout.strip()
    return int(out or 0)


def healthy(url: str) -> bool:
    try:
        return httpx.get(f"{url}/health", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False


def wait_for(pred, timeout: float, what: str, every: float = 2) -> None:
    t = time.time()
    while not pred():
        if time.time() - t > timeout:
            raise Abort(f"timed out after {timeout:.0f}s waiting for {what}")
        time.sleep(every)
    log(f"  {what}: ok after {time.time() - t:.0f}s")


def gw_status() -> dict:
    r = httpx.get(f"{GW}/admin/status", headers={"Authorization": f"Bearer {AKEY}"}, timeout=5)
    r.raise_for_status()
    return r.json()


def gw(path: str, body: dict | None = None) -> dict:
    r = httpx.post(f"{GW}/admin/{path}", json=body or {}, headers={"Authorization": f"Bearer {AKEY}"}, timeout=5)
    r.raise_for_status()
    return r.json()


def read_release(path: Path) -> dict:
    return dict(l.split("=", 1) for l in path.read_text().splitlines() if "=" in l and not l.startswith("#"))


def write_release(cfg: str, venv: str) -> None:
    RELEASE.write_text("# Active vLLM release, read by scripts/serve.sh when llm-vllm.service starts.\n"
                       "# Written by scripts/rollout.py (the previous release is in release.env.prev).\n"
                       f"VLLM_CONFIG={cfg}\nVLLM_VENV={venv}\n")


def history(event: dict) -> None:
    LOGDIR.mkdir(parents=True, exist_ok=True)
    with (LOGDIR / "history.jsonl").open("a") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **event}) + "\n")


# ---------------------------------------------------------------- GPU lease
# One owner of the GPU at a time: a rollout (deploy / rollback) or a GPU window (gpu_window.py start ... end).
# Why: 2026-11-30 02:58 a window opened 4 s after a deploy restarted vLLM; the canary then tested the window's
# server, the rollback failed and users sat on the stand-in. A window spans several processes (start exits,
# experiments run, end comes later), so the lease is a file, not a held flock; a short flock only makes
# check-and-take atomic. A rollout's lease names its process and is free once that process is gone; a window's
# lasts until `gpu_window.py end`. Both take it before touching the gateway or vLLM, so waiting never affects users.
LEASE, LEASE_LOCK = ROOT / "logs/gpu_lease.json", ROOT / "logs/gpu_lease.lock"


def _proc_start(pid: int | None) -> str | None:
    """Start time of a running pid (field 22 of /proc/<pid>/stat), or None: pid + start time still identify
    the process if the pid number is reused later."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19] if pid else None
    except (OSError, IndexError):
        return None


def lease_holder() -> dict | None:
    """Who holds the GPU now, or None if it's free (a rollout lease whose process has exited is free)."""
    try:
        h = json.loads(LEASE.read_text())
    except (OSError, ValueError):
        return None
    if h.get("pid") and _proc_start(h["pid"]) != h.get("pid_start"):
        return None
    return h


def describe(h: dict) -> str:
    mins = (time.time() - h.get("since_ts", time.time())) / 60
    return f"{h['kind']} '{h.get('what', '')}' by {h.get('owner') or '?'}, since {h.get('since', '?')} ({mins:.0f} min)"


@contextlib.contextmanager
def _lease_locked():
    LEASE.parent.mkdir(parents=True, exist_ok=True)
    with LEASE_LOCK.open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def acquire_lease(kind: str, what: str, owner: str, wait_s: float, own_pid: bool) -> None:
    """Take the GPU lease, waiting up to wait_s for the current holder; Abort if it stays busy."""
    t0, said = time.time(), False
    while True:
        with _lease_locked():
            h = lease_holder()
            if h is None:
                pid = os.getpid() if own_pid else None
                tmp = LEASE.with_suffix(".tmp")
                tmp.write_text(json.dumps({"kind": kind, "what": what, "owner": owner, "pid": pid,
                                           "pid_start": _proc_start(pid), "since": time.strftime("%H:%M:%S"),
                                           "since_ts": time.time()}) + "\n")
                os.replace(tmp, LEASE)
                log(f"  GPU lease taken: {kind} '{what}'")
                return
        if time.time() - t0 >= wait_s:
            hint = "it is closed with: gpu_window.py end" if h["kind"] == "window" else "let it finish"
            raise Abort(f"GPU busy: {describe(h)}; {hint}")
        if not said:
            log(f"  GPU busy: {describe(h)}; waiting up to {wait_s / 60:.0f} min")
            said = True
        time.sleep(10)


def release_lease(kind: str) -> None:
    """Drop the lease if it's ours: same kind and, for a rollout, this process."""
    with _lease_locked():
        try:
            h = json.loads(LEASE.read_text())
        except (OSError, ValueError):
            return
        if h.get("kind") == kind and h.get("pid") in (None, os.getpid()):
            LEASE.unlink(missing_ok=True)
            log("  GPU lease released")


# ---------------------------------------------------------------- checks
def speed_probe(tokens: int = 400) -> float:
    """Decode tok/s for one streamed answer straight from vLLM (thinking off), like a user's chat.
    Counts real tokens from the usage block: with MTP one SSE chunk can carry several tokens, so counting
    chunks would hide a drop in draft acceptance."""
    model = httpx.get(f"{VLLM}/v1/models", headers={"Authorization": f"Bearer {VKEY}"}, timeout=10).json()["data"][0]["id"]
    body = {"model": model, "stream": True, "max_tokens": tokens, "temperature": 0.7, "top_p": 0.8, "top_k": 20,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": "Write a detailed essay about the history of bridges."}]}
    first, usage = None, None
    with httpx.stream("POST", f"{VLLM}/v1/chat/completions", json=body, timeout=300,
                      headers={"Authorization": f"Bearer {VKEY}"}) as r:
        r.raise_for_status()
        for line in r.iter_lines():
            if not line.startswith("data: {"):
                continue
            obj = json.loads(line[6:])
            usage = obj.get("usage") or usage
            ch = obj.get("choices") or []
            if first is None and ch and (ch[0].get("delta") or {}).get("content"):
                first = time.perf_counter()
    n = (usage or {}).get("completion_tokens", 0)
    return (n - 1) / (time.perf_counter() - first) if first and n > 1 else 0.0


def gate(baseline: float | None, min_speed: float, tool_min: float) -> None:
    """Canary gate: run against the candidate on :8000 before any user is routed to it."""
    py = str(ROOT / "envs/vllm/bin/python")   # test clients only need the openai package
    log("  gate 1/3: smoke test (chat, thinking, streaming, tool call, JSON schema, image)")
    r = sh(py, "scripts/smoke_test.py", "--base-url", f"{VLLM}/v1", check=False, timeout=900)
    log("    " + (r.stdout.strip().splitlines() or ["(no output)"])[-1])
    if r.returncode:
        raise Abort("smoke test failed:\n" + r.stdout[-1500:])
    log("  gate 2/3: tool-calling sample (16 calls)")
    r = sh(py, "scripts/tool_check.py", "--n", "16", check=False, timeout=900)
    for ok, n in re.findall(r"(\d+)/(\d+) correct calls", r.stdout):
        log(f"    {ok}/{n} correct tool calls")
        if int(n) and int(ok) / int(n) < tool_min:
            raise Abort(f"tool calling below {tool_min:.0%}: {ok}/{n}")
    if r.returncode:
        raise Abort("tool check crashed:\n" + r.stderr[-800:])
    log("  gate 3/3: decode speed")
    tps = speed_probe()
    log(f"    {tps:.1f} tok/s (baseline {baseline:.1f})" if baseline else f"    {tps:.1f} tok/s (no baseline)")
    if baseline and tps < min_speed * baseline:
        raise Abort(f"too slow: {tps:.1f} tok/s < {min_speed:.0%} of baseline {baseline:.1f}")


def extra_gates(cmds: list[str]) -> None:
    """Optional extra canary checks (rollout.py deploy --extra-gate "scripts/x.py --flag"). Each runs
    with the vLLM venv's python from ROOT against the candidate on :8000; a nonzero exit fails the gate."""
    import shlex
    py = str(ROOT / "envs/vllm/bin/python")
    for i, cmd in enumerate(cmds, 1):
        log(f"  extra gate {i}/{len(cmds)}: {cmd}")
        r = sh(py, *shlex.split(cmd), check=False, timeout=3600)
        for line in r.stdout.strip().splitlines()[-4:]:
            log("    " + line)
        if r.returncode:
            raise Abort(f"extra gate failed ({cmd}):\n" + (r.stdout + r.stderr)[-1500:])


def preflight(cfg: str, venv: str, allow_rename: bool) -> None:
    c = yaml.safe_load((ROOT / cfg).read_text())
    cur = yaml.safe_load((ROOT / read_release(RELEASE)["VLLM_CONFIG"]).read_text())
    if not (ROOT / str(c["model"])).exists():
        raise Abort(f"model not found: {c['model']}")
    if int(c.get("port", 8000)) != 8000 or c.get("host", "127.0.0.1") != "127.0.0.1":
        raise Abort("candidate must serve on 127.0.0.1:8000 (the gateway's primary)")
    if c.get("served-model-name") != cur.get("served-model-name") and not allow_rename:
        raise Abort(f"served-model-name changes ({cur.get('served-model-name')} -> {c.get('served-model-name')}): "
                    "users' chats and presets point at the old name. Pass --allow-rename if intended.")
    py = ROOT / venv / "bin/python"
    if not py.exists():
        raise Abort(f"no venv at {venv}")
    r = sh(str(py), "-c", "import vllm; print(vllm.__version__)", check=False, timeout=180)
    if r.returncode:
        raise Abort(f"vllm does not import in {venv}: {r.stderr.strip()[-300:]}")
    log(f"  candidate: {cfg} (model {c['model']}), vLLM {r.stdout.strip()} from {venv}")


# ---------------------------------------------------------------- the swap
def ensure_standby() -> None:
    systemctl("start", "llm-standby.service")
    wait_for(lambda: gw_status()["standby"]["healthy"], 180, "CPU stand-in up (gateway sees it)")


def drain(timeout: float) -> None:
    gw("mode", {"mode": "drain"})
    log("  gateway: drain (new chats -> stand-in; in-flight GPU answers finish)")
    try:
        wait_for(lambda: gw_status()["primary"]["inflight"] == 0, timeout, "in-flight GPU answers finished", 1)
    except Abort:
        gw("mode", {"mode": "auto"})
        raise


def restart_on(cfg: str, venv: str, load_timeout: float) -> None:
    write_release(cfg, venv)
    log(f"  release.env -> {cfg} ({venv}); restarting vLLM")
    systemctl("restart", "llm-vllm.service")
    time.sleep(5)
    wait_for(lambda: healthy(VLLM), load_timeout, "vLLM loaded and healthy", 3)


def swap_back(reason: str, load_timeout: float) -> None:
    """Roll back to release.env.prev. Users stay on the stand-in until the old model passes a smoke test."""
    log(f"ROLLBACK: {reason}")
    prev = read_release(PREV)
    ensure_standby()
    gw("mode", {"mode": "drain"})
    restart_on(prev["VLLM_CONFIG"], prev["VLLM_VENV"], load_timeout)
    r = sh(str(ROOT / "envs/vllm/bin/python"), "scripts/smoke_test.py", "--base-url", f"{VLLM}/v1",
           check=False, timeout=900)
    if r.returncode:
        log("!! previous release also fails the smoke test. Gateway left in DRAIN: users stay on the stand-in.")
        log("!! Fix it, then: curl -XPOST 127.0.0.1:8001/admin/mode -d '{\"mode\":\"auto\"}' (admin key)")
        history({"event": "rollback_failed", "reason": reason})
        raise SystemExit(2)
    gw("mode", {"mode": "auto"})
    log(f"rolled back to {prev['VLLM_CONFIG']} ({prev['VLLM_VENV']}); users are on it again")
    history({"event": "rolled_back", "to": prev, "reason": reason})


def wait_quiet(quiet: int, max_wait: float) -> None:
    def ok():
        p = gw_status()["primary"]
        return p["inflight"] == 0 and (p["last_request_s_ago"] is None or p["last_request_s_ago"] >= quiet)
    log(f"waiting for a quiet moment (nobody chatting for {quiet}s; up to {max_wait / 60:.0f} min)")
    wait_for(ok, max_wait, "quiet", 5)


def bake(minutes: float, baseline: float | None) -> None:
    """Watch real traffic on the new release; raise on regressions."""
    gw("reset-stats")
    r0, end, down_since = nrestarts(), time.time() + minutes * 60, None
    log(f"bake: watching real traffic for {minutes:.0f} min (errors, crashes, speed)")
    while time.time() < end:
        time.sleep(15)
        p = gw_status()["primary"]
        if nrestarts() > r0:
            raise Abort("vLLM crashed and restarted during bake")
        down_since = None if p["healthy"] else (down_since or time.time())
        if down_since and time.time() - down_since > 30:
            raise Abort("vLLM unhealthy for >30 s during bake")
        if p["errors"] >= 3 and p["errors"] / max(p["requests"], 1) > 0.10:
            raise Abort(f"error rate {p['errors']}/{p['requests']} (last: {p['last_error']})")
        if baseline and p["tps_p50"] and p["requests"] >= 5 and p["tps_p50"] < 0.7 * baseline:
            raise Abort(f"real-traffic speed {p['tps_p50']:.0f} tok/s < 70% of baseline {baseline:.0f}")
    p = gw_status()["primary"]
    log(f"bake passed: {p['requests']} requests, {p['errors']} errors, median {p['tps_p50']} tok/s")


# ---------------------------------------------------------------- commands
def cmd_status(_a) -> None:
    print("active release:", read_release(RELEASE))
    h = lease_holder()
    print("GPU lease:", describe(h) if h else "free")
    if PREV.exists():
        print("rollback target:", read_release(PREV))
    print(json.dumps(gw_status(), indent=2))
    h = LOGDIR / "history.jsonl"
    if h.exists():
        print("recent rollouts:\n" + "".join(h.read_text().splitlines(keepends=True)[-5:]))


def cmd_deploy(a) -> None:
    cfg, venv = a.config, a.venv
    cur = read_release(RELEASE)
    log(f"DEPLOY {cfg} ({venv}); current {cur['VLLM_CONFIG']} ({cur['VLLM_VENV']})")
    preflight(cfg, venv, a.allow_rename)
    if not a.now:
        wait_quiet(a.quiet_secs, a.max_wait_min * 60)
    baseline = None
    if healthy(VLLM):
        baseline = speed_probe()
        log(f"baseline speed on current release: {baseline:.1f} tok/s")
    ensure_standby()
    drain(a.drain_timeout)
    shutil.copy(RELEASE, PREV)
    t_swap = time.time()
    try:
        restart_on(cfg, venv, a.load_timeout)
        log("canary gate (users are still on the stand-in)")
        gate(baseline, a.min_speed, a.tool_min)
        extra_gates(a.extra_gate)
    except Abort as e:
        swap_back(f"candidate failed: {e}", a.load_timeout)
        history({"event": "deploy_failed", "config": cfg, "venv": venv, "reason": str(e)})
        raise SystemExit(1)
    gw("mode", {"mode": "auto"})
    log(f"PROMOTED: users are on {cfg} (stand-in served for {time.time() - t_swap:.0f}s)")
    try:
        bake(a.bake_min, baseline)
    except Abort as e:
        swap_back(f"bake failed: {e}", a.load_timeout)
        history({"event": "deploy_failed", "config": cfg, "venv": venv, "reason": str(e)})
        raise SystemExit(1)
    history({"event": "deployed", "config": cfg, "venv": venv, "baseline_tps": baseline,
             "standby_secs": round(time.time() - t_swap)})
    log("DONE. The stand-in exits on its own in ~3 min. Rollback any time: scripts/rollout.py rollback")


def cmd_rollback(a) -> None:
    if not PREV.exists():
        raise Abort("no previous release recorded (config/release.env.prev)")
    cur = read_release(RELEASE)
    if not a.now:
        wait_quiet(a.quiet_secs, a.max_wait_min * 60)
    ensure_standby()
    drain(a.drain_timeout)
    swap_back("manual rollback", a.load_timeout)
    # the release we left becomes the new rollback target
    PREV.write_text(f"VLLM_CONFIG={cur['VLLM_CONFIG']}\nVLLM_VENV={cur['VLLM_VENV']}\n")


def cmd_gateway(a) -> None:
    """Restart the gateway on new code. The listening socket is held by systemd (llm-gateway.socket), so
    requests queue instead of failing; we still wait for a moment with nothing in flight.

    Rust gateway (unit runs scripts/gateway-rs.sh): the new build is rust/target/release/llm-gateway; it is
    preflighted with --check, then copied over the live binary rust/bin/llm-gateway just before the restart.
    The guard model lives in llm-guard.service (:8005); it must be healthy or chats fail closed."""
    # The gateway unit Wants=llm-vllm.service: restarting it during a GPU window makes systemd start production
    # vLLM against the window's test server on :8000 (seen 2026-11-30 04:05). Refuse unless told otherwise.
    h = lease_holder()
    if h and not a.now:
        raise Abort(f"GPU lease held ({describe(h)}); restart the gateway after it ends, or pass --now")
    unit = Path.home() / ".config/systemd/user/llm-gateway.service"
    rust = unit.exists() and "gateway-rs.sh" in unit.read_text()
    new_bin, live_bin = ROOT / "rust/target/release/llm-gateway", ROOT / "rust/bin/llm-gateway"
    if rust:
        log("checking the new Rust gateway build parses its policy and loads PDFium")
        r = sh("env", "GATEWAY_API_KEY=x", "VLLM_API_KEY=x", f"LLM_ROOT={ROOT}", str(new_bin), "--check",
               check=False, timeout=60)
        if r.returncode:
            raise Abort("new gateway build fails --check:\n" + (r.stderr or r.stdout)[-1500:])
        if not healthy("http://127.0.0.1:8005"):
            raise Abort("guard sidecar (llm-guard.service, :8005) is not healthy; start it first")
    else:
        log("checking the new gateway code imports and parses its policy")
        r = sh(str(ROOT / "envs/gateway/bin/python"), "-c",
               "import os; os.environ.setdefault('GATEWAY_API_KEY','x'); os.environ.setdefault('VLLM_API_KEY','x'); "
               "import gateway.app", check=False, timeout=120)
        if r.returncode:
            raise Abort("new gateway code fails to import:\n" + r.stderr[-1500:])
    if not a.now:
        def idle():
            s = gw_status()
            return s["primary"]["inflight"] == 0 and s["standby"]["inflight"] == 0
        wait_for(idle, a.max_wait_min * 60, "no answers in flight", 2)
    if rust:
        live_bin.parent.mkdir(exist_ok=True)
        tmp = live_bin.with_suffix(".new")
        shutil.copy2(new_bin, tmp)
        os.replace(tmp, live_bin)   # atomic; the running process keeps its old inode until the restart
    systemctl("restart", "llm-gateway.service")
    wait_for(lambda: healthy(GW) and httpx.get(f"{GW}/health", timeout=3).json().get("guard"), 180, "gateway back")
    history({"event": "gateway_restarted"})


def main() -> None:
    global LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("status")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--now", action="store_true", help="don't wait for a quiet moment")
    common.add_argument("--quiet-secs", type=int, default=120)
    common.add_argument("--max-wait-min", type=float, default=60)
    common.add_argument("--drain-timeout", type=float, default=900)
    common.add_argument("--load-timeout", type=float, default=900)
    common.add_argument("--owner", default=os.environ.get("GPU_OWNER", ""),
                        help="who is rolling out (session name), shown to anyone who finds the GPU busy")
    common.add_argument("--gpu-wait-min", type=float, default=60,
                        help="wait this long for an open GPU window / other rollout before giving up")
    d = sub.add_parser("deploy", parents=[common])
    d.add_argument("config")
    d.add_argument("--venv", default="envs/vllm")
    d.add_argument("--bake-min", type=float, default=15)
    d.add_argument("--min-speed", type=float, default=0.85, help="candidate tok/s must be >= this x baseline")
    d.add_argument("--tool-min", type=float, default=0.9)
    d.add_argument("--allow-rename", action="store_true")
    d.add_argument("--extra-gate", action="append", default=[], metavar="CMD",
                   help="extra canary check run with the vLLM venv python from ROOT; nonzero exit = fail (repeatable)")
    sub.add_parser("rollback", parents=[common])
    g = sub.add_parser("gateway")
    g.add_argument("--now", action="store_true")
    g.add_argument("--max-wait-min", type=float, default=30)
    a = ap.parse_args()
    if a.cmd != "status":
        LOGDIR.mkdir(parents=True, exist_ok=True)
        LOG = LOGDIR / f"{time.strftime('%Y-%m-%d_%H%M%S')}-{a.cmd}.log"
    gpu = a.cmd in ("deploy", "rollback")
    try:
        if gpu:
            acquire_lease("rollout", f"{a.cmd} {getattr(a, 'config', '')}".strip(), a.owner, a.gpu_wait_min * 60,
                          own_pid=True)
        {"status": cmd_status, "deploy": cmd_deploy, "rollback": cmd_rollback, "gateway": cmd_gateway}[a.cmd](a)
    except Abort as e:
        log(f"ABORTED: {e}")
        sys.exit(1)
    finally:
        if gpu:
            release_lease("rollout")


if __name__ == "__main__":
    main()
