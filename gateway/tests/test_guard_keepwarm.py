"""Offline test for the guard keep-warm loop (no model load, no requests to production).

Run: envs/gateway/bin/python gateway/tests/test_guard_keepwarm.py
"""
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gateway.guard import Guard, Verdict  # noqa: E402


def make(keepwarm_s: float):
    g = object.__new__(Guard)              # skip __init__: no model, no tokenizer
    g._pool = ThreadPoolExecutor(max_workers=1)
    g._lock = threading.Lock()
    g.pending, g.last_used, g.keepwarm_s = 0, 0.0, keepwarm_s
    g.warm_runs, g.warm_last_s = 0, None
    g.calls, g.active, g.overlap = [], 0, False

    def fake_classify(messages):
        g.last_used = time.monotonic()
        g.active += 1
        g.overlap |= g.active > 1
        g.calls.append(messages[0]["content"])
        time.sleep(0.05)
        g.active -= 1
        return Verdict("Safe", seconds=0.05)
    g._classify = fake_classify
    threading.Thread(target=g._keepwarm_loop, daemon=True).start()
    return g


def test_runs_when_idle():
    g = make(0.2)
    time.sleep(0.9)
    assert g.warm_runs >= 2, g.warm_runs
    assert g.warm_last_s == 0.05


def test_skips_while_busy_or_recent():
    g = make(0.2)
    g.pending = 1                          # a real check is queued/running
    time.sleep(0.7)
    assert g.warm_runs == 0, g.warm_runs
    g.pending = 0
    for _ in range(10):                    # real traffic every 0.1 s keeps it "recently used"
        g.last_used = time.monotonic()
        time.sleep(0.1)
    assert g.warm_runs == 0, g.warm_runs


def test_never_overlaps_real_checks():
    g = make(0.2)
    deadline = time.time() + 1.5
    while time.time() < deadline:          # real checks through the same pool, as Guard.check does
        g._pool.submit(g._classify, [{"content": "real"}]).result()
        time.sleep(0.25)
    assert not g.overlap
    assert "hello" in g.calls and "real" in g.calls


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
