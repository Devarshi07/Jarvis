#!/usr/bin/env python3
"""Summarize `vllm bench serve` JSON results in a directory as a table.

Per-user decode speed is 1000 / median TPOT (time per output token after the first),
which is what one person sees while a reply streams.
"""
import json
import pathlib
import sys


def main(result_dir: str) -> None:
    rows = []
    for path in sorted(pathlib.Path(result_dir).glob("*.json")):
        try:
            d = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        tpot = d.get("median_tpot_ms") or 0.0
        rows.append((
            path.stem,
            d.get("max_concurrency") or "-",
            d.get("completed", "-"),
            1000.0 / tpot if tpot else 0.0,
            d.get("output_throughput", 0.0),
            d.get("median_ttft_ms", 0.0),
            d.get("p99_ttft_ms", 0.0),
            d.get("total_input_tokens", 0) / max(d.get("completed") or 1, 1),
        ))
    if not rows:
        print(f"no results in {result_dir}")
        return
    hdr = f"{'run':<14}{'conc':>5}{'done':>6}{'tok/s/user':>12}{'total tok/s':>13}{'TTFT p50 ms':>13}{'TTFT p99 ms':>13}{'avg in tok':>12}"
    print(hdr)
    print("-" * len(hdr))
    for name, conc, done, tps, total, ttft, ttft99, avg_in in rows:
        print(f"{name:<14}{conc!s:>5}{done!s:>6}{tps:>12.1f}{total:>13.1f}{ttft:>13.0f}{ttft99:>13.0f}{avg_in:>12.0f}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
