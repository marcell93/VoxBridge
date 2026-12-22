"""Render bench_audio JSON next to an optional same-runner base.json."""
import json
import sys
from pathlib import Path


def summary(candidate, base):
    print(f"## Audio CPU benchmark ({candidate['runs']} runs of {candidate['audio_seconds']} s)")
    print()
    print("| Workload | Base p50 (µs) | PR p50 (µs) | Change | Base p95 (µs) | PR p95 (µs) |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for name, timing in candidate.items():
        if not isinstance(timing, dict):
            continue
        previous = base.get(name, {})
        median = timing["p50_us"]
        before = previous.get("p50_us")
        delta = f"{100 * (median / before - 1):+.1f}%" if before else "—"
        print(f"| {name} | {before or '—'} | {median} | {delta} "
              f"| {previous.get('p95_us', '—')} | {timing['p95_us']} |")
    print()
    print("Lower is faster. Shared CPU timings are advisory. Speech models are excluded.")


if __name__ == "__main__":
    path = Path(sys.argv[1])
    base_path = path.with_name("base.json")
    summary(json.loads(path.read_text(encoding="utf-8")),
            json.loads(base_path.read_text(encoding="utf-8")) if base_path.exists() else {})
