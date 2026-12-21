#!/usr/bin/env python3
"""Free CPU-only paired comparison: first full WAV vs first framed Piper PCM."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import time

import httpx

import bench_speech as bench
from ci_cloud_benchmark import service
from ci_streaming_scale import download_models, plan


def stream(client, text, language):
    start = time.perf_counter()
    first = None
    pending = bytearray()
    duration = 0
    chunks = 0
    ended = False
    with client.stream("POST", bench.TTS + "-stream", json={"text": text, "language": language}) as resp:
        resp.raise_for_status()
        rate = int(resp.headers["x-voxbridge-sample-rate"])
        for data in resp.iter_bytes():
            if ended:
                raise ValueError("trailing PCM data")
            pending.extend(data)
            while len(pending) >= 4:
                size, = struct.unpack_from("<I", pending)
                if size % 2 or size > rate * 2 * 30:
                    raise ValueError("invalid PCM frame")
                if len(pending) < size + 4:
                    break
                del pending[:size + 4]
                if not size:
                    ended = True
                    if pending:
                        raise ValueError("trailing PCM data")
                    break
                if first is None:
                    first = (time.perf_counter() - start) * 1000
                chunks += 1
                duration += size / (rate * 2) * 1000
    if not ended or not chunks or pending:
        raise ValueError("incomplete PCM stream")
    return {"first_ms": first, "total_ms": (time.perf_counter() - start) * 1000,
            "audio_ms": duration, "chunks": chunks}


def wav(client, text, language):
    start = time.perf_counter()
    raw = client.post(bench.TTS, json={"text": text, "language": language}).raise_for_status().content
    elapsed = (time.perf_counter() - start) * 1000
    return {"first_ms": elapsed, "total_ms": elapsed, "audio_ms": bench.duration_ms(raw), "chunks": 1}


def run(folder):
    folder.mkdir(parents=True, exist_ok=True)
    models = download_models()
    env = {k: v for k, v in os.environ.items()
           if k not in ("SONIOX_API_KEY", "GROQ_API_KEY", "GITHUB_TOKEN", "GH_TOKEN")}
    env.update(VOXBRIDGE_PIPER_MODEL=models["en"], VOXBRIDGE_PIPER_MODEL_ES=models["es"])
    rows = plan()
    samples = [r for r in rows if r["topic"] in {"long", "short"}]
    results = []
    with httpx.Client(timeout=60, trust_env=False) as client, service(
            client, folder, "piper_http_server.py", 8081, env):
        # Warm both voice/language paths outside the score.
        for lang, phrase in (("en", "Hello world."), ("es", "Hola mundo.")):
            wav(client, phrase, lang)
            stream(client, phrase, lang)
        for i, r in enumerate(samples):
            args = (client, r["text"], r["source"])
            # Alternate order to limit caching/thermal bias.
            if i % 2:
                s, w = stream(*args), wav(*args)
            else:
                w, s = wav(*args), stream(*args)
            results.append({"id": r["id"], "topic": r["topic"], "language": r["source"],
                            "wav": w, "stream": s})
    lines = ["# Piper streaming TTS (CPU-only, no cloud fees)", "",
             "| Group | n | Full WAV first p50/p95 ms | First PCM chunk p50/p95 ms | Streaming total p50/p95 ms |",
             "|---|---:|---:|---:|---:|"]
    def fmt(values):
        stats = bench.stats(values)
        return f"{stats['p50_ms']:.0f}/{stats['p95_ms']:.0f}"
    for topic in ("short", "long", "all"):
        group = [r for r in results if topic == "all" or r["topic"] == topic]
        lines.append(f"| {topic} | {len(group)} | {fmt([r['wav']['first_ms'] for r in group])} | "
                     f"{fmt([r['stream']['first_ms'] for r in group])} | "
                     f"{fmt([r['stream']['total_ms'] for r in group])} |")
    lines += ["", "Same warmed models, identical text; 10 short and 10 multi-sentence utterances. "
              "First complete native PCM frame availability, not physical playback. Piper synthesizes "
              "sentence chunks, so short single sentences may show little benefit."]
    summary = "\n".join(lines) + "\n"
    (folder / "results.json").write_text(json.dumps(results, indent=2))
    (folder / "summary.md").write_text(summary)
    print(summary, flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    run(parser.parse_args().folder.resolve())
