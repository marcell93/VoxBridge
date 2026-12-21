#!/usr/bin/env python3
"""Owner-triggered quality experiment; public synthetic corpus only."""
from __future__ import annotations

import argparse
import asyncio
import csv
from functools import partial
import json
import os
from pathlib import Path
import subprocess

import httpx

import bench_speech as bench
from ci_cloud_benchmark import service
from ci_streaming_benchmark import prepare as prepare_base, stream_clip, checkpoint, report_row, summarize
from streaming_gateway import soniox_session, handle_client
from streaming_guard import handle_guarded_client, groq_fallback

# Not used in the glossary or prior benchmark. Different synthesis rates,
# es-419 and es voices; still synthetic and not evidence of human accuracy.
HOLDOUT = [
    ("15.wav", "No borres el archivo de configuración.", "es-419", "170"),
    ("16.wav", "Mañana entregamos el informe de ventas.", "es", "155"),
    ("17.wav", "La transferencia fue de 35 dólares, no de 53.", "es-419", "160"),
    ("18.wav", "¿Me mandás el enlace cuando termine la llamada?", "es", "135"),
]


def prepare(folder):
    prepare_base(folder)
    with (folder / "manifest.csv").open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for name, text, voice, speed in HOLDOUT:
            writer.writerow([name, text])
            raw = folder / "source.wav"
            subprocess.run(["espeak-ng", "-v", voice, "-s", speed, "-w", str(raw), text], check=True)
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                            "-i", str(raw), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                            str(folder / "audio" / name)], check=True)
            raw.unlink()


async def run_variant(clips, key, path, guarded):
    # Same config for both routes so the second experiment isolates the guard.
    factory = partial(soniox_session, profile="tuned", context="software", endpoint_ms=800)
    async def handler(reader, writer):
        if guarded:
            await handle_guarded_client(reader, writer, key, factory, groq_fallback,
                                        min_confidence=.70, vad_threshold=.012)
        else:
            await handle_client(reader, writer, key, factory, quality=True)
    name = "guarded" if guarded else "tuned"
    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    rows = []
    async with server, httpx.AsyncClient(timeout=20, trust_env=False) as client:
        # One independent warm-up; no automatic retries.
        await stream_clip(port, clips[0], client)
        for i, clip in enumerate(clips):
            row = await stream_clip(port, clip, client)
            rows.append(row)
            checkpoint(path, rows)
            report_row(name, i + 1, row)
    return rows


def quality_summary(clips, rows):
    report = summarize(clips, rows)
    report["fallback_requests"] = sum(len(r["fallback_requests"]) for r in rows)
    report["warning_turns"] = sum(bool(r["warnings"]) for r in rows)
    values = [r["ideal_playout_end_after_clip_ms"] for r in rows if r["ideal_playout_end_after_clip_ms"] is not None]
    report["ideal_playout_end_after_clip_ms"] = bench.stats(values) if values else None
    return report


def run(folder):
    soniox = os.environ.get("SONIOX_API_KEY", "").strip()
    groq = os.environ.get("GROQ_API_KEY", "").strip()
    if not soniox or not groq:
        raise ValueError("Both repository secrets required")
    clips, digest = bench.read_corpus(folder / "manifest.csv", folder / "audio")
    if len(clips) != 18 or any(c.duration_ms > 25000 for c in clips):
        raise ValueError("refusing unbounded corpus")
    env = dict(os.environ)
    for key in ("SONIOX_API_KEY", "GROQ_API_KEY", "GITHUB_TOKEN", "GH_TOKEN"):
        env.pop(key, None)
    env["VOXBRIDGE_PIPER_MODEL"] = (folder / "piper.txt").read_text().strip()
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    reports = {}
    with httpx.Client(timeout=60, trust_env=False) as client:
        with service(client, folder, "piper_http_server.py", 8081, env):
            tuned = asyncio.run(run_variant(clips, soniox, folder / "tuned.json", False))
            (folder / "tuned.json").write_text(json.dumps({"summary": quality_summary(clips, tuned), "rows": tuned}, indent=2))
            with service(client, folder, "cloud_http_server.py", 8084,
                         env | {"GROQ_API_KEY": groq}, "--allow-cloud", "--stt", "groq"):
                guarded = asyncio.run(run_variant(clips, soniox, folder / "guarded.json", True))
            (folder / "guarded.json").write_text(json.dumps({"summary": quality_summary(clips, guarded), "rows": guarded}, indent=2))
    lines = ["# Soniox quality experiment", "",
             "| Corpus / mode | First audio after clip p50 / p95 ms | Complete | Early audio | WER | Critical STT | Groq fallback turns | Warning clips | Spoken = MT |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, start, end in (("12 short", 0, 12), ("2 long", 12, 14), ("4 holdout", 14, 18), ("all 18", 0, 18)):
        reports[label] = {}
        for name, rows in (("tuned", tuned), ("guarded", guarded)):
            r = quality_summary(clips[start:end], rows[start:end])
            reports[label][name] = r
            timing = r["first_audio_after_clip_ms"]
            delay = f"{timing['p50_ms']:.0f} / {timing['p95_ms']:.0f} (n={timing['n']})" if timing else "N/A"
            lines.append(f"| {label} / {name} | {delay} | {r['complete']}/{r['clips']} | {r['audio_before_clip_end']}/{r['clips']} | {r['wer_pct']}% | {r['critical_mismatches']} | {r['fallback_requests']} | {r['warning_turns']} | {r['spoken_matches_translation']}/{r['clips']} |")
    lines += ["", "Tuned continuous Soniox: strict source language, broad software context, 800 ms maximum endpoint delay. "
              "Guarded: same config, local 600 ms hangover, endpoint confidence threshold .70, Groq fallback only before releasing any speech for a local turn. "
              "Warnings count as incomplete; absent audio is excluded from timing but included in completeness. "
              "The ideal playout end estimates serial playback from WAV durations and readiness, not measured speaker or Teams latency. "
              "All 18 clips are public synthetic speech: 14 previous + 4 unseen prompts. No human or real-call claim."]
    (folder / "quality-comparison.json").write_text(json.dumps({"corpus_sha256": digest, "subsets": reports}, indent=2))
    summary = "\n".join(lines) + "\n"
    (folder / "quality-summary.md").write_text(summary)
    print(summary, flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["prepare", "run"])
    p.add_argument("--folder", type=Path, required=True)
    args = p.parse_args()
    (prepare if args.mode == "prepare" else run)(args.folder.resolve())
