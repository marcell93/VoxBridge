#!/usr/bin/env python3
"""Explicit paid Soniox streaming vs Groq batch, paced synthetic speech only."""
from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import time
import wave

import httpx

import bench_speech as bench
from ci_cloud_benchmark import MANIFEST, PIPER_REPO, PIPER_SUBDIR, PIPER_NAME, service
from streaming_gateway import handle_client

LONG = [
    ("13.wav", "El servidor funciona correctamente. Sin embargo, no subas los cambios a producción todavía. Tenemos cincuenta usuarios esperando la confirmación."),
    ("14.wav", "La reunión es el jueves de mañana. No es el martes. Necesitamos compartir la pantalla y revisar el código antes de tomar una decisión."),
]
PACE = 7
TAIL_MS = 1500
FRAME = 3200  # 100 ms at 16 kHz mono PCM16.
REPEATS = 1


def prepare(folder):
    from huggingface_hub import hf_hub_download
    audio = folder / "audio"
    audio.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    rows.extend({"wav": name, "text": text} for name, text in LONG)
    with (folder / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["wav", "text"])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        raw = folder / "source.wav"
        subprocess.run(["espeak-ng", "-v", "es-419", "-s", "148", "-w", str(raw),
                        row["text"]], check=True)
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(raw), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                        str(audio / row["wav"])], check=True)
        raw.unlink()
    model = hf_hub_download(PIPER_REPO, filename=PIPER_NAME, subfolder=PIPER_SUBDIR)
    hf_hub_download(PIPER_REPO, filename=PIPER_NAME + ".json", subfolder=PIPER_SUBDIR)
    (folder / "piper.txt").write_text(model, encoding="utf-8")


def ms(start):
    return (time.monotonic() - start) * 1000


async def stream_clip(port, clip, client, *, source="es", target="en", frame_bytes=FRAME):
    connect_started = time.monotonic()
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(json.dumps({"source": source, "target": target}).encode() + b"\n")
    await writer.drain()
    try:
        first = json.loads(await asyncio.wait_for(reader.readline(), 12))
        if first["kind"] != "ready":
            raise RuntimeError("Soniox connection failed: " + first.get("text", "unknown gateway response"))
        connection_ms = ms(connect_started)
        with wave.open(io.BytesIO(clip.audio), "rb") as f:
            pcm = f.readframes(f.getnframes())
        # Capture replay is real-time paced, including silence after the clip.
        data = pcm + bytes(TAIL_MS * 32)
        start = time.monotonic()
        speech = asyncio.Queue(maxsize=16)
        transcript, translation, spoken = [], [], []
        last_partial = ""
        fallback_requests, warnings, confidences, speculations = [], [], [], []
        recovery_modes = []
        playout_end = 0.0
        first_text = first_audio = None
        forced_finish_ms = None

        async def upload():
            nonlocal forced_finish_ms
            for pos in range(0, len(data), frame_bytes):
                chunk = data[pos:pos + frame_bytes]
                # Schedule relative to source clock rather than sleeping
                # cumulatively; do not send samples before their capture time.
                await asyncio.sleep(max(0, start + (pos + len(chunk)) / 32000 - time.monotonic()))
                writer.write(struct.pack("<I", len(chunk)) + chunk)
                await writer.drain()
            forced_finish_ms = ms(start)
            writer.write(struct.pack("<I", 0))
            await writer.drain()

        async def read():
            nonlocal first_text, last_partial
            while True:
                raw = await reader.readline()
                if not raw:
                    raise RuntimeError("stream closed before finished")
                event = json.loads(raw)
                kind = event["kind"]
                if kind == "error":
                    raise RuntimeError(event.get("text", "Soniox stream rejected or interrupted"))
                if kind == "finished":
                    await speech.put(None)
                    return
                if kind == "fallback":
                    fallback_requests.append(event.get("text", "fallback"))
                    recovery_modes.append(event.get("recovery", "audio"))
                elif kind == "speculation":
                    speculations.append(event.get("text", "speculation"))
                elif kind == "warning":
                    warnings.append(event.get("text", "warning"))
                elif kind == "quality":
                    confidences.append(event.get("confidence"))
                elif kind == "partial":
                    last_partial = event["text"]
                elif kind == "transcript":
                    transcript.append(event["text"])
                elif kind == "translation":
                    translation.append(event["text"])
                elif kind == "speech":
                    if first_text is None:
                        first_text = ms(start)
                    speech.put_nowait(event["text"])

        async def tts():
            nonlocal first_audio, playout_end
            while (text := await speech.get()) is not None:
                response = await client.post(bench.TTS, json={"text": text, "language": target})
                response.raise_for_status()
                duration = bench.duration_ms(response.content)
                spoken.append(text)
                ready = ms(start)
                playout_end = max(playout_end, ready) + duration
                if first_audio is None:
                    first_audio = ready

        tasks = [asyncio.create_task(coro()) for coro in (upload, read, tts)]
        try:
            await asyncio.wait_for(asyncio.gather(*tasks), clip.duration_ms / 1000 + 25)
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        # A normally finished stream with missing text/audio is a measured
        # failure, not a reason to discard the other samples. Provider errors
        # still abort without retries.
        missing = [name for name, value in (("transcript", transcript),
                   ("translation", translation), ("tts", spoken)) if not value]
        if warnings:
            missing.append("warning")
        return {
            "missing": missing, "last_partial": last_partial,
            "fallback_requests": fallback_requests, "warnings": warnings, "confidences": confidences,
            "speculations": speculations, "recovery_modes": recovery_modes,
            "ideal_playout_end_after_clip_ms": None if first_audio is None else playout_end - clip.duration_ms,
            "text": " ".join(transcript), "translation": " ".join(translation),
            "spoken": " ".join(spoken), "connection_ms": connection_ms,
            "first_stable_text_ms": first_text, "first_audio_ms": first_audio,
            "audio_after_clip_ms": None if first_audio is None else first_audio - clip.duration_ms,
            "audio_before_finish": first_audio is not None and first_audio < forced_finish_ms,
            "audio_before_clip_end": first_audio is not None and first_audio < clip.duration_ms,
        }
    finally:
        writer.close()
        await writer.wait_closed()


def checkpoint(path, rows):
    if path is not None:
        path.write_text(json.dumps({"partial": True, "rows": rows}, indent=2), encoding="utf-8")


def report_row(provider, index, row):
    # Fixed public synthetic phrases only; no provider credentials or user audio.
    delay = row["audio_after_clip_ms"]
    formatted = "unavailable" if delay is None else f"{delay:.0f} ms"
    print(f"{provider} {index}: first audio vs clip end {formatted}; "
          + json.dumps({k: row.get(k) for k in ("text", "translation", "spoken", "missing", "last_partial", "fallback_requests", "warnings", "confidences")},
                       ensure_ascii=False), flush=True)


async def stream_run(clips, key, path=None):
    async def handler(reader, writer):
        await handle_client(reader, writer, key)
    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    async with server, httpx.AsyncClient(timeout=20, trust_env=False) as client:
        # Warm-up is separate and excluded. No automatic retries.
        await stream_clip(port, clips[0], client)
        results = []
        for _ in range(REPEATS):
            for i, clip in enumerate(clips):
                result = await stream_clip(port, clip, client)
                results.append(result)
                checkpoint(path, results)
                report_row("Soniox", i + 1, result)
        return results


def groq_run(clips, client, path=None):
    costs = {"stt": 0., "mt": 0.}
    bench.replay(client, clips[0], True, cloud=True, cloud_mt=True, costs={"stt": 0., "mt": 0.})
    results = []
    for _ in range(REPEATS):
        for i, clip in enumerate(clips):
            time.sleep(PACE)
            text, translation, stages = bench.replay(client, clip, True, cloud=True, cloud_mt=True, costs=costs)
            # Same source clock: HTTP starts after full clip + configured VAD.
            delay = 300 + stages["total"] if "total" in stages else None
            stable = clip.duration_ms + 300 + stages["stt"] + stages["mt"] if "mt" in stages else None
            row = {"text": text, "translation": translation, "spoken": translation,
                   "missing": [name for name, value in (("transcript", text),
                               ("translation", translation), ("tts", delay)) if not value],
                   "first_audio_ms": None if delay is None else clip.duration_ms + delay,
                   "audio_after_clip_ms": delay,
                   "audio_before_clip_end": False, "audio_before_finish": False,
                   "first_stable_text_ms": stable}
            results.append(row)
            checkpoint(path, results)
            report_row("Groq", i + 1, row)
    return results, costs


def summarize(clips, rows):
    references = [c.reference for c in clips] * REPEATS
    if len(references) != len(rows):
        raise ValueError("complete comparison requires a row for every clip")
    def latency(field):
        values = [r[field] for r in rows if r[field] is not None]
        return bench.stats(values) if values else None
    errors = sum(bench.edits(ref, bench.words(row["text"])) for ref, row in zip(references, rows))
    return {
        "clips": len(rows),
        "wer_pct": round(100 * errors / sum(map(len, references)), 2),
        "critical_mismatches": sum(bench.critical(ref) != bench.critical(bench.words(row["text"])) for ref, row in zip(references, rows)),
        "complete": sum(not r.get("missing") for r in rows),
        "missing_audio": sum(r["first_audio_ms"] is None for r in rows),
        "first_audio_ms": latency("first_audio_ms"),
        "first_audio_after_clip_ms": latency("audio_after_clip_ms"),
        "first_stable_text_ms": latency("first_stable_text_ms"),
        "audio_before_clip_end": sum(r["audio_before_clip_end"] for r in rows),
        "audio_before_finish": sum(r["audio_before_finish"] for r in rows),
        "spoken_matches_translation": sum(bool(r["spoken"] and r["translation"]) and
                                          bench.words(r["spoken"]) == bench.words(r["translation"]) for r in rows),
    }


def run(folder):
    soniox = os.environ.get("SONIOX_API_KEY", "").strip()
    groq = os.environ.get("GROQ_API_KEY", "").strip()
    if not soniox or not groq:
        raise ValueError("SONIOX_API_KEY and GROQ_API_KEY repository secrets are required")
    # Only generated public benchmark corpus, fixed size, no user audio.
    clips, digest = bench.read_corpus(folder / "manifest.csv", folder / "audio")
    if len(clips) != 14 or any(c.duration_ms > 25000 for c in clips):
        raise ValueError("refusing unbounded corpus")
    env = dict(os.environ)
    for key in ("SONIOX_API_KEY", "GROQ_API_KEY", "GITHUB_TOKEN", "GH_TOKEN"):
        env.pop(key, None)
    env["VOXBRIDGE_PIPER_MODEL"] = (folder / "piper.txt").read_text().strip()
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    reports = {}
    with httpx.Client(timeout=60, trust_env=False) as client:
        with service(client, folder, "piper_http_server.py", 8081, env):
            soniox_rows = asyncio.run(stream_run(clips, soniox, folder / "soniox.json"))
            reports["soniox"] = summarize(clips, soniox_rows)
            reports["soniox"]["connection_ms"] = bench.stats([r["connection_ms"] for r in soniox_rows])
            (folder / "soniox.json").write_text(json.dumps({"summary": reports["soniox"], "rows": soniox_rows}, indent=2))
            with service(client, folder, "cloud_http_server.py", 8084, env | {"GROQ_API_KEY": groq}, "--allow-cloud", "--stt", "groq"):
                groq_rows, costs = groq_run(clips, client, folder / "groq.json")
            reports["groq"] = summarize(clips, groq_rows)
            reports["groq"]["estimated_usd"] = sum(costs.values())
            (folder / "groq.json").write_text(json.dumps({"summary": reports["groq"], "rows": groq_rows}, indent=2))
    short = {}
    long = {}
    for name, rows in (("soniox", soniox_rows), ("groq", groq_rows)):
        short[name] = summarize(clips[:12], rows[:12])
        long[name] = summarize(clips[12:], rows[12:])
    result = {"corpus_sha256": digest, "all": reports, "short": short, "long": long}
    (folder / "comparison.json").write_text(json.dumps(result, indent=2))
    lines = ["# Streaming A/B (synthetic Spanish → English)", "",
             "| Corpus / provider | First audio after clip p50 / p95 (ms) | Audio before clip end | Complete | WER | Critical STT | Spoken = final MT |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for label, subset in (("12 short", short), ("2 long", long), ("all 14", reports)):
        for name, r in subset.items():
            timing = r["first_audio_after_clip_ms"]
            delay = f"{timing['p50_ms']:.0f} / {timing['p95_ms']:.0f} (n={timing['n']})" if timing else "N/A"
            lines.append(f"| {label} / {name} | {delay} | {r['audio_before_clip_end']}/{r['clips']} | {r['complete']}/{r['clips']} | {r['wer_pct']}% | {r['critical_mismatches']} | {r['spoken_matches_translation']}/{r['clips']} |")
    lines += ["", "Negative latency means synthesized audio was ready before the source WAV ended. "
              "Groq includes a modeled 300 ms local VAD delay; Soniox capture is paced and 1.5 s of trailing silence precedes EOF. "
              "Both use the same warmed Piper voice. Connection setup is separately measured; first WAV ready is not actual playback or call latency. "
              "Latency percentiles exclude missing audio but completeness includes every clip; missing STT is scored as empty. "
              "One pass, small synthetic corpus; translation meaning requires review."]
    summary = "\n".join(lines) + "\n"
    (folder / "summary.md").write_text(summary)
    print(summary, flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run"])
    parser.add_argument("--folder", required=True, type=Path)
    args = parser.parse_args()
    (prepare if args.mode == "prepare" else run)(args.folder.resolve())
