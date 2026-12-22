#!/usr/bin/env python3
"""Bounded real-provider replay across persistent gateway connections."""
from __future__ import annotations

import argparse
import asyncio
from functools import partial
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import time
import wave

import httpx
import bench_speech as bench
from assemblyai_streaming_gateway import handle_client as assembly_client
from ci_cloud_benchmark import service
from ci_piper_stream_benchmark import stream
from ci_streaming_providers import select, MODELS
from ci_streaming_scale import critical, download_models
from provider_cooldown import RateLimitCooldown
from streaming_gateway import soniox_session
from streaming_guard import handle_guarded_client, pooled_groq_fallback, pooled_groq_translate

GAP_MS = 1600
FRAME = 640


def prepare_sessions(folder):
    """Ten distinct recordings per direction, same ordered audio for both routes."""
    pool = select(json.loads((folder / "manifest.json").read_text()), fluid_pair=True)
    sessions = {}
    for source in ("es", "en"):
        group = [r for r in pool if r["source"] == source]
        human = [r for r in group if r["origin"] == "FLEURS"][:5]
        synthetic = [r for r in group if r["condition"] == "clean"][:3]
        for condition in ("quiet", "noise-15db"):
            synthetic.append(next(r for r in group if r["condition"] == condition))
        clips = []
        for row in (r for pair in zip(human, synthetic) for r in pair):
            raw = (folder / "audio" / (row["id"] + ".wav")).read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError("Corpus checksum mismatch")
            with wave.open(io.BytesIO(raw), "rb") as f:
                if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
                    raise ValueError("Corpus audio format mismatch")
                pcm = f.readframes(f.getnframes())
            if not pcm or abs(len(pcm) / 32 - row["duration_ms"]) > 1:
                raise ValueError("Corpus duration mismatch")
            clips.append((row, pcm))
        if len(clips) != 10 or len({r["sha256"] for r, _ in clips}) != 10:
            raise ValueError("Expected ten unique session clips")
        sessions[source] = clips
    return sessions


def score(clips, events, audio, finished, error):
    reference = bench.words(" ".join(r["text"] for r, _ in clips))
    def text(kind):
        return " ".join(e.get("text", "") for e in events if e["kind"] == kind)
    seals = {e["turn_id"]: e["at_ms"] for e in events
             if e["kind"] == "turn_sealed" and "turn_id" in e}
    first = {}
    for item in audio:
        first.setdefault(item["turn_id"], item["first_pcm_ms"])
    seal_delays = [first[t] - at for t, at in seals.items() if t in first and first[t] >= at]
    def stats(values):
        return bench.stats(values) if values else None
    return {
        "clips": len(clips), "finished": finished, "error": error,
        "session_wer_pct": round(100 * bench.edits(reference, bench.words(text("transcript"))) / len(reference), 2),
        "critical_tokens_match": critical(reference, clips[0][0]["source"]) == critical(bench.words(text("transcript")), clips[0][0]["source"]),
        "counts": {kind: sum(e["kind"] == kind for e in events)
                   for kind in ("turn_start", "turn_sealed", "transcript", "translation", "speech", "warning", "fallback")},
        "tts_completed": len(audio),
        "spoken_matches_translation": bool(audio) and bench.words(" ".join(a["text"] for a in audio)) == bench.words(text("translation")),
        "speech_event_to_first_pcm": stats([a["first_pcm_ms"] - a["event_ms"] for a in audio]),
        "seal_to_first_pcm": stats(seal_delays),
        "first_pcm_before_seal": sum(t in first and first[t] < at for t, at in seals.items()),
        "seal_to_first_pcm_samples": len(seal_delays),
    }


async def replay_session(addr, clips, synth, *, pace=True, gap_ms=GAP_MS):
    """One handshake; paced upload and ordered streaming synthesis run concurrently."""
    source, target = clips[0][0]["source"], clips[0][0]["target"]
    events, audio, sent = [], [], []
    speech = asyncio.Queue(maxsize=32)
    tasks, writer = [], None
    finished = False
    error = None
    connect_at = time.monotonic()
    connection_ms = None
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(*addr), 12)
        writer.write(json.dumps({"source": source, "target": target}).encode() + b"\n")
        await writer.drain()
        first = json.loads(await asyncio.wait_for(reader.readline(), 12))
        if first.get("kind") != "ready" or not first.get("turn_tracking"):
            raise RuntimeError("Gateway not ready for tracked turns")
        connection_ms = (time.monotonic() - connect_at) * 1000
        start = time.monotonic()
        def now():
            return (time.monotonic() - start) * 1000

        async def upload():
            samples = 0
            for row, pcm in clips:
                for part in (pcm, bytes(gap_ms * 32)):
                    for pos in range(0, len(part), FRAME):
                        frame = part[pos:pos + FRAME]
                        samples += len(frame)
                        if pace:
                            await asyncio.sleep(max(0, start + samples / 32000 - time.monotonic()))
                        writer.write(struct.pack("<I", len(frame)) + frame)
                        await writer.drain()
                    if part is pcm:
                        sent.append({"id": row["id"], "last_capture_frame_ms": now()})
            writer.write(struct.pack("<I", 0))
            await writer.drain()

        async def receive():
            nonlocal finished
            while True:
                raw = await reader.readline()
                if not raw:
                    raise ConnectionError("Gateway closed before finished")
                e = json.loads(raw)
                kind = e["kind"]
                if kind == "error":
                    raise RuntimeError("Gateway rejected or interrupted session")
                if kind == "finished":
                    finished = True
                    await speech.put(None)
                    return
                if kind == "partial":
                    continue
                # Keep only fixed-corpus text and structured metadata.
                event = {"kind": kind, "at_ms": now()}
                if isinstance(e.get("turn_id"), int):
                    event["turn_id"] = e["turn_id"]
                if kind in ("speech", "translation", "transcript"):
                    event["text"] = e["text"]
                events.append(event)
                if kind == "speech":
                    if "turn_id" not in event:
                        raise ValueError("Speech event missing turn identity")
                    speech.put_nowait(event)

        async def play():
            while (event := await speech.get()) is not None:
                synthesis_start = now()
                result = await synth(event["text"], target)
                audio.append({"turn_id": event["turn_id"], "text": event["text"],
                              "event_ms": event["at_ms"], "first_pcm_ms": synthesis_start + result["first_ms"],
                              "stream_total_ms": result["total_ms"], "audio_ms": result["audio_ms"]})

        tasks = [asyncio.create_task(coro()) for coro in (upload, receive, play)]
        deadline = sum(len(pcm) / 32000 + gap_ms / 1000 for _, pcm in clips) + 45
        await asyncio.wait_for(asyncio.gather(*tasks), deadline)
    except Exception as exc:
        # Don't put upstream response bodies, credentials or URLs in artifacts.
        error = type(exc).__name__
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if writer:
            writer.close()
            try:
                await writer.wait_closed()
            except OSError:
                pass
    return {"source": source, "clip_ids": [r["id"] for r, _ in clips],
            "connection_ms": connection_ms, "sent": sent, "events": events, "audio": audio,
            "score": score(clips, events, audio, finished, error)}


async def compare(sessions, folder, keys):
    results = []
    factory = partial(soniox_session, profile="tuned", context="software", endpoint_ms=800)
    cooldown = RateLimitCooldown()
    async with httpx.AsyncClient(timeout=4, trust_env=False) as backup, \
            httpx.AsyncClient(timeout=12, trust_env=False, follow_redirects=False,
                              headers={"Authorization": "Bearer " + keys["groq"]}) as mt:
        async def soniox(reader, writer):
            await handle_guarded_client(reader, writer, keys["soniox"], factory,
                                        partial(pooled_groq_fallback, backup),
                                        speculate_ms=0, quiet_input=True, fluid_turns=True,
                                        translate_only=partial(pooled_groq_translate, backup))

        async def assembly(reader, writer):
            await assembly_client(reader, writer, keys["assembly"],
                                  speech_model=MODELS["assembly-agent-groq"], llm_model="gemini-2.5-flash-lite",
                                  context="software", mt_mode="groq", groq_client=mt, cooldown=cooldown)

        with httpx.Client(timeout=20, trust_env=False) as tts:
            for language, phrase in (("en", "Ready."), ("es", "Listo.")):
                await asyncio.to_thread(stream, tts, phrase, language)

            async def synth(text, language):
                return await asyncio.to_thread(stream, tts, text, language)

            # Sequential sessions bound paid usage and avoid competing for quota.
            for source in ("es", "en"):
                modes = (("soniox-fluid", soniox), ("assembly-agent-groq", assembly))
                if source == "en":
                    modes = modes[::-1]
                    # AssemblyAI's previous direction just ended; pace new opens.
                    await asyncio.sleep(16)
                for mode, handler in modes:
                    server = await asyncio.start_server(handler, "127.0.0.1", 0)
                    async with server:
                        result = await replay_session(server.sockets[0].getsockname(), sessions[source], synth)
                    results.append({"mode": mode, **result})
                    (folder / "conversation-results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
                    print(json.dumps({"mode": mode, "source": source, **result["score"]}), flush=True)
    lines = ["# Persistent conversation replay", "",
             "| Route | Direction | Clips sent | Finished | Session WER | PCM events complete | Seal→PCM p50/p95 (ms) | Warnings | Error |",
             "|---|---|---:|---|---:|---:|---:|---:|---|"]
    for result in results:
        data = result["score"]
        timing = data["seal_to_first_pcm"]
        delay = f"{timing['p50_ms']:.0f}/{timing['p95_ms']:.0f} (n={timing['n']})" if timing else "N/A"
        lines.append(f"| {result['mode']} | {result['source']} | {len(result['sent'])}/10 | "
                     f"{data['finished']} | {data['session_wer_pct']}% | {data['tts_completed']} | {delay} | "
                     f"{data['counts']['warning']} | {data['error'] or 'none'} |")
    lines.append("\nSession WER uses concatenated source text, not assumed one-to-one turn boundaries. "
                 "First complete native PCM frame, not acoustic playback. Only completed TTS responses enter latency statistics.")
    summary = "\n".join(lines) + "\n"
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(summary)
    if any(not r["score"]["finished"] or r["score"]["error"] or len(r["sent"]) != 10
           or r["score"]["tts_completed"] == 0 for r in results):
        raise RuntimeError("At least one session incomplete; see retained result artifact")


def run(folder):
    keys = {name: os.environ.get(var, "").strip() for name, var in
            (("soniox", "SONIOX_API_KEY"), ("assembly", "ASSEMBLYAI_API_KEY"), ("groq", "GROQ_API_KEY"))}
    if not all(keys.values()):
        raise ValueError("Three provider repository secrets are required")
    sessions = prepare_sessions(folder)
    models = download_models()
    env = {k: v for k, v in os.environ.items() if k not in
           ("SONIOX_API_KEY", "ASSEMBLYAI_API_KEY", "GROQ_API_KEY", "GH_TOKEN", "GITHUB_TOKEN")}
    env |= {"VOXBRIDGE_PIPER_MODEL": models["en"], "VOXBRIDGE_PIPER_MODEL_ES": models["es"]}
    with httpx.Client(timeout=60, trust_env=False) as client, \
            service(client, folder, "piper_http_server.py", 8081, env), \
            service(client, folder, "cloud_http_server.py", 8084,
                    env | {"GROQ_API_KEY": keys["groq"]}, "--allow-cloud", "--stt", "groq"):
        asyncio.run(compare(sessions, folder, keys))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-cloud", action="store_true")
    parser.add_argument("--folder", type=Path, required=True)
    args = parser.parse_args()
    if not args.allow_cloud:
        parser.error("Explicit --allow-cloud required")
    run(args.folder.resolve())
