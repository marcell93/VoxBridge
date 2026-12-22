#!/usr/bin/env python3
"""Diagnostic paired AssemblyAI retest with free-tier safe session start pacing."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import time

import httpx
import bench_speech as bench
from assemblyai_streaming_gateway import handle_client
from ci_cloud_benchmark import service
from ci_streaming_benchmark import stream_clip
from ci_streaming_providers import MODELS, select
from ci_streaming_scale import download_models, empty_result, metrics

MIN_START_GAP = 16.0
# Four starts in a rolling minute, below the documented 5/min free-tier limit.
DIAGNOSTICS = ("session-rate-limit", "insufficient-funds", "invalid-key",
               "missing-authorization", "disabled-key", "billing-not-configured",
               "audio-rate-limit", "unknown")


def choose(rows):
    paired = select(rows)
    return [r for source in ("es", "en") for origin in ("FLEURS", "synthetic")
            for r in sorted((r for r in paired if r["source"] == source
                             and r["origin"] == origin), key=lambda r: r["id"])[:2]]


def reason(exc):
    text = str(exc)
    return next((r for r in DIAGNOSTICS if "AssemblyAI provider error: " + r in text),
                type(exc).__name__)


async def compare(folder, rows, key, groq):
    results = []
    output = folder / "assembly-retest.json"
    last_start = 0.
    async with httpx.AsyncClient(timeout=12, trust_env=False, follow_redirects=False,
                                 headers={"Authorization": "Bearer " + groq}) as mt, \
            httpx.AsyncClient(timeout=20, trust_env=False) as tts:
        for language, phrase in (("en", "Ready."), ("es", "Listo.")):
            (await tts.post(bench.TTS, json={"text": phrase, "language": language})).raise_for_status()

        def handler(mode):
            async def gateway(reader, writer):
                await handle_client(reader, writer, key, speech_model=MODELS[mode],
                                    llm_model="gemini-2.5-flash-lite", context="software",
                                    mt_mode="groq", groq_client=mt)
            return gateway

        for i, row in enumerate(rows):
            audio = (folder / "audio" / (row["id"] + ".wav")).read_bytes()
            if hashlib.sha256(audio).hexdigest() != row["sha256"]:
                raise ValueError("Corpus checksum mismatch")
            clip = bench.Clip(audio, row["duration_ms"], bench.words(row["text"]))
            modes = tuple(MODELS) if i % 2 == 0 else tuple(reversed(MODELS))
            for mode in modes:
                server = await asyncio.start_server(handler(mode), "127.0.0.1", 0)
                async with server:
                    await asyncio.sleep(max(0., last_start + MIN_START_GAP - time.monotonic()))
                    last_start = time.monotonic()
                    try:
                        result = await stream_clip(server.sockets[0].getsockname()[1], clip, tts,
                                                   source=row["source"], target=row["target"],
                                                   frame_bytes=640)
                    except Exception as exc:
                        result = empty_result(exc)
                        result["error"] = reason(exc)
                results.append({"sample": row, "mode": mode, "result": result})
                output.write_text(json.dumps(results, indent=2, ensure_ascii=False))
                print(f"{row['id']} {mode} first_wav={result['audio_after_clip_ms']} "
                      f"missing={result['missing']} reason={result.get('error', '')}", flush=True)
                if result.get("error") in ("session-rate-limit", "insufficient-funds", "invalid-key",
                                           "missing-authorization", "disabled-key", "billing-not-configured"):
                    raise RuntimeError("Stopped diagnostic: " + result["error"])
    print(json.dumps({m: metrics([r for r in results if r["mode"] == m]) for m in MODELS}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--allow-cloud", action="store_true")
    args = parser.parse_args()
    if not args.allow_cloud:
        parser.error("Explicit --allow-cloud required")
    keys = [os.environ.get(k, "").strip() for k in ("ASSEMBLYAI_API_KEY", "GROQ_API_KEY")]
    if not all(keys):
        parser.error("Both provider keys required")
    folder = args.folder.resolve()
    rows = choose(json.loads((folder / "manifest.json").read_text()))
    if len(rows) != 8:
        raise ValueError("Expected exactly eight matched diagnostic clips")
    models = download_models()
    env = {k: v for k, v in os.environ.items() if k not in
           ("SONIOX_API_KEY", "ASSEMBLYAI_API_KEY", "GROQ_API_KEY", "GH_TOKEN", "GITHUB_TOKEN")}
    env |= {"VOXBRIDGE_PIPER_MODEL": models["en"], "VOXBRIDGE_PIPER_MODEL_ES": models["es"]}
    with httpx.Client(timeout=60, trust_env=False) as client, \
            service(client, folder, "piper_http_server.py", 8081, env):
        asyncio.run(compare(folder, rows, *keys))


if __name__ == "__main__":
    main()
