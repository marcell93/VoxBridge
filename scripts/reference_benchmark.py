"""Optional paid ASR reference, never a live provider or training-data source.

Accept only the frozen public benchmark, never meeting audio or private dev
sets. Local reports are matched by every sample identity. Keys are optional
and are read only after explicit opt-in; a failed provider stops without retry.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import os
from pathlib import Path
import time
import wave

from local_streaming_asr import load_pcm, summarize, TAIL_MS
from paired_corpus import select

MANIFEST_SHA = "b53cbcb4ab88feb1106a2865047175e4d662912f3df435503b548217af74d437"
KEYS = {"groq": "GROQ_API_KEY", "soniox": "SONIOX_API_KEY", "assemblyai": "ASSEMBLYAI_API_KEY"}
MODELS = {"groq": "whisper-large-v3-turbo", "soniox": "stt-rt-v6",
          "assemblyai": "assemblyai-stt-3-7-realtime"}


def public_clips(folder, limit=100):
    raw = (folder / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("Only the original public benchmark may be sent to references")
    rows = [row for row in select(json.loads(raw), fluid_pair=True) if row["source"] == "es"][:limit]
    return [(row, load_pcm(folder, row)) for row in rows]


def matched_local(path, clips):
    report = json.loads(path.read_text())
    expected = {r["id"]: (r["sha256"], r["text"], r["source"]) for r, _ in clips}
    rows = report["rows"]
    actual = {r["sample"]["id"]: (r["sample"]["sha256"], r["sample"]["text"], r["sample"]["source"]) for r in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("Local report is not the identical public sample set")
    return {"identity": report.get("identity", report.get("model_files")),
            "paced": report.get("paced"), "summary": summarize(rows),
            "status": "complete" if not any("error" in r for r in rows) else "failed"}


def wav_bytes(pcm):
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        w.writeframes(pcm)
    return out.getvalue()


async def groq_clip(key, pcm):
    import httpx
    start = time.monotonic()
    async with httpx.AsyncClient(timeout=15, trust_env=False, follow_redirects=False) as client:
        response = await client.post("https://api.groq.com/openai/v1/audio/transcriptions",
            headers={"Authorization": "Bearer " + key},
            files={"file": ("audio.wav", wav_bytes(pcm), "audio/wav")},
            data={"model": MODELS["groq"], "language": "es", "response_format": "json", "temperature": "0"})
        response.raise_for_status()
        text = response.json()["text"]
        if not isinstance(text, str):
            raise ValueError("Invalid transcription")
    return {"text": text, "all_text_after_clip_ms": (time.monotonic() - start) * 1000,
            "paced": False}


async def paced_transcribe(socket, pcm, bridge, *, assembly=False):
    """Fixed 100 ms PCM frames and 600 ms tail, no future audio sent early."""
    start = time.monotonic()
    duration_ms = len(pcm) / 32
    audio = pcm + bytes(TAIL_MS * 32)
    texts = []
    first_partial = first_final = None

    async def upload():
        for offset in range(0, len(audio), 3200):
            frame = audio[offset:offset + 3200]
            await asyncio.sleep(max(0, start + (offset + len(frame)) / 32000 - time.monotonic()))
            await socket.send(frame)
        if assembly:
            await socket.send(json.dumps({"type": "ForceEndpoint"}))
            # Allow the forced final to arrive, then drain termination.
            await asyncio.sleep(3)
            await socket.send(json.dumps({"type": "Terminate"}))
        else:
            await socket.send("")

    async def receive():
        nonlocal first_final, first_partial
        async for raw in socket:
            if isinstance(raw, bytes):
                continue
            for event in bridge.ingest(json.loads(raw)):
                at = (time.monotonic() - start) * 1000 - duration_ms
                if event["kind"] == "partial" and first_partial is None:
                    first_partial = at
                if event["kind"] == "transcript":
                    texts.append(event["text"])
                    if first_final is None:
                        first_final = at
                if event["kind"] == "finished":
                    return
        raise RuntimeError("Provider did not finish")

    workers = [asyncio.create_task(upload()), asyncio.create_task(receive())]
    try:
        await asyncio.wait_for(asyncio.gather(*workers), duration_ms / 1000 + 20)
    finally:
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
    return {"text": " ".join(texts), "first_partial_after_clip_ms": first_partial,
            "first_final_after_clip_ms": first_final,
            "all_text_after_clip_ms": (time.monotonic() - start) * 1000 - duration_ms,
            "paced": True}


async def soniox_clip(key, pcm):
    from streaming_gateway import configuration, REGION_URLS, Tokens
    from websockets.asyncio.client import connect
    config = configuration("es", "en")
    config.pop("translation", None)  # ASR-only, no paid translation or fallback.
    async with connect(REGION_URLS["us"], additional_headers={"Authorization": "Bearer " + key},
                       open_timeout=8, close_timeout=1, max_size=256 * 1024,
                       compression=None) as socket:
        await socket.send(json.dumps(config))
        return await paced_transcribe(socket, pcm, Tokens())


async def assembly_clip(key, pcm):
    from assemblyai_streaming_gateway import assemblyai_session, _wait_begin, AssemblyBridge
    async with assemblyai_session(key, "es", "en", speech_model=MODELS["assemblyai"],
                                 llm_model="gemini-2.5-flash-lite", use_llm_gateway=False) as socket:
        await _wait_begin(socket)
        return await paced_transcribe(socket, pcm, AssemblyBridge(), assembly=True)


async def run_refs(clips, *, allowed, env, handlers=None):
    handlers = handlers or {"groq": groq_clip, "soniox": soniox_clip, "assemblyai": assembly_clip}
    report = {}
    for name, var in KEYS.items():
        if not allowed:
            report[name] = {"status": "skipped", "reason": "explicit opt-in not given"}
            continue
        key = env.get(var, "").strip()
        if not key:
            report[name] = {"status": "skipped", "reason": "API key not configured"}
            continue
        records, stopped = [], False
        for sample, pcm in clips:
            if stopped:
                result = {"text": "", "error": "circuit-open"}
            else:
                try:
                    result = await handlers[name](key, pcm)
                except Exception as exc:
                    # Never emit exceptions, provider bodies or keys.
                    result = {"text": "", "error": type(exc).__name__}
                    stopped = True
            records.append({"sample": sample, **result})
        report[name] = {"status": "failed" if stopped else "complete", "model": MODELS[name],
                        "paced": name != "groq", "summary": summarize(records)}
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--allow-cloud", action="store_true")
    mode.add_argument("--reuse-reference", type=Path, help="Existing reference summary from GitHub Actions; no paid requests")
    p.add_argument("--local-report", action="append", default=[], metavar="NAME=REPORT.json")
    p.add_argument("--limit", type=int, choices=range(1, 101), default=100)
    args = p.parse_args()
    clips = public_clips(args.corpus, args.limit)
    local = {}
    for arg in args.local_report:
        name, path = arg.split("=", 1)
        if not name or name in local:
            p.error("Local reports require distinct names")
        local[name] = matched_local(Path(path), clips)
    if args.reuse_reference:
        prior = json.loads(args.reuse_reference.read_text())
        if (prior["manifest_sha256"] != MANIFEST_SHA or prior["language"] != "es"
                or prior["clips"] != len(clips) or set(prior["references"]) != set(KEYS)):
            raise ValueError("Reference summary is from a different benchmark")
        references = prior["references"]
    else:
        references = asyncio.run(run_refs(clips, allowed=args.allow_cloud, env=os.environ))
    result = {"manifest_sha256": MANIFEST_SHA, "language": "es", "clips": len(clips),
              "local": local, "references": references,
              "not_a_deployment_approval": True,
              "timing_note": "Batch, virtual capture and paced streaming latency are distinct; compare WER on identical samples."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({name: value["status"] for name, value in result["references"].items()}))


if __name__ == "__main__":
    main()
