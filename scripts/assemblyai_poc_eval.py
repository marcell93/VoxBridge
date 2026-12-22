#!/usr/bin/env python3
"""Run a few paced clips against the AssemblyAI POC gateway (paid, opt-in).

Start the gateway first:
  python scripts/assemblyai_streaming_gateway.py --allow-cloud

Then:
  python scripts/assemblyai_poc_eval.py --allow-cloud
"""
from __future__ import annotations

import argparse
import asyncio
import json
import struct
import time
import wave
from pathlib import Path

from load_env import cloud_opt_in, load_repo_env

FRAME = 3200
TAIL_MS = 1500
PORT = 8086

CLIPS = [
    ("clip-01", "Hola, ¿podés compartir la pantalla un momento?"),
    ("clip-02", "No subas eso a producción todavía, por favor."),
    ("clip-03", "La reunión es el jueves de mañana, no el martes."),
]


async def stream_wav(port: int, clip_id: str, pcm: bytes, *, source: str = "es", target: str = "en"):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(json.dumps({"source": source, "target": target}).encode() + b"\n")
    await writer.drain()
    first = json.loads(await asyncio.wait_for(reader.readline(), 15))
    if first.get("kind") != "ready":
        raise RuntimeError(first.get("text", "gateway not ready"))

    data = pcm + bytes(TAIL_MS * 32)
    start = time.monotonic()
    transcripts: list[str] = []
    translations: list[str] = []
    speech: list[str] = []
    first_speech_ms = None

    async def upload():
        for pos in range(0, len(data), FRAME):
            chunk = data[pos : pos + FRAME]
            await asyncio.sleep(max(0, start + (pos + len(chunk)) / 32000 - time.monotonic()))
            writer.write(struct.pack("<I", len(chunk)) + chunk)
            await writer.drain()
        writer.write(struct.pack("<I", 0))
        await writer.drain()

    async def read():
        nonlocal first_speech_ms
        while True:
            raw = await asyncio.wait_for(reader.readline(), 30)
            if not raw:
                raise RuntimeError("gateway closed early")
            event = json.loads(raw)
            kind = event.get("kind")
            if kind == "error":
                raise RuntimeError(event.get("text", "stream error"))
            if kind == "finished":
                return
            text = event.get("text", "")
            if kind == "transcript" and text:
                transcripts.append(text)
            elif kind == "translation" and text:
                translations.append(text)
            elif kind == "speech" and text:
                speech.append(text)
                if first_speech_ms is None:
                    first_speech_ms = (time.monotonic() - start) * 1000

    await asyncio.gather(upload(), read())
    writer.close()
    await writer.wait_closed()
    return {
        "id": clip_id,
        "transcript": " ".join(transcripts),
        "translation": " ".join(translations),
        "speech": speech,
        "first_speech_ms": first_speech_ms,
    }


def load_pcm(path: Path) -> bytes:
    with wave.open(str(path), "rb") as f:
        if f.getnchannels() != 1 or f.getsampwidth() != 2 or f.getframerate() != 16000:
            raise ValueError(f"expected mono PCM16 16 kHz: {path}")
        return f.readframes(f.getnframes())


def _pick_clips(corpus_dir: Path, limit: int = 5) -> list[tuple[str, bytes]]:
    items = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    audio = corpus_dir / "audio"
    order = (
        "conv-ar-01",
        "conv-ar-03",
        "tts-es-04",
        "fleurs-es-00",
        "tts-es-01",
    )
    by_id = {row["id"]: row for row in items}
    chosen = [by_id[cid] for cid in order if cid in by_id][:limit]
    if not chosen:
        chosen = [row for row in items if row.get("source") == "es"][:limit]
    return [
        (row["id"], load_pcm(audio / row["wav"]))
        for row in chosen
    ]


async def main_async(port: int, corpus_dir: Path | None):
    repo = Path(__file__).resolve().parents[1]
    default_corpus = repo / "bench-local" / "soniox-eval"
    if corpus_dir is None and (default_corpus / "manifest.json").is_file():
        corpus_dir = default_corpus
    if corpus_dir and (corpus_dir / "manifest.json").is_file():
        clips = _pick_clips(corpus_dir)
    else:
        import subprocess

        folder = Path(__file__).resolve().parents[1] / "bench-local" / "assemblyai-poc" / "audio"
        folder.mkdir(parents=True, exist_ok=True)
        clips = []
        for clip_id, text in CLIPS:
            wav = folder / f"{clip_id}.wav"
            if not wav.is_file():
                raw = folder / f"{clip_id}-src.wav"
                subprocess.run(
                    ["espeak-ng", "-v", "es-419", "-s", "148", "-w", str(raw), text],
                    check=True,
                )
                subprocess.run(
                    [
                        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(raw), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                        str(wav),
                    ],
                    check=True,
                )
                raw.unlink(missing_ok=True)
            clips.append((clip_id, load_pcm(wav)))

    rows = []
    for clip_id, pcm in clips:
        print(f"streaming {clip_id}...", flush=True)
        rows.append(await stream_wav(port, clip_id, pcm))
    out = Path(__file__).resolve().parents[1] / "bench-local" / "assemblyai-poc-results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {out}", flush=True)
    for row in rows:
        fs = row.get("first_speech_ms")
        fs_txt = f"{fs:.0f} ms" if fs is not None else "n/a"
        print(f"\n{row['id']}  first speech: {fs_txt}")
        print(f"  STT: {row['transcript']}")
        print(f"  MT:  {row['translation']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-cloud", action="store_true")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=None,
        help="Optional bench-local dir with manifest.json + wav paths",
    )
    load_repo_env()
    args = parser.parse_args()
    if not cloud_opt_in(args.allow_cloud):
        parser.error("Explicit --allow-cloud or VOXBRIDGE_ALLOW_CLOUD=1 is required")
    import os
    if not os.environ.get("ASSEMBLYAI_API_KEY", "").strip():
        parser.error("Set ASSEMBLYAI_API_KEY")
    asyncio.run(main_async(args.port, args.corpus_dir))


if __name__ == "__main__":
    main()