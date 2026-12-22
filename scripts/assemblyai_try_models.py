#!/usr/bin/env python3
"""Try LLM Gateway models until one returns translation (paid)."""
from __future__ import annotations

import asyncio
import json
import os
import wave
from pathlib import Path

from load_env import cloud_opt_in, load_repo_env
from assemblyai_streaming_gateway import assemblyai_session, _translation_text

WAV = Path(__file__).resolve().parents[1] / "bench-local/soniox-eval/audio/tts-es-04.wav"
FRAME = 3200
CANDIDATES = [
    "gemini-2.5-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
    "gpt-4o-mini",
    "gpt-4.1-mini",
    "claude-sonnet-4-6",
    "claude-3-5-haiku",
]


async def try_model(key: str, llm: str) -> str:
    with wave.open(str(WAV), "rb") as f:
        pcm = f.readframes(f.getnframes()) + bytes(1500 * 32)
    async with assemblyai_session(
        key, "es", "en", speech_model="assemblyai-stt-3-7-realtime-agent",
        llm_model=llm, context="software",
    ) as ws:
        translation = ""
        async for raw in ws:
            if isinstance(raw, bytes):
                continue
            msg = json.loads(raw)
            if msg.get("type") == "Begin":
                for pos in range(0, len(pcm), FRAME):
                    await ws.send(pcm[pos : pos + FRAME])
                await ws.send(json.dumps({"type": "ForceEndpoint"}))
            if msg.get("type") == "LLMGatewayResponse":
                translation = _translation_text(msg)
                err = msg.get("error") or msg.get("data", {}).get("message")
                if err and not translation:
                    return f"ERR: {err}"
                if translation:
                    return translation
            if msg.get("type") == "Termination":
                await ws.send(json.dumps({"type": "Terminate"}))
                return translation or "ERR: empty"
        return "ERR: closed"


async def main():
    load_repo_env()
    if not cloud_opt_in(False):
        raise SystemExit("VOXBRIDGE_ALLOW_CLOUD=1 required")
    key = os.environ.get("ASSEMBLYAI_API_KEY", "").strip()
    for llm in CANDIDATES:
        try:
            out = await try_model(key, llm)
        except Exception as exc:
            out = f"ERR: {exc}"
        print(f"{llm}: {out[:120]}")


if __name__ == "__main__":
    asyncio.run(main())