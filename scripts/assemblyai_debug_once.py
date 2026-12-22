#!/usr/bin/env python3
"""One clip, log raw AssemblyAI websocket JSON types (paid, opt-in)."""
from __future__ import annotations

import asyncio
import json
import os
import wave
from pathlib import Path

from load_env import cloud_opt_in, load_repo_env
from assemblyai_streaming_gateway import assemblyai_session

WAV = Path(__file__).resolve().parents[1] / "bench-local/soniox-eval/audio/tts-es-04.wav"
FRAME = 3200


async def main():
    load_repo_env()
    if not cloud_opt_in(False):
        raise SystemExit("Set VOXBRIDGE_ALLOW_CLOUD=1")
    key = os.environ.get("ASSEMBLYAI_API_KEY", "").strip()
    if not key:
        raise SystemExit("ASSEMBLYAI_API_KEY missing")
    llm = os.environ.get("ASSEMBLYAI_LLM_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"
    with wave.open(str(WAV), "rb") as f:
        pcm = f.readframes(f.getnframes()) + bytes(1500 * 32)

    async with assemblyai_session(
        key, "es", "en", speech_model="assemblyai-stt-3-7-realtime-agent",
        llm_model=llm, context="software",
    ) as ws:
        begun = False
        sent_end = False
        deadline = asyncio.get_running_loop().time() + 25
        while asyncio.get_running_loop().time() < deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), 5)
            except asyncio.TimeoutError:
                if sent_end:
                    await ws.send(json.dumps({"type": "Terminate"}))
                continue
            if isinstance(raw, bytes):
                continue
            msg = json.loads(raw)
            typ = msg.get("type")
            print(typ, json.dumps(msg, ensure_ascii=False)[:800])
            if typ == "Begin" and not begun:
                begun = True
                for pos in range(0, len(pcm), FRAME):
                    await ws.send(pcm[pos : pos + FRAME])
                await ws.send(json.dumps({"type": "ForceEndpoint"}))
                sent_end = True
            if typ == "Termination":
                await ws.send(json.dumps({"type": "Terminate"}))
                break


if __name__ == "__main__":
    asyncio.run(main())