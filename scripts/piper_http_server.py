#!/usr/bin/env python3
"""Warm Piper TTS HTTP server for VoxBridge (keeps the voice loaded in memory).

POST /v1/tts  JSON {"text":"...","language":"en"}  → raw PCM s16le mono @ voice sample rate
GET  /health
"""

from __future__ import annotations

import io
import os
import wave
from functools import lru_cache

from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel
import uvicorn

MODEL = os.environ.get(
    "VOXBRIDGE_PIPER_MODEL",
    r"D:\Dev\voxbridge-models\voices\en_US-lessac-medium\en_US-lessac-medium.onnx",
)

app = FastAPI(title="VoxBridge Piper TTS")
_voice = None
_sample_rate = 22050


def get_voice():
    global _voice, _sample_rate
    if _voice is None:
        from piper import PiperVoice

        print(f"Loading Piper voice: {MODEL}")
        _voice = PiperVoice.load(MODEL)
        _sample_rate = int(getattr(_voice, "config", None) and getattr(_voice.config, "sample_rate", 22050) or 22050)
        # piper-tts API variants
        try:
            _sample_rate = int(_voice.config.sample_rate)
        except Exception:
            pass
        print(f"Piper ready @ {_sample_rate} Hz")
    return _voice


class TtsRequest(BaseModel):
    text: str
    language: str | None = "en"


@app.get("/health")
def health():
    get_voice()
    return {"ok": True, "model": MODEL, "sample_rate": _sample_rate}


@app.post("/v1/tts")
def tts(req: TtsRequest):
    text = (req.text or "").strip()
    if not text:
        return Response(content=b"", media_type="application/octet-stream")

    voice = get_voice()
    buf = io.BytesIO()
    # piper-tts: synthesize returns audio chunks or write to wav
    try:
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(_sample_rate)
            # Newer piper-tts API
            if hasattr(voice, "synthesize"):
                for chunk in voice.synthesize(text):
                    audio = getattr(chunk, "audio_int16_bytes", None)
                    if audio is None and hasattr(chunk, "audio_int16"):
                        audio = chunk.audio_int16.tobytes()
                    if audio:
                        wf.writeframes(audio)
            else:
                voice.synthesize_wav(text, wf)
    except TypeError:
        # Fallback older API: synthesize_wav(text, wav_file)
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(_sample_rate)
            voice.synthesize_wav(text, wf)

    raw = buf.getvalue()
    # Strip WAV header → raw PCM for VoxBridge HttpTts (also accepts RIFF)
    return Response(content=raw, media_type="audio/wav")


if __name__ == "__main__":
    get_voice()
    host = os.environ.get("VOXBRIDGE_PIPER_HOST", "127.0.0.1")
    port = int(os.environ.get("VOXBRIDGE_PIPER_PORT", "8081"))
    uvicorn.run(app, host=host, port=port, log_level="info")
