#!/usr/bin/env python3
"""Warm Piper TTS HTTP server for VoxBridge (keeps the voice loaded in memory).

POST /v1/tts  JSON {"text":"...","language":"en"}  → mono PCM16 WAV at the voice sample rate
GET  /health
"""

from __future__ import annotations

import io
import os
import wave
from threading import Lock

from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel
import uvicorn

MODEL = os.environ.get(
    "VOXBRIDGE_PIPER_MODEL",
    r"D:\Dev\voxbridge-models\voices\en_US-lessac-medium\en_US-lessac-medium.onnx",
)

app = FastAPI(title="VoxBridge Piper TTS")
_load_lock = Lock()
_voices = {}
MODELS = {"en": MODEL}
if os.environ.get("VOXBRIDGE_PIPER_MODEL_ES"):
    MODELS["es"] = os.environ["VOXBRIDGE_PIPER_MODEL_ES"]


def get_voice(language="en"):
    model = MODELS.get(language, MODEL)
    with _load_lock:
        if model not in _voices:
            import onnxruntime as ort

            ort.disable_telemetry_events()
            try:
                from piper_tts import PiperVoice
            except ImportError:
                from piper import PiperVoice

            print(f"Loading Piper voice: {model}")
            voice = PiperVoice.load(model)
            rate = int(getattr(getattr(voice, "config", None), "sample_rate", 22050))
            _voices[model] = (voice, rate)
            print(f"Piper ready @ {rate} Hz")
    return _voices[model]


class TtsRequest(BaseModel):
    text: str
    language: str | None = "en"


@app.get("/health")
def health():
    _, rate = get_voice()
    for lang in MODELS:
        get_voice(lang)
    return {"ok": True, "model": MODEL, "sample_rate": rate, "languages": sorted(MODELS)}


@app.post("/v1/tts")
def tts(req: TtsRequest):
    text = (req.text or "").strip()
    if not text:
        return Response(content=b"", media_type="application/octet-stream")

    voice, sample_rate = get_voice(req.language)
    buf = io.BytesIO()
    # piper-tts: synthesize returns audio chunks or write to wav
    try:
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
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
            wf.setframerate(sample_rate)
            voice.synthesize_wav(text, wf)

    raw = buf.getvalue()
    return Response(content=raw, media_type="audio/wav")


if __name__ == "__main__":
    get_voice()
    host = os.environ.get("VOXBRIDGE_PIPER_HOST", "127.0.0.1")
    port = int(os.environ.get("VOXBRIDGE_PIPER_PORT", "8081"))
    uvicorn.run(app, host=host, port=port, log_level="info")
