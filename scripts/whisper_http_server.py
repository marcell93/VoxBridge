#!/usr/bin/env python3
"""Minimal OpenAI-compatible Whisper HTTP server for VoxBridge (faster-whisper).

POST /v1/audio/transcriptions  (multipart form: file=..., optional language=)

Decodes WAV in-process (wave module) to avoid PyAV/Python 3.14 incompatibilities.
"""

from __future__ import annotations

import io
import os
import struct
import tempfile
import wave
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
import uvicorn

MODEL_SIZE = os.environ.get("VOXBRIDGE_WHISPER_MODEL", "base")
DEVICE = os.environ.get("VOXBRIDGE_WHISPER_DEVICE", "cpu")
COMPUTE = os.environ.get("VOXBRIDGE_WHISPER_COMPUTE", "int8")

app = FastAPI(title="VoxBridge Whisper STT")
_model = None


def get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel

        print(f"Loading faster-whisper model={MODEL_SIZE} device={DEVICE} compute={COMPUTE}")
        _model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE)
    return _model


def pcm16_mono_f32(raw: bytes, sample_rate_hint: int = 16000) -> tuple[np.ndarray, int]:
    """Decode WAV bytes or raw PCM16 LE mono into float32 [-1, 1]."""
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        with wave.open(io.BytesIO(raw), "rb") as wf:
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if width != 2:
            raise ValueError(f"unsupported sample width {width}")
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
        return samples, rate
    # Assume raw PCM16 LE mono @ hint rate (VoxBridge fallback).
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, sample_rate_hint


@app.get("/health")
def health():
    return {"ok": True, "model": MODEL_SIZE}


@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
    response_format: Optional[str] = Form("json"),
):
    raw = await file.read()
    try:
        audio, rate = pcm16_mono_f32(raw)
    except Exception as exc:
        return JSONResponse({"error": f"decode failed: {exc}"}, status_code=400)

    # faster-whisper expects 16 kHz; resample naively if needed.
    if rate != 16000 and len(audio) > 0:
        duration = len(audio) / float(rate)
        target_len = max(1, int(duration * 16000))
        x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)

    whisper = get_model()
    segments, info = whisper.transcribe(
        audio,
        language=language or None,
        beam_size=1,
        # Off: short call utterances were often dropped by the internal VAD.
        vad_filter=False,
    )
    text = "".join(seg.text for seg in segments).strip()
    if response_format == "text":
        return PlainTextResponse(text)
    return JSONResponse(
        {
            "text": text,
            "language": getattr(info, "language", language),
        }
    )


if __name__ == "__main__":
    get_model()
    host = os.environ.get("VOXBRIDGE_WHISPER_HOST", "127.0.0.1")
    port = int(os.environ.get("VOXBRIDGE_WHISPER_PORT", "8080"))
    uvicorn.run(app, host=host, port=port, log_level="info")
