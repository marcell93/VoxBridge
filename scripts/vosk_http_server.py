#!/usr/bin/env python3
"""Fast Spanish STT for VoxBridge via Vosk (Kaldi).

Same OpenAI-compatible endpoint as Whisper:
  POST /v1/audio/transcriptions  (multipart: file=wav, language=es)

Typical CPU latency for a short utterance: ~100–400 ms (vs ~1 s Whisper base).
"""

from __future__ import annotations

import io
import json
import os
import time
import wave
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
import uvicorn
from vosk import KaldiRecognizer, Model, SetLogLevel

MODEL_DIR = os.environ.get(
    "VOXBRIDGE_VOSK_MODEL",
    r"D:\Dev\voxbridge-models\vosk\vosk-model-small-es-0.42",
)
SAMPLE_RATE = 16000
MIN_AUDIO_RMS = float(os.environ.get("VOXBRIDGE_VOSK_MIN_RMS", "0.01"))

SetLogLevel(-1)
app = FastAPI(title="VoxBridge Vosk STT")
_model: Optional[Model] = None


def get_model() -> Model:
    global _model
    if _model is None:
        if not os.path.isdir(MODEL_DIR):
            raise RuntimeError(f"Vosk model not found: {MODEL_DIR}")
        print(f"Loading Vosk model from {MODEL_DIR}")
        _model = Model(MODEL_DIR)
    return _model


def pcm16_mono_f32(raw: bytes, sample_rate_hint: int = SAMPLE_RATE) -> tuple[np.ndarray, int]:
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
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, sample_rate_hint


def to_16k_pcm16(audio: np.ndarray, rate: int) -> bytes:
    if rate != SAMPLE_RATE and len(audio) > 0:
        duration = len(audio) / float(rate)
        target_len = max(1, int(duration * SAMPLE_RATE))
        x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)
    return pcm.tobytes()


@app.get("/health")
def health():
    return {"ok": True, "engine": "vosk", "model": MODEL_DIR}


@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
    response_format: Optional[str] = Form("json"),
):
    t0 = time.perf_counter()
    raw = await file.read()
    try:
        audio, rate = pcm16_mono_f32(raw)
    except Exception as exc:
        return JSONResponse({"error": f"decode failed: {exc}"}, status_code=400)

    audio_ms = int(round(1000.0 * len(audio) / float(rate or SAMPLE_RATE))) if len(audio) else 0
    rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0

    if len(audio) < 1600 or rms < MIN_AUDIO_RMS:
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
        print(f"[stt-vosk] skip quiet audio_ms={audio_ms} rms={rms:.4f}")
        if response_format == "text":
            return PlainTextResponse("")
        return JSONResponse(
            {
                "text": "",
                "language": language or "es",
                "duration_ms": audio_ms,
                "inference_ms": elapsed_ms,
                "engine": "vosk",
                "skipped": "low_rms",
                "rms": rms,
            }
        )

    pcm = to_16k_pcm16(audio, rate)
    rec = KaldiRecognizer(get_model(), SAMPLE_RATE)
    rec.SetWords(True)

    # Feed in chunks; AcceptWaveform returns True when a phrase ended mid-buffer.
    chunk = 4000  # 0.25 s of int16 mono @ 16 kHz
    parts: list[str] = []
    for i in range(0, len(pcm), chunk):
        if rec.AcceptWaveform(pcm[i : i + chunk]):
            try:
                partial = json.loads(rec.Result()).get("text", "").strip()
            except Exception:
                partial = ""
            if partial:
                parts.append(partial)

    try:
        final = json.loads(rec.FinalResult()).get("text", "").strip()
    except Exception:
        final = ""
    if final:
        parts.append(final)

    text = " ".join(parts).strip()
    # Vosk often returns lowercase without punctuation — fine for MT.
    if text:
        text = text[0].upper() + text[1:]

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    print(
        f"[stt-vosk] audio_ms={audio_ms} rms={rms:.4f} stt_ms={elapsed_ms} text={text!r}"
    )

    if response_format == "text":
        return PlainTextResponse(text)
    return JSONResponse(
        {
            "text": text,
            "language": language or "es",
            "duration_ms": audio_ms,
            "inference_ms": elapsed_ms,
            "engine": "vosk",
            "model": os.path.basename(MODEL_DIR),
            "rms": rms,
        }
    )


if __name__ == "__main__":
    get_model()
    host = os.environ.get("VOXBRIDGE_VOSK_HOST", "127.0.0.1")
    port = int(os.environ.get("VOXBRIDGE_VOSK_PORT", "8080"))
    uvicorn.run(app, host=host, port=port, log_level="info")
