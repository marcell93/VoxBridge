#!/usr/bin/env python3
"""Optional voice-clone TTS for VoxBridge (uses your calibration reference WAV).

POST /v1/tts  JSON {text, language, speaker_wav?} → WAV/PCM
GET  /health

Engines (first available wins):
  1. Coqui YourTTS — lighter clone, works on CPU with ~few GB RAM
  2. Coqui XTTS-v2 — better clone, heavy (often OOMs next to Whisper/MT)
  3. Fallback: proxy to Piper on :8081 (no clone)

Requires: D:\\Dev\\voxbridge-xtts-venv (Python 3.12 + coqui-tts).
Set VOXBRIDGE_VOICE_REF to your reference WAV (build_voice_reference.py).
Default port: 8083 — point voxbridge.toml tts_endpoint here.
"""

from __future__ import annotations

import os
import time
import wave
from pathlib import Path
from typing import Optional

import requests
from fastapi import FastAPI
from fastapi.responses import Response
from pydantic import BaseModel
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
VOICE_REF = Path(
    os.environ.get("VOXBRIDGE_VOICE_REF", str(ROOT / "voxbridge-voice-ref.wav"))
)
PIPER_FALLBACK = os.environ.get("VOXBRIDGE_PIPER_TTS", "http://127.0.0.1:8081/v1/tts")
PORT = int(os.environ.get("VOXBRIDGE_CLONE_TTS_PORT", "8083"))
# Keep model downloads off the full C: drive when possible.
os.environ.setdefault("HF_HOME", r"D:\Dev\hf-cache")
os.environ.setdefault("TORCH_HOME", r"D:\Dev\torch-cache")
# Non-interactive CPML acceptance for XTTS (personal / non-commercial use).
os.environ.setdefault("COQUI_TOS_AGREED", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
Path(os.environ["HF_HOME"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["TORCH_HOME"]).mkdir(parents=True, exist_ok=True)

# Prefer YourTTS: fits in RAM alongside Whisper+MT. XTTS often OOMs on this machine.
CLONE_MODELS = [
    ("your_tts", "tts_models/multilingual/multi-dataset/your_tts"),
    ("xtts_v2", "tts_models/multilingual/multi-dataset/xtts_v2"),
]

app = FastAPI(title="VoxBridge Clone TTS")
_engine = None
_engine_name = "none"


def try_load_cloner() -> bool:
    global _engine, _engine_name
    try:
        from TTS.api import TTS
    except Exception as exc:
        print(f"TTS package unavailable: {exc}")
        return False

    print(f"  HF_HOME={os.environ.get('HF_HOME')} voice_ref={VOICE_REF}")
    for short, model_name in CLONE_MODELS:
        print(f"Loading {short} ({model_name})…")
        try:
            tts = TTS(model_name, gpu=False)
            _engine = tts
            _engine_name = short
            print(f"{short} ready")
            return True
        except Exception as exc:
            print(f"{short} unavailable: {exc}")
            _engine = None
            continue
    return False


def get_engine():
    global _engine_name
    if _engine is None and _engine_name == "none":
        if not try_load_cloner():
            _engine_name = "piper_fallback"
    return _engine


class TtsRequest(BaseModel):
    text: str
    language: Optional[str] = "en"
    speaker_wav: Optional[str] = None


@app.get("/health")
def health():
    get_engine()
    ref_ok = VOICE_REF.is_file()
    ref_sec = 0.0
    if ref_ok:
        try:
            with wave.open(str(VOICE_REF), "rb") as wf:
                ref_sec = wf.getnframes() / float(wf.getframerate() or 16000)
        except Exception:
            pass
    cloning = _engine_name in ("your_tts", "xtts_v2") and ref_ok
    return {
        "ok": True,
        "engine": _engine_name,
        "voice_ref": str(VOICE_REF),
        "voice_ref_ok": ref_ok,
        "voice_ref_sec": round(ref_sec, 2),
        "cloning": cloning,
        "note": (
            f"Cloning active ({_engine_name})"
            if cloning
            else "Need coqui-tts + voxbridge-voice-ref.wav; else Piper fallback"
        ),
    }


def piper_proxy(text: str, language: str) -> Response:
    r = requests.post(
        PIPER_FALLBACK,
        json={"text": text, "language": language},
        timeout=60,
    )
    r.raise_for_status()
    return Response(content=r.content, media_type="application/octet-stream")


def clone_lang(lang: str) -> str:
    """Map pipeline language to YourTTS / XTTS codes."""
    lang = (lang or "en")[:2].lower()
    # YourTTS: en, fr-fr, pt-br. XTTS: en, es, …
    if _engine_name == "your_tts":
        return {"en": "en", "fr": "fr-fr", "pt": "pt-br"}.get(lang, "en")
    return {"en": "en", "es": "es", "pt": "pt", "fr": "fr", "de": "de", "it": "it"}.get(
        lang, "en"
    )


@app.post("/v1/tts")
def tts(req: TtsRequest):
    text = (req.text or "").strip()
    if not text:
        return Response(content=b"", media_type="application/octet-stream")

    lang = (req.language or "en")[:2].lower()
    speaker = Path(req.speaker_wav) if req.speaker_wav else VOICE_REF
    engine = get_engine()

    if _engine_name in ("your_tts", "xtts_v2") and engine is not None and speaker.is_file():
        out_path = ROOT / "voxbridge-clips" / "_clone_out.wav"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        try:
            engine.tts_to_file(
                text=text,
                file_path=str(out_path),
                speaker_wav=str(speaker),
                language=clone_lang(lang),
            )
            data = out_path.read_bytes()
            ms = int((time.perf_counter() - t0) * 1000)
            print(f"[clone-tts] engine={_engine_name} ms={ms} bytes={len(data)} text={text!r}")
            return Response(content=data, media_type="audio/wav")
        except Exception as exc:
            print(f"[clone-tts] {_engine_name} failed, Piper fallback: {exc}")
            return piper_proxy(text, lang)

    return piper_proxy(text, lang)


if __name__ == "__main__":
    get_engine()
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="info")
