"""Experimental local HTTP adapter for native Moonshine Tiny/Small exports.

The existing Rust HTTP path sends completed VAD utterances, not live frames.
This adapter does not claim end-to-end streaming latency or promote a model.
"""
from __future__ import annotations

import argparse
import io
from pathlib import Path
from threading import Lock
import wave

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from local_streaming_asr import load_engine, replay

MAX_WAV = 2 * 1024 * 1024


def decode_wav(raw):
    try:
        with wave.open(io.BytesIO(raw), "rb") as audio:
            n = audio.getnframes()
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, 16000):
                raise ValueError()
            pcm = audio.readframes(n)
            if not 0 < n <= 30 * 16000 or len(pcm) != 2 * n:
                raise ValueError()
            return pcm
    except (ValueError, EOFError, wave.Error):
        raise HTTPException(400, "Expected complete mono 16 kHz PCM16 WAV (up to 30 s)") from None


def create_app(engines, size):
    app = FastAPI(title="VoxBridge local Moonshine ASR")
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    locks = {language: Lock() for language in engines}

    @app.middleware("http")
    async def reject_browser(request: Request, call_next):
        if request.method != "GET" and ("origin" in request.headers or "sec-fetch-site" in request.headers):
            return JSONResponse({"detail": "Browser requests are not supported"}, status_code=403)
        return await call_next(request)

    @app.get("/health")
    def health():
        return {"ok": True, "cloud": False, "provider": "moonshine", "size": size,
                "languages": sorted(engines), "save_clips": False, "live_streaming": False}

    @app.post("/v1/audio/transcriptions")
    def transcribe(file: UploadFile = File(...), language: str = Form("es"),
                   response_format: str = Form("json")):
        if language not in engines or response_format != "json":
            raise HTTPException(400, "Unsupported language or response format")
        raw = file.file.read(MAX_WAV + 1)
        if len(raw) > MAX_WAV:
            raise HTTPException(413, "Audio exceeds size limit")
        pcm = decode_wav(raw)
        with locks[language]:
            try:
                result = replay(engines[language], pcm)
            except Exception:
                raise HTTPException(503, "Local ASR failed") from None
        return {"text": result["text"], "language": language}

    return app


def main():
    import uvicorn
    from evaluate_rioplatense import configure_cpu, RUNTIME_FILES
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", choices=("tiny", "small"), required=True)
    p.add_argument("--es-dir", type=Path, help="Explicit Spanish native ORT export; otherwise download pretrained")
    p.add_argument("--en-dir", type=Path, help="Explicit English native ORT export; otherwise download pretrained")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if not 1 <= args.threads <= 16:
        p.error("Invalid thread count")
    for path in (args.es_dir, args.en_dir):
        if path is not None and not all((path / name).is_file() for name in RUNTIME_FILES):
            p.error("Explicit model directory must contain the full native ORT export")
    configure_cpu(args.threads)
    engines = {}
    try:
        for language, path in (("es", args.es_dir), ("en", args.en_dir)):
            engines[language] = load_engine("moonshine-" + args.size, language, args.threads, path)
        uvicorn.run(create_app(engines, args.size), host="127.0.0.1", port=8080, access_log=False)
    finally:
        for engine in engines.values():
            engine.close()


if __name__ == "__main__":
    main()
