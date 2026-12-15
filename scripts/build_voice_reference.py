#!/usr/bin/env python3
"""Build a speaker-reference WAV from calibration / labeled clips.

Piper cannot clone a voice. Cloners (OpenVoice / XTTS) need a clean reference
sample of *your* speech — ideally 6–20 seconds. This script concatenates the
best labeled clips from `voxbridge-clips/` into `voxbridge-voice-ref.wav`.

Called after calibration succeeds and by the background trainer.
"""

from __future__ import annotations

import json
import os
import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CLIPS = Path(os.environ.get("VOXBRIDGE_CLIPS_DIR", ROOT / "voxbridge-clips"))
OUT = Path(os.environ.get("VOXBRIDGE_VOICE_REF", ROOT / "voxbridge-voice-ref.wav"))
META = Path(os.environ.get("VOXBRIDGE_VOICE_REF_META", ROOT / "voxbridge-voice-ref.json"))
TARGET_SR = 16000
MIN_SEC = float(os.environ.get("VOXBRIDGE_VOICE_REF_MIN_SEC", "6"))
MAX_SEC = float(os.environ.get("VOXBRIDGE_VOICE_REF_MAX_SEC", "20"))


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"bad sample width {sw} in {path}")
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        samples = samples.reshape(-1, ch).mean(axis=1)
    return samples, sr


def resample(audio: np.ndarray, sr: int, target: int) -> np.ndarray:
    if sr == target or len(audio) == 0:
        return audio.astype(np.float32)
    duration = len(audio) / float(sr)
    n = max(1, int(duration * target))
    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=n, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def collect_candidates() -> list[tuple[Path, str, float]]:
    """Return (wav_path, correct_text, rms) for labeled clips, loudest first."""
    rows: list[tuple[Path, str, float]] = []
    if not CLIPS.is_dir():
        return rows
    for jp in sorted(CLIPS.glob("*.json")):
        try:
            meta = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not meta.get("labeled"):
            continue
        wav = Path(meta.get("wav") or jp.with_suffix(".wav"))
        if not wav.is_file():
            continue
        try:
            audio, sr = read_wav(wav)
            audio = resample(audio, sr, TARGET_SR)
            if len(audio) < TARGET_SR // 2:
                continue
            rms = float(np.sqrt(np.mean(np.square(audio))))
            text = (meta.get("correct") or meta.get("heard") or "").strip()
            rows.append((wav, text, rms))
        except Exception:
            continue
    rows.sort(key=lambda r: r[2], reverse=True)
    return rows


def build() -> dict:
    cands = collect_candidates()
    if not cands:
        return {"ok": False, "error": "no labeled clips yet — finish voice calibration first"}

    pieces: list[np.ndarray] = []
    used: list[str] = []
    total = 0
    max_samples = int(MAX_SEC * TARGET_SR)
    min_samples = int(MIN_SEC * TARGET_SR)

    for wav, text, rms in cands:
        audio, sr = read_wav(wav)
        audio = resample(audio, sr, TARGET_SR)
        # Soft fade to avoid clicks.
        fade = min(160, len(audio) // 10)
        if fade > 0:
            audio[:fade] *= np.linspace(0, 1, fade)
            audio[-fade:] *= np.linspace(1, 0, fade)
        remain = max_samples - total
        if remain <= 0:
            break
        chunk = audio[:remain]
        pieces.append(chunk)
        used.append(f"{wav.name} rms={rms:.3f} text={text!r}")
        total += len(chunk)
        if total >= min_samples and len(pieces) >= 2:
            # Prefer at least 2 phrases once we hit MIN_SEC.
            if total >= min_samples:
                pass
        if total >= max_samples:
            break

    if total < TARGET_SR:  # <1s
        return {"ok": False, "error": "not enough clean audio yet", "clips": len(cands)}

    out = np.concatenate(pieces)
    pcm = np.clip(out * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(OUT), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SR)
        wf.writeframes(pcm.tobytes())

    meta = {
        "ok": True,
        "path": str(OUT),
        "sample_rate": TARGET_SR,
        "duration_sec": round(len(out) / TARGET_SR, 2),
        "clips_used": len(pieces),
        "candidates": len(cands),
        "sources": used,
        "note": "Reference for voice cloning TTS (OpenVoice/XTTS). Piper cannot use this.",
    }
    META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[voice-ref] wrote {OUT} ({meta['duration_sec']}s from {meta['clips_used']} clips)")
    return meta


if __name__ == "__main__":
    result = build()
    if not result.get("ok"):
        print(json.dumps(result, ensure_ascii=False))
        sys.exit(1)
    print(json.dumps(result, ensure_ascii=False, indent=2))
