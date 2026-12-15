#!/usr/bin/env python3
"""Import audio/video + SRT/VTT as labeled STT training clips.

Each subtitle cue → one 16 kHz mono WAV + gold text in voxbridge-clips/,
plus a corrections.jsonl row. Then rebuilds the voice pack and reloads STT.

This is supervised data (exact words per segment). Immediate effect: lexicon /
prompt pack. Real Whisper weight learning still needs a later fine-tune job
(VOXBRIDGE_ENABLE_FINETUNE=1 + idle queue).

Usage:
  python scripts/import_subtitled_audio.py mi_voz.wav subtitulos.srt
  python scripts/import_subtitled_audio.py llamada.mp4 subtitulos.vtt --max 200

Requires ffmpeg on PATH (or VOXBRIDGE_FFMPEG).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import unicodedata
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLIPS = Path(os.environ.get("VOXBRIDGE_CLIPS_DIR", ROOT / "voxbridge-clips"))
CORR = Path(os.environ.get("VOXBRIDGE_CORRECTIONS", ROOT / "voxbridge-corrections.jsonl"))
PACK = Path(os.environ.get("VOXBRIDGE_VOICE_PACK", ROOT / "voxbridge-voice-pack.json"))
STT_RELOAD = os.environ.get("VOXBRIDGE_STT_RELOAD", "http://127.0.0.1:8080/v1/reload")
FFMPEG = os.environ.get("VOXBRIDGE_FFMPEG") or shutil.which("ffmpeg") or "ffmpeg"

MIN_MS = int(os.environ.get("VOXBRIDGE_IMPORT_MIN_MS", "350"))
MAX_MS = int(os.environ.get("VOXBRIDGE_IMPORT_MAX_MS", "12000"))
PAD_MS = int(os.environ.get("VOXBRIDGE_IMPORT_PAD_MS", "40"))


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )
    text = re.sub(r"[¡!¿?.,;:\"'`]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def is_repetition_loop(text: str) -> bool:
    tokens = re.findall(r"\w+", text, flags=re.UNICODE)
    if len(tokens) < 4:
        return False
    norms = [normalize_text(t) for t in tokens if normalize_text(t)]
    if len(norms) < 4:
        return False
    run = max_run = 1
    for i in range(1, len(norms)):
        if norms[i] == norms[i - 1]:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 1
    if max_run >= 4:
        return True
    from collections import Counter

    top, cnt = Counter(norms).most_common(1)[0]
    return cnt >= 4 and cnt / float(len(norms)) >= 0.45


def parse_timestamp(raw: str) -> int:
    """SRT/VTT timestamp → milliseconds."""
    raw = raw.strip().replace(",", ".")
    parts = raw.split(":")
    if len(parts) == 3:
        h, m, s = parts
    elif len(parts) == 2:
        h = "0"
        m, s = parts
    else:
        raise ValueError(f"bad timestamp: {raw!r}")
    return int(h) * 3_600_000 + int(m) * 60_000 + int(round(float(s) * 1000))


def clean_cue_text(text: str) -> str:
    # Strip VTT/HTML-ish tags and speaker labels.
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"\{[^}]+\}", "", text)
    text = re.sub(r"^\s*[A-Za-zÁÉÍÓÚÑáéíóúñ][A-Za-zÁÉÍÓÚÑáéíóúñ\s]{0,24}:\s*", "", text)
    text = re.sub(r"\[[^\]]+\]", "", text)  # [música], [risas]
    text = re.sub(r"\([^)]+\)", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def parse_srt(path: Path) -> list[tuple[int, int, str]]:
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    blocks = re.split(r"\n\s*\n", raw.strip(), flags=re.MULTILINE)
    cues: list[tuple[int, int, str]] = []
    for block in blocks:
        lines = [ln.strip("\ufeff") for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        # Optional numeric index on first line.
        if re.fullmatch(r"\d+", lines[0]) and len(lines) >= 2:
            lines = lines[1:]
        if not lines or "-->" not in lines[0]:
            continue
        left, right = [p.strip() for p in lines[0].split("-->", 1)]
        right = right.split()[0]  # drop position hints
        try:
            start = parse_timestamp(left)
            end = parse_timestamp(right)
        except ValueError:
            continue
        text = clean_cue_text(" ".join(lines[1:]))
        if text:
            cues.append((start, end, text))
    return cues


def parse_vtt(path: Path) -> list[tuple[int, int, str]]:
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    # Drop WEBVTT header / NOTE / STYLE blocks loosely.
    cues: list[tuple[int, int, str]] = []
    blocks = re.split(r"\n\s*\n", raw.strip(), flags=re.MULTILINE)
    for block in blocks:
        lines = [ln.rstrip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        if lines[0].upper().startswith("WEBVTT") or lines[0].upper().startswith("NOTE"):
            continue
        if lines[0].upper().startswith("STYLE") or lines[0].upper().startswith("REGION"):
            continue
        if "-->" not in lines[0] and len(lines) >= 2 and "-->" in lines[1]:
            lines = lines[1:]
        if "-->" not in lines[0]:
            continue
        left, right = [p.strip() for p in lines[0].split("-->", 1)]
        right = right.split()[0]
        try:
            start = parse_timestamp(left)
            end = parse_timestamp(right)
        except ValueError:
            continue
        text = clean_cue_text(" ".join(lines[1:]))
        if text:
            cues.append((start, end, text))
    return cues


def load_cues(path: Path) -> list[tuple[int, int, str]]:
    ext = path.suffix.lower()
    if ext == ".srt":
        return parse_srt(path)
    if ext in (".vtt", ".webvtt"):
        return parse_vtt(path)
    # Try SRT first, then VTT.
    try:
        cues = parse_srt(path)
        if cues:
            return cues
    except Exception:
        pass
    return parse_vtt(path)


def extract_wav(media: Path, start_ms: int, end_ms: int, out_wav: Path) -> bool:
    start_ms = max(0, start_ms - PAD_MS)
    end_ms = end_ms + PAD_MS
    dur_ms = max(1, end_ms - start_ms)
    ss = start_ms / 1000.0
    t = dur_ms / 1000.0
    cmd = [
        FFMPEG,
        "-y",
        "-ss",
        f"{ss:.3f}",
        "-t",
        f"{t:.3f}",
        "-i",
        str(media),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(out_wav),
    ]
    try:
        r = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return r.returncode == 0 and out_wav.is_file() and out_wav.stat().st_size > 44
    except FileNotFoundError:
        print("ERROR: ffmpeg not found. Install ffmpeg or set VOXBRIDGE_FFMPEG.", file=sys.stderr)
        raise


def append_correction(heard: str, correct: str) -> None:
    row = {
        "ts_unix_ms": int(time.time() * 1000),
        "heard": heard,
        "correct": correct,
        "ok": True,
        "source": "subtitle_import",
    }
    with CORR.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def rebuild_pack() -> dict:
    phrases: list[str] = []
    seen: set[str] = set()
    labeled = 0
    if CLIPS.is_dir():
        for path in sorted(CLIPS.glob("*.json")):
            try:
                row = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not row.get("labeled"):
                continue
            labeled += 1
            t = (row.get("correct") or "").strip()
            key = t.lower()
            if t and key not in seen and not is_repetition_loop(t):
                seen.add(key)
                phrases.append(t)
    phrases = phrases[-80:]
    pack = {
        "updated_unix_ms": int(time.time() * 1000),
        "labeled_count": labeled,
        "phrases": phrases,
        "prompt_es": ", ".join(phrases[-20:]) if phrases else "",
    }
    PACK.write_text(json.dumps(pack, ensure_ascii=False, indent=2), encoding="utf-8")
    return pack


def notify_stt_reload() -> bool:
    try:
        req = urllib.request.Request(
            STT_RELOAD,
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return 200 <= resp.status < 300
    except Exception as exc:
        print(f"[import] STT reload skipped: {exc}")
        return False


def import_media(media: Path, subs: Path, max_cues: int, dry_run: bool) -> int:
    if not media.is_file():
        print(f"ERROR: media not found: {media}", file=sys.stderr)
        return 2
    if not subs.is_file():
        print(f"ERROR: subtitles not found: {subs}", file=sys.stderr)
        return 2
    if not shutil.which(FFMPEG) and not Path(FFMPEG).is_file():
        print(f"ERROR: ffmpeg not found ({FFMPEG})", file=sys.stderr)
        return 2

    cues = load_cues(subs)
    print(f"[import] media={media.name} subs={subs.name} cues={len(cues)}")
    CLIPS.mkdir(parents=True, exist_ok=True)

    imported = 0
    skipped = 0
    for start_ms, end_ms, text in cues:
        if imported >= max_cues:
            break
        dur = end_ms - start_ms
        if dur < MIN_MS or dur > MAX_MS:
            skipped += 1
            continue
        if is_repetition_loop(text) or len(normalize_text(text)) < 2:
            skipped += 1
            continue
        if dry_run:
            print(f"  would import {start_ms}-{end_ms}ms: {text!r}")
            imported += 1
            continue

        clip_id = f"sub{int(time.time() * 1000)}_{imported:04d}"
        wav_path = CLIPS / f"{clip_id}.wav"
        json_path = CLIPS / f"{clip_id}.json"
        if not extract_wav(media, start_ms, end_ms, wav_path):
            skipped += 1
            continue
        row = {
            "id": clip_id,
            "wav": str(wav_path),
            "heard": text,
            "correct": text,
            "labeled": True,
            "ok": True,
            "source": "subtitle_import",
            "subtitle_file": str(subs),
            "media_file": str(media),
            "start_ms": start_ms,
            "end_ms": end_ms,
            "audio_ms": dur,
            "labeled_ts": int(time.time() * 1000),
        }
        json_path.write_text(json.dumps(row, ensure_ascii=False, indent=0), encoding="utf-8")
        append_correction(text, text)
        with (CLIPS / "index.jsonl").open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {"id": clip_id, "wav": str(wav_path), "heard": text, "correct": text},
                    ensure_ascii=False,
                )
                + "\n"
            )
        imported += 1
        if imported % 25 == 0:
            print(f"[import] … {imported} clips")

    if dry_run:
        print(f"[import] dry-run ok would_import={imported} skipped={skipped}")
        return 0

    pack = rebuild_pack()
    reloaded = notify_stt_reload()
    print(
        f"[import] done imported={imported} skipped={skipped} "
        f"pack_phrases={len(pack.get('phrases', []))} stt_reload={reloaded}"
    )
    print(
        "Tip: lexicon/prompt updates now. For Whisper *weights*, enable "
        "VOXBRIDGE_ENABLE_FINETUNE=1 and let the idle trainer queue a job "
        f"(need ~50+ labeled WAVs; you now have more in {CLIPS})."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Import audio/video + SRT/VTT as STT training clips")
    ap.add_argument("media", type=Path, help="Audio or video file (wav/mp3/mp4/…)")
    ap.add_argument("subs", type=Path, help="Subtitle file (.srt or .vtt)")
    ap.add_argument("--max", type=int, default=500, help="Max cues to import (default 500)")
    ap.add_argument("--dry-run", action="store_true", help="Parse only, do not write clips")
    args = ap.parse_args()
    return import_media(args.media.resolve(), args.subs.resolve(), args.max, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
