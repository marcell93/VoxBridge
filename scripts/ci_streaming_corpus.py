#!/usr/bin/env python3
"""Prepare 1,000 distinct, checksum-verified audio recordings without paid API keys."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import wave

import bench_speech as bench
from ci_streaming_scale import FLEURS, convert, distort, plan

HUMAN_PER_LANG = 400
TOTAL = 1000


def select_humans(folder, source, seen_audio):
    """Prefer distinct transcripts; repeated sentences from different recordings
    are eligible only if needed. Validation/test audio, not synthetic humans.
    FLEURS is read speech, not a spontaneous dialogue corpus.
    """
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    config, revision = FLEURS[source]
    rows, seen_text, deferred = [], set(), []
    target = "en" if source == "es" else "es"
    audio_dir = folder / "audio"

    def accept(item, split, index, *, repeated=False):
        raw, text, dataset_id, gender = item
        key = hashlib.sha256(raw).hexdigest()
        if key in seen_audio or not text or not bench.words(text):
            return False
        if text in seen_text and not repeated:
            return False
        clip_id = f"h-{source}-{len(rows):03d}"
        path = audio_dir / (clip_id + ".wav")
        with tempfile.NamedTemporaryFile(dir=folder, suffix=".audio") as src:
            src.write(raw)
            src.flush()
            convert(src.name, path)
        data = path.read_bytes()
        duration = bench.duration_ms(data)
        digest = hashlib.sha256(data).hexdigest()
        if not 1000 <= duration <= 15000 or digest in seen_audio:
            path.unlink()
            return False
        seen_audio.update((key, digest))
        seen_text.add(text)
        rows.append({"id": clip_id, "source": source, "target": target,
                     "text": text, "reference_translation": None, "topic": "human-read-speech",
                     "origin": "FLEURS", "voice": f"{config}:{gender}",
                     "condition": "original", "split": split, "dataset_id": str(dataset_id),
                     "row_index": index, "revision": revision, "repeated_transcript": repeated,
                     "duration_ms": duration, "sha256": digest})
        return True

    for split in ("validation", "test"):
        path = hf_hub_download("google/fleurs", repo_type="dataset", revision=revision,
                               filename=f"{config}/{split}-00000-of-00001.parquet")
        position = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=8):
            for record in batch.to_pylist():
                index = position
                position += 1
                audio = record.get("audio") or {}
                raw = audio.get("bytes")
                text = (record.get("raw_transcription") or record.get("transcription") or "").strip()
                if not raw or not text:
                    continue
                item = (raw, text, record.get("id", ""), record.get("gender", "unknown"))
                if text in seen_text:
                    # Save at most the indices, not audio blobs, to bound RAM.
                    deferred.append((split, path, index))
                    continue
                accept(item, split, index)
                if len(rows) == HUMAN_PER_LANG:
                    return rows
        print(f"{source} {split}: {len(rows)} unique transcripts so far", flush=True)

    # Some language splits repeat phrases across multiple independent recordings.
    # Revisit only those recorded rows; preserve honest accounting of repeated text.
    for split in ("validation", "test"):
        indices = {index for s, _, index in deferred if s == split}
        paths = {path for s, path, _ in deferred if s == split}
        if not indices:
            continue
        position = 0
        for batch in pq.ParquetFile(next(iter(paths))).iter_batches(batch_size=8):
            for record in batch.to_pylist():
                index = position
                position += 1
                if index not in indices:
                    continue
                raw = (record.get("audio") or {}).get("bytes")
                text = (record.get("raw_transcription") or record.get("transcription") or "").strip()
                if raw and text:
                    accept((raw, text, record.get("id", ""), record.get("gender", "unknown")),
                           split, index, repeated=text in seen_text)
                    if len(rows) == HUMAN_PER_LANG:
                        return rows
    raise ValueError(f"{source}: expected {HUMAN_PER_LANG} distinct recordings, got {len(rows)}; cannot claim 1000")


def prepare(folder):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "audio").mkdir(exist_ok=True)
    rows = plan()
    seen = set()
    for row in rows:
        raw = folder / "source.wav"
        wav = folder / "audio" / f"{row['id']}.wav"
        subprocess.run(["espeak-ng", "-v", row["voice"], "-s", str(row["speed"]),
                        "-w", str(raw), row["text"]], check=True, timeout=20)
        convert(raw, wav)
        distort(wav, row["condition"], row["id"])
        data = wav.read_bytes()
        row["duration_ms"], row["sha256"] = bench.duration_ms(data), hashlib.sha256(data).hexdigest()
        seen.add(row["sha256"])
    raw.unlink()
    for lang in ("es", "en"):
        rows.extend(select_humans(folder, lang, seen))
    verify(rows, folder)
    (folder / "manifest.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared {len(rows)} unique WAV recordings; 800 human, 200 synthetic; "
          f"{sum(r['duration_ms'] for r in rows)/60000:.1f} minutes", flush=True)
    for lang in ("es", "en"):
        group = [r for r in rows if r["source"] == lang]
        print(f"{lang}: {len(group)} recordings; {len({r['text'] for r in group})} distinct transcripts", flush=True)


def verify(rows, folder):
    if len(rows) != TOTAL or len({r["id"] for r in rows}) != TOTAL or len({r["sha256"] for r in rows}) != TOTAL:
        raise ValueError("Expected exactly 1000 distinct recordings")
    for lang in ("es", "en"):
        group = [r for r in rows if r["source"] == lang]
        if len(group) != 500 or sum(r["origin"] == "FLEURS" for r in group) != HUMAN_PER_LANG:
            raise ValueError("Expected 500 clips per language and 400 human recordings per language")
    for row in rows:
        p = folder / "audio" / f"{row['id']}.wav"
        data = p.read_bytes()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("Invalid wave hash")
        with wave.open(str(p), "rb") as f:
            if f.getframerate() != 16000 or f.getnchannels() != 1 or f.getsampwidth() != 2:
                raise ValueError("Expected mono PCM16 at 16 kHz")
        if not 100 <= bench.duration_ms(data) <= 25000:
            raise ValueError("Invalid clip duration")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(json.loads((args.folder / "manifest.json").read_text()), args.folder)
    else:
        prepare(args.folder.resolve())
