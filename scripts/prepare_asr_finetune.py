"""Validate consented speech data and create local Moonshine training manifests.

Never uploads audio. The 1,000-clip evaluation manifest is required and is not
used for training. Exact waveform-file hashes and normalized transcripts are
screened; this cannot detect all re-encodings or near-duplicates.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import wave

from local_translation_data import normalize


def prepare(manifest: Path, heldout: Path, output: Path, language: str):
    reserved = json.loads(heldout.read_text(encoding="utf-8"))
    if len(reserved) != 1000 or len({row["sha256"] for row in reserved}) != 1000:
        raise ValueError("Expected the complete 1000-clip benchmark manifest")
    reserved_hash = {row["sha256"] for row in reserved}
    reserved_text = {normalize(row["text"]) for row in reserved if row["source"] == language}
    partitions = {name: [] for name in ("train", "dev", "test")}
    groups, texts, hashes = {}, {}, set()
    with manifest.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if not {"audio", "text", "language", "speaker", "session", "split", "license"}.issubset(reader.fieldnames or []):
            raise ValueError("Missing manifest columns")
        for row in reader:
            if row["language"] not in ("es", "en"):
                raise ValueError("Unsupported language")
            if row["language"] != language:
                continue
            text = normalize(row["text"])
            if row["split"] not in partitions or not text or any(not row[k].strip() for k in ("audio", "speaker", "session", "license")):
                raise ValueError("Missing split, speaker/session, transcript, audio, or rights")
            part = row["split"]
            for key in (("speaker", row["speaker"]), ("session", row["session"])):
                if groups.setdefault(key, part) != part:
                    raise ValueError("Speaker/session crosses splits")
            if text in reserved_text or texts.setdefault(text, part) != part:
                raise ValueError("Transcript crosses benchmark or splits")
            path = (manifest.parent / row["audio"]).resolve()
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in hashes or digest in reserved_hash:
                raise ValueError("Duplicate or benchmark WAV")
            hashes.add(digest)
            with wave.open(str(path), "rb") as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (16000, 1, 2, "NONE"):
                    raise ValueError("Expected PCM16 mono 16kHz WAV")
                if not 1600 <= wav.getnframes() <= 400000:
                    raise ValueError("Expected 0.1–25 seconds of speech")
                if len(wav.readframes(wav.getnframes())) != 2 * wav.getnframes():
                    raise ValueError("Truncated WAV")
            partitions[part].append({"audio": str(path), "text": row["text"].strip()})
    if not all(partitions.values()):
        raise ValueError("All three splits must be nonempty")
    output.mkdir(parents=True, exist_ok=False)
    for split, rows in partitions.items():
        (output / (split + ".jsonl")).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return {split: len(rows) for split, rows in partitions.items()}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--heldout", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--language", choices=("es", "en"), required=True)
    a = p.parse_args()
    print(prepare(a.manifest, a.heldout, a.output, a.language))
