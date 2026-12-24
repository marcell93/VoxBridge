#!/usr/bin/env python3
"""Prepare MDC Common Voice 26 Rioplatense (CC0) for independent ASR adaptation.

Keep published splits, remove exact text/PCM or speaker overlap conservatively
(test > dev > train), and create deterministic nested training budgets. No
audio or speaker IDs are published by this tool.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import wave

from local_translation_data import normalize
from local_streaming_asr import load_pcm
from prepare_asr_finetune import prepare

SEED = 20261223
RATE = 16000
DATASET_ID = "cmr468dhn00lvmm07a22jwgh5"
SPLITS = ("test", "dev", "train")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def dataset_root(folder: Path) -> Path:
    matches = [p.parent for p in folder.rglob("train.tsv")
               if all((p.parent / f"{s}.tsv").is_file() for s in SPLITS)
               and (p.parent / "clips").is_dir()]
    if len(matches) != 1:
        raise ValueError("Expected exactly one Common Voice root with train/dev/test.tsv and clips/")
    return matches[0]


def decode_audio(path):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    if not 8000 <= rate <= 192000 or audio.shape[1] > 8 or not np.isfinite(audio).all():
        raise ValueError("Bad source audio")
    mono = audio.mean(axis=1)
    if rate != RATE:
        common = math.gcd(rate, RATE)
        mono = resample_poly(mono, RATE // common, rate // common)
    pcm = np.clip(np.rint(mono * 32768), -32768, 32767).astype("<i2")
    if not 1600 <= len(pcm) <= 25 * RATE or not pcm.any():
        raise ValueError("Empty or outside 0.1–25 seconds")
    return pcm.tobytes()


def write_wav(path, pcm):
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(pcm)


def round_robin(rows):
    """Prioritize speaker diversity at every nested prefix, fixed seed."""
    groups = defaultdict(list)
    for row in rows:
        groups[row["speaker"]].append(row)
    rng = random.Random(SEED)
    ids = sorted(groups)
    rng.shuffle(ids)
    for speaker in ids:
        groups[speaker].sort(key=lambda row: row["audio"])
        rng.shuffle(groups[speaker])
    queues = deque(deque(groups[speaker]) for speaker in ids)
    ordered = []
    while queues:
        group = queues.popleft()
        ordered.append(group.popleft())
        if group:
            queues.append(group)
    return ordered


def prefix_budget(rows, hours):
    if hours is None:
        return list(rows)
    samples = 0
    selected = []
    for row in rows:
        if samples >= hours * 3600 * RATE:
            break
        selected.append(row)
        samples += row["samples"]
    return selected


def read_reserved(folder):
    path = folder / "manifest.json"
    raw = path.read_bytes()
    rows = json.loads(raw)
    if len(rows) != 1000 or len({r["sha256"] for r in rows}) != 1000:
        raise ValueError("Full 1,000-recording VoxBridge benchmark required")
    # Verify all original files and exclude exact PCM matches, including WAV
    # containers with different metadata. Near duplicates still need auditing.
    pcm_hashes = {digest(load_pcm(folder, row)) for row in rows}
    texts = {normalize(row["text"]) for row in rows if row["source"] == "es"}
    return path, digest(raw), texts, pcm_hashes


def prepare_cv(dataset, benchmark, output, *, decoder=decode_audio):
    root = dataset_root(dataset)
    benchmark_manifest, benchmark_sha, reserved_text, reserved_pcm = read_reserved(benchmark)
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    try:
        wav_dir = output / "wav"
        wav_dir.mkdir()
        partitions = {split: [] for split in SPLITS}
        seen_pcm, seen_text, seen_speaker, seen_paths = set(reserved_pcm), {}, {}, set()
        reasons = Counter()
        for split in SPLITS:
            with (root / f"{split}.tsv").open(encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f, delimiter="\t")
                if not {"client_id", "path", "sentence", "up_votes", "down_votes"}.issubset(reader.fieldnames or []):
                    raise ValueError("Missing Common Voice columns")
                for row in reader:
                    text = row["sentence"].strip()
                    normalized = normalize(text)
                    speaker = row["client_id"].strip()
                    name = row["path"]
                    if Path(name).name != name or not name or not speaker or not normalized:
                        reasons[f"{split}:invalid-metadata"] += 1
                        continue
                    if int(row["up_votes"]) < 1 or int(row["down_votes"]) != 0:
                        reasons[f"{split}:not-validated"] += 1
                        continue
                    if (normalized in reserved_text or name in seen_paths or
                        seen_text.get(normalized, split) != split or
                        seen_speaker.get(speaker, split) != split):
                        reasons[f"{split}:text-speaker-path-overlap"] += 1
                        continue
                    source = root / "clips" / name
                    if not source.is_file() or not source.resolve().is_relative_to((root / "clips").resolve()):
                        raise ValueError("Missing or unsafe audio path")
                    try:
                        pcm = decoder(source)
                    except (ValueError, RuntimeError):
                        reasons[f"{split}:unusable-audio"] += 1
                        continue
                    if len(pcm) % 2 or not 1600 <= len(pcm)//2 <= RATE*25:
                        raise ValueError("Decoder did not return valid mono PCM16")
                    sha = digest(pcm)
                    if sha in seen_pcm:
                        reasons[f"{split}:duplicate-pcm"] += 1
                        continue
                    seen_pcm.add(sha)
                    seen_text[normalized] = split
                    seen_speaker[speaker] = split
                    seen_paths.add(name)
                    dest = wav_dir / (sha + ".wav")
                    write_wav(dest, pcm)
                    partitions[split].append({"audio": str(dest), "text": text,
                        "language": "es", "speaker": speaker,
                        "session": speaker, "split": split, "license": "CC0-1.0",
                        "samples": len(pcm)//2})
        if not all(partitions.values()):
            raise ValueError("No usable data in one or more published splits")
        partitions["train"] = round_robin(partitions["train"])
        # Run the existing strict validator again before accepting the output.
        manifest = output / "validated.tsv"
        fields = ["audio", "text", "language", "speaker", "session", "split", "license", "samples"]
        with manifest.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
            writer.writeheader()
            writer.writerows(row for split in SPLITS for row in partitions[split])
        prepare(manifest, benchmark_manifest, output / "manifests", "es")
        stats = {s: {"clips": len(rows), "speakers": len({r["speaker"] for r in rows}),
                     "samples": sum(r["samples"] for r in rows),
                     "sha256": digest(json.dumps([(Path(r["audio"]).stem, r["text"]) for r in rows], ensure_ascii=False).encode()),
                     "hours": round(sum(r["samples"] for r in rows) / RATE / 3600, 5)}
                 for s, rows in partitions.items()}
        stages = {}
        available = stats["train"]["samples"] / RATE / 3600
        for label, hours in (("1h", 1), ("4h", 4), ("8h", 8), ("full", None)):
            if hours is not None and available < hours:
                continue
            rows = prefix_budget(partitions["train"], hours)
            # SHA of content-addressed audio filenames + transcripts; independent
            # of the Colab machine's absolute local extraction path.
            sha = digest(json.dumps([(Path(r["audio"]).stem, r["text"]) for r in rows],
                                    ensure_ascii=False).encode())
            stage_path = output / "manifests" / f"train-{label}.jsonl"
            stage_path.write_text("".join(json.dumps({"audio": r["audio"], "text": r["text"]},
                                         ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
            stages[label] = {"clips": len(rows), "samples": sum(r["samples"] for r in rows),
                             "hours": round(sum(r["samples"] for r in rows) / RATE / 3600, 5),
                             "sha256": sha}
        report = {"dataset": DATASET_ID, "license": "CC0-1.0", "seed": SEED,
                  "benchmark_manifest_sha256": benchmark_sha,
                  "splits": stats, "discarded": dict(reasons), "stages": stages,
                  "source_manifests_sha256": {s: digest((root / f"{s}.tsv").read_bytes()) for s in SPLITS}}
        (output / "data-report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    except BaseException:
        # Only the just-created, caller-selected output tree is ours to remove.
        shutil.rmtree(output)
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--benchmark", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(prepare_cv(a.dataset, a.benchmark, a.output), indent=2))
