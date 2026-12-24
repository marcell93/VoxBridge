#!/usr/bin/env python3
"""Create isolated continual-learning corpus from authorized, time-aligned files.

Input is a private JSONL manifest of independently verified transcriptions,
not a scraping/downloading service. New clips never enter the original
Common Voice dev/test or the 1,000-clip reserved benchmark. Original training
data remains replay. Each snapshot is immutable and independently trainable.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import wave

from local_translation_data import normalize
from prepare_rioplatense import RATE, digest, prefix_budget, read_reserved, round_robin, write_wav
from rioplatense_drive import sha, verified_copy
from train_rioplatense import read_jsonl, stage_fingerprint

SPLITS = ("train", "dev", "test")


def aligned_pcm(path, start, end):
    """Cut on approved transcript boundaries rather than arbitrary 10 s cuts."""
    result = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-ss", str(start/1000),
                             "-i", str(path), "-t", str((end-start)/1000),
                             "-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "pipe:1"],
                            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
    return result.stdout


def pcm_id(path):
    path = Path(path)
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getcomptype()) != (RATE, 1, 2, "NONE"):
            raise ValueError("Invalid prepared audio")
        pcm = w.readframes(w.getnframes())
    if digest(pcm) != path.stem:
        raise ValueError("Prepared PCM identity changed")
    return path.stem, len(pcm)//2


def private_rows(manifest):
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("No approved source entries")
    for i, row in enumerate(rows, 1):
        # Self-attested rights permission is an explicit required condition,
        # not proof supplied by the software. Do not publish source metadata.
        if (row.get("rights_confirmed") is not True or row.get("transcript_verified") is not True
                or not all(isinstance(row.get(k), str) and row[k].strip()
                           for k in ("audio", "audio_sha256", "text", "speaker", "session",
                                     "source_id", "permission_reference", "license"))
                or row.get("split") not in SPLITS):
            raise ValueError(f"Entry {i}: rights, independently verified transcript and provenance required")
        if len(row["audio_sha256"]) != 64 or any(c not in "0123456789abcdef" for c in row["audio_sha256"]):
            raise ValueError(f"Entry {i}: invalid media checksum")
        start, end = row.get("start_ms"), row.get("end_ms")
        if type(start) is not int or type(end) is not int or start < 0 or not 500 <= end-start <= 25000:
            raise ValueError(f"Entry {i}: aligned segments must be 0.5–25 seconds")
        if not normalize(row["text"]) or len(row["text"]) > 1000:
            raise ValueError(f"Entry {i}: empty/oversized transcript")
        audio = Path(row["audio"])
        if audio.is_absolute() or not (manifest.parent/audio).resolve().is_relative_to(manifest.parent.resolve()):
            raise ValueError(f"Entry {i}: media must be within the approved source folder")
    return rows


def duration(rows):
    return sum(r["samples"] for r in rows)


def mix(old, new):
    """Replay old samples, target up to 60% new duration while new is available."""
    old, new = list(old), list(new)
    i = j = old_samples = new_samples = 0
    out = []
    while i < len(old) or j < len(new):
        take_new = j < len(new) and (i >= len(old) or 2*new_samples <= 3*old_samples)
        if take_new:
            r = new[j]; j += 1; new_samples += r["samples"]
        else:
            r = old[i]; i += 1; old_samples += r["samples"]
        out.append(r)
    return out


def summary(rows):
    return {"clips":len(rows), "speakers":len({r["speaker"] for r in rows}),
            "samples":duration(rows), "hours":round(duration(rows)/RATE/3600,5),
            "sha256":stage_fingerprint(rows)}


def prepare(base, benchmark, manifest, output, media_cache, *, min_train_seconds=1800,
            min_dev=30, min_test=30, max_new_hours=4, max_total_clips=12000,
            decoder=aligned_pcm):
    base, benchmark, manifest, output, media_cache = map(Path, (base,benchmark,manifest,output,media_cache))
    if output.exists():
        raise FileExistsError("Snapshot already exists; use a new identity")
    if not (0 < max_new_hours <= 8 and max_total_clips > 0 and min_train_seconds >= 1
            and min_dev >= 1 and min_test >= 1):
        raise ValueError("Invalid snapshot limits")
    base_report = json.loads((base/"data-report.json").read_text())
    _, benchmark_hash, reserved_text, reserved_pcm = read_reserved(benchmark)
    if benchmark_hash != base_report["benchmark_manifest_sha256"]:
        raise ValueError("Reserved benchmark changed")
    with (base/"validated.tsv").open(encoding="utf-8", newline="") as f:
        old_meta = list(csv.DictReader(f, delimiter="\t"))
    old = {s:[] for s in SPLITS}
    seen_audio, seen_text = set(reserved_pcm), set(reserved_text)
    speaker_split, session_split, source_split, media_split = {}, {}, {}, {}
    for row in old_meta:
        row["samples"] = int(row["samples"])
        row["audio"] = str(Path(row["audio"]).resolve())
        key, frames = pcm_id(row["audio"])
        if frames != row["samples"] or key in seen_audio:
            raise ValueError("Base PCM or metadata changed")
        seen_audio.add(key); seen_text.add(normalize(row["text"]))
        old[row["split"]].append(row)
        speaker_split[row["speaker"]] = row["split"]
        session_split[row["session"]] = row["split"]
    # Preserve exact published holdout and original ordering, not just counts.
    for split in ("dev","test"):
        if stage_fingerprint(old[split]) != base_report["splits"][split]["sha256"]:
            raise ValueError("Original holdout manifest changed")
    if stage_fingerprint(old["train"]) != base_report["stages"]["full"]["sha256"]:
        raise ValueError("Original training manifest changed")
    if len(old["train"]) >= max_total_clips:
        raise ValueError("Original replay exceeds total clip cap")
    rows = private_rows(manifest)
    output.mkdir(parents=True)
    try:
        (output/"wav").mkdir()
        (output/"manifests").mkdir()
        new = {s:[] for s in SPLITS}
        discarded = Counter()
        media_cache.mkdir(parents=True, exist_ok=True)
        checked = {}
        source_origin = {}
        intervals = {}
        for r in sorted(rows, key=lambda r: (("test","dev","train").index(r["split"]), r["source_id"], r["start_ms"], r["end_ms"])):
            split = r["split"]
            normalized = normalize(r["text"])
            # One source/media/session/speaker cannot cross any split, even
            # when supplied with different internal source IDs. Unknown
            # cross-corpus speaker identity cannot be inferred automatically.
            if any(mapping.get(key,split) != split for mapping,key in (
                    (speaker_split,r["speaker"]), (session_split,r["session"]),
                    (source_split,r["source_id"]), (media_split,r["audio_sha256"]))):
                discarded[f"{split}:source-speaker-session-overlap"] += 1
                continue
            if normalized in seen_text:
                discarded[f"{split}:text-overlap"] += 1
                continue
            path = manifest.parent/r["audio"]
            media_hash = r["audio_sha256"]
            prior = source_origin.get(r["source_id"])
            if prior is not None and prior != media_hash:
                raise ValueError("One source_id maps to different media")
            source_origin[r["source_id"]] = media_hash
            key = (str(path.resolve()),media_hash)
            # Validate each unique file once, then cut locally. Do not silently
            # reuse a changed source even if another file has the same name.
            if key not in checked:
                if not path.is_file() or sha(path) != media_hash:
                    raise ValueError("Approved source media checksum changed")
                local = media_cache/(media_hash+path.suffix.lower())
                checked[key] = verified_copy(path,local,media_hash)
            if any(r["start_ms"] < end and start < r["end_ms"] for start,end in intervals.get(media_hash, [])):
                discarded[f"{split}:overlapping-time-range"] += 1
                continue
            pcm = decoder(checked[key],r["start_ms"],r["end_ms"])
            expected = round((r["end_ms"]-r["start_ms"])*RATE/1000)
            if len(pcm)%2 or abs(len(pcm)//2-expected) > RATE//4 or not 8000 <= len(pcm)//2 <= RATE*25 or not any(pcm):
                discarded[f"{split}:bad-audio"] += 1
                continue
            identifier = digest(pcm)
            if identifier in seen_audio:
                discarded[f"{split}:pcm-overlap"] += 1; continue
            intervals.setdefault(media_hash,[]).append((r["start_ms"],r["end_ms"]))
            seen_audio.add(identifier); seen_text.add(normalized)
            speaker_split[r["speaker"]] = split; session_split[r["session"]] = split
            source_split[r["source_id"]] = split; media_split[media_hash] = split
            dest = output/"wav"/(identifier+".wav")
            write_wav(dest,pcm)
            new[split].append({"audio":str(dest.resolve()),"text":r["text"],"speaker":r["speaker"],
                               "session":r["session"],"samples":len(pcm)//2})
        approved = duration(new["train"])/RATE
        if approved < min_train_seconds or len(new["dev"]) < min_dev or len(new["test"]) < min_test:
            raise ValueError(f"Insufficient independent material: train {approved:.1f}s, dev {len(new['dev'])}, test {len(new['test'])}; need {min_train_seconds}s/{min_dev}/{min_test}")
        # Limit per-candidate compute/storage. Caller may submit more approved
        # batches in future snapshot; full replay remains in this first design.
        selected = prefix_budget(round_robin(new["train"]),max_new_hours)[:max_total_clips-len(old["train"])]
        if duration(selected)/RATE < min_train_seconds:
            raise ValueError("Clip/hour limits leave too little new data")
        combined = mix(old["train"], selected)
        def write_manifest(name, records):
            (output/"manifests"/f"{name}.jsonl").write_text("".join(
                json.dumps({"audio":r["audio"],"text":r["text"]},ensure_ascii=False)+"\n"
                for r in records), encoding="utf-8")
        # Keep Common Voice dev/test byte-identity and selection semantics.
        for s in ("dev","test"):
            write_manifest(s,old[s])
            write_manifest("continual-"+s,new[s])
        stages = {}
        for label,hours in (("1h",1),("4h",4),("8h",8),("full",None)):
            if hours is not None and duration(combined) < hours*RATE*3600:
                continue
            take=prefix_budget(combined,hours)
            write_manifest("train-"+label,take)
            stages[label]=summary(take)
        report = {**base_report,"dataset":"continual-authorized",
                  "license":"mixed; private permission references required",
                  "splits":{**base_report["splits"],"train":summary(combined)},
                  "stages":stages,"discarded_continual":dict(discarded),
                  "continual":{"source_manifest_sha256":sha(manifest),
                               "original_train_sha256":base_report["stages"]["full"]["sha256"],
                               "approved_train":summary(new["train"]),"selected_train":summary(selected),
                               "dev":summary(new["dev"]),"test":summary(new["test"]),"replay":summary(old["train"])}}
        (output/"data-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
        return report
    except BaseException:
        shutil.rmtree(output)
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--benchmark",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--media-cache",type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(prepare(a.base,a.benchmark,a.manifest,a.output,a.media_cache),indent=2))
