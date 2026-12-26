"""Build a private portable, checksummed *train/dev-only* Kaggle input.

Original Common Voice and the reserved corpus are verified locally; neither
the benchmark nor test WAVs/transcripts are uploaded. Never use private
conversation media in this bootstrap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import stat
import tarfile
import tempfile
import zipfile

from rioplatense_drive import CV_SHA256, sha
from reassemble_rioplatense_benchmark import EXPECTED_SHA256

ARCHIVE = "voxbridge-input.zip"
RECEIPT = "input-receipt.json"
STAGES = ("1h", "4h", "8h", "full")
HEX = re.compile(r"[0-9a-f]{64}")
MAX_BYTES = 20 * 1024**3


def safe_extract(path, dest, *, limit=MAX_BYTES):
    dest.mkdir(parents=True, exist_ok=False)
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                members = z.infolist()
                names = [m.filename for m in members]
                if (len(names) != len(set(names)) or sum(m.file_size for m in members) > limit or
                        any(not (dest / m.filename).resolve().is_relative_to(dest.resolve())
                            or stat.S_ISLNK(m.external_attr >> 16) for m in members)):
                    raise ValueError("Unsafe ZIP members")
                z.extractall(dest)
        else:
            with tarfile.open(path, "r:*") as t:
                members = t.getmembers()
                if (sum(m.size for m in members) > limit or
                        any(not (m.isfile() or m.isdir())
                            or not (dest / m.name).resolve().is_relative_to(dest.resolve()) for m in members)):
                    raise ValueError("Unsafe TAR members")
                t.extractall(dest, members=members, filter="data")
    except BaseException:
        shutil.rmtree(dest)
        raise


def portable(prepared, output, stage, owner):
    from train_rioplatense import read_jsonl, stage_fingerprint
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,63}", owner) or stage not in STAGES:
        raise ValueError("Invalid dataset owner or stage")
    report = json.loads((prepared / "data-report.json").read_text())
    if report.get("continual") or report["license"] != "CC0-1.0":
        raise ValueError("Only the original Common Voice experiment is allowed")
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    with zipfile.ZipFile(output / ARCHIVE, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for name, expected in ((f"train-{stage}", report["stages"][stage]), ("dev", report["splits"]["dev"])):
            rows = read_jsonl(prepared / "manifests" / (name + ".jsonl"))
            if stage_fingerprint(rows) != expected["sha256"] or len(rows) != expected["clips"]:
                raise ValueError("Manifest identity mismatch")
            records = []
            for row in rows:
                p = Path(row["audio"]).resolve()
                if not p.is_relative_to(prepared.resolve()) or not HEX.fullmatch(p.stem) or p.suffix != ".wav":
                    raise ValueError("Unexpected prepared audio path")
                key = "wav/" + p.name
                if key in files:
                    raise ValueError("Overlapping train/dev audio")
                files[key] = sha(p)
                z.write(p, key)
                records.append({"audio": key, "text": row["text"]})
            key = "manifests/" + name + ".jsonl"
            raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode()
            files[key] = hashlib.sha256(raw).hexdigest()
            z.writestr(key, raw)
        # Keep only the identity/aggregates needed by scratch; no test rows.
        clean = {k: report[k] for k in ("dataset", "license", "seed", "benchmark_manifest_sha256")}
        clean["stages"] = {stage: report["stages"][stage]}
        clean["splits"] = {"dev": report["splits"]["dev"]}
        raw = json.dumps(clean, sort_keys=True).encode()
        files["data-report.json"] = hashlib.sha256(raw).hexdigest()
        z.writestr("data-report.json", raw)
    rec = {"schema": 1, "stage": stage, "cv_sha256": CV_SHA256,
           "benchmark_zip_sha256": EXPECTED_SHA256,
           "archive_sha256": sha(output / ARCHIVE), "files": files,
           "stage_sha256": report["stages"][stage]["sha256"],
           "dev_sha256": report["splits"]["dev"]["sha256"]}
    (output / RECEIPT).write_text(json.dumps(rec, sort_keys=True))
    (output / "dataset-metadata.json").write_text(json.dumps({
        "id": f"{owner}/voxbridge-rioplatense-{stage}",
        "title": f"VoxBridge Rioplatense {stage}",
        "licenses": [{"name": "CC0-1.0"}]}))
    return rec


def restore_input(root, dest, stage):
    """Accept a Kaggle ZIP or auto-extracted dataset; validate every member."""
    from train_rioplatense import read_jsonl, stage_fingerprint
    matches = list(root.rglob(RECEIPT))
    if len(matches) != 1:
        raise ValueError("Exactly one private VoxBridge input receipt required")
    base = matches[0].parent
    rec = json.loads(matches[0].read_text())
    if (rec["schema"] != 1 or rec["stage"] != stage or rec["cv_sha256"] != CV_SHA256
            or rec["benchmark_zip_sha256"] != EXPECTED_SHA256 or not HEX.fullmatch(rec["archive_sha256"])):
        raise ValueError("Different or unverified input dataset")
    allowed = {"data-report.json", f"manifests/train-{stage}.jsonl", "manifests/dev.jsonl"}
    files = rec["files"]
    if (not allowed <= set(files) or any(not HEX.fullmatch(v) or
            (k not in allowed and not re.fullmatch(r"wav/[0-9a-f]{64}\.wav", k)) for k, v in files.items())):
        raise ValueError("Invalid private dataset inventory")
    if (base / ARCHIVE).is_file():
        if sha(base / ARCHIVE) != rec["archive_sha256"]:
            raise ValueError("Archive checksum mismatch")
        safe_extract(base / ARCHIVE, dest)
    else:
        # Some Kaggle versions expose an archive's members directly.
        dest.mkdir(parents=True, exist_ok=False)
        for key in files:
            candidates = [base / key, base / Path(ARCHIVE).stem / key]
            existing = [p for p in candidates if p.is_file()]
            if len(existing) != 1 or not existing[0].resolve().is_relative_to(base.resolve()):
                raise ValueError("Missing or ambiguous unpacked input member")
            p = dest / key
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(existing[0], p)
    if {p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file()} != set(files):
        raise ValueError("Unexpected input member(s)")
    for key, digest in files.items():
        if sha(dest / key) != digest:
            raise ValueError("Input member checksum mismatch")
    seen = set()
    for name, identity in ((f"train-{stage}", rec["stage_sha256"]), ("dev", rec["dev_sha256"])):
        path = dest / "manifests" / (name + ".jsonl")
        rows = read_jsonl(path)
        if stage_fingerprint(rows) != identity:
            raise ValueError("Input manifest checksum mismatch")
        for row in rows:
            key = row["audio"]
            if key not in files or not key.startswith("wav/") or key in seen:
                raise ValueError("Invalid or overlapping input audio")
            seen.add(key)
            row["audio"] = str(dest / key)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    if seen != {key for key in files if key.startswith("wav/")}:
        raise ValueError("Unused/unverified audio files")
    return rec


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cv", type=Path, required=True)
    p.add_argument("--benchmark", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage", choices=STAGES, default="1h")
    p.add_argument("--owner", required=True)
    a = p.parse_args()
    if sha(a.cv) != CV_SHA256 or sha(a.benchmark) != EXPECTED_SHA256:
        raise ValueError("Original archive checksum mismatch")
    from prepare_rioplatense import prepare_cv
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        safe_extract(a.cv, root / "cv")
        safe_extract(a.benchmark, root / "benchmark")
        candidates = [m.parent for m in (root / "benchmark").rglob("manifest.json") if (m.parent / "audio").is_dir()]
        if len(candidates) != 1:
            raise ValueError("Expected the original benchmark")
        prepare_cv(root / "cv", candidates[0], root / "prepared")
        r = portable(root / "prepared", a.output, a.stage, a.owner)
        print(json.dumps({k: v for k, v in r.items() if k != "files"}))


if __name__ == "__main__":
    main()
