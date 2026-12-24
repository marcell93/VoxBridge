"""Reconstruct the original reserved streaming benchmark from split Drive files."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import zipfile

NAME = "streaming-1000-corpus.zip"
EXPECTED_SHA256 = "2892425859b029ad76ff66be401b95f838692a124c8f2a233ecc7e9b8783b36d"


def reassemble(manifest, output, expected_sha256=EXPECTED_SHA256):
    manifest, output = Path(manifest), Path(output)
    spec = json.loads(manifest.read_text(encoding="utf-8"))
    if spec["name"] != NAME or spec["sha256"] != expected_sha256:
        raise ValueError("Not the expected original benchmark")
    parts = spec["parts"]
    if not parts or sum(p["size"] for p in parts) != spec["size"]:
        raise ValueError("Inconsistent part sizes")
    for i, part in enumerate(parts, 1):
        if part["name"] != f"{NAME}.part{i:02d}" or part["size"] <= 0:
            raise ValueError("Invalid part name or size")
        source = manifest.parent / part["name"]
        if source.is_symlink() or not source.is_file():
            raise ValueError(f"Missing or unsafe part: {part['name']}")
        if source.stat().st_size != part["size"]:
            raise ValueError(f"Incorrect size: {part['name']}")
        if output.resolve() in (source.resolve(), manifest.resolve()):
            raise ValueError("Output must not overwrite input")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file():
        with output.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() == expected_sha256:
                return output
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=output.name+".", delete=False) as target:
            tmp = Path(target.name)
            total = hashlib.sha256()
            written = 0
            for part in parts:
                digest, size = hashlib.sha256(), 0
                with (manifest.parent / part["name"]).open("rb") as source:
                    while chunk := source.read(1024 * 1024):
                        size += len(chunk)
                        digest.update(chunk)
                        total.update(chunk)
                        target.write(chunk)
                if size != part["size"] or digest.hexdigest() != part["sha256"]:
                    raise ValueError(f"Checksum or size mismatch: {part['name']}")
                written += size
            if written != spec["size"] or total.hexdigest() != expected_sha256:
                raise ValueError("Reconstructed archive checksum or size mismatch")
        with zipfile.ZipFile(tmp) as archive:
            if not any(Path(name).name == "manifest.json" for name in archive.namelist()):
                raise ValueError("Benchmark manifest missing in ZIP")
        os.replace(tmp, output)
        return output
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(reassemble(args.manifest, args.output))
