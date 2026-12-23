"""Scoped, checksum-verified Colab Drive discovery/cache; never move user files."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from reassemble_rioplatense_benchmark import EXPECTED_SHA256, NAME, reassemble

CV_NAME = "rioplatense.tar.gz"
CV_SHA256 = "0c69b1e1f49b02afbe2f99af90651b8867cf5c7e9ea02137c995518e575546ec"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve_drive_root(my_drive, name="auto", experiment=None):
    """Consider only top-level VoxBridge and its numbered duplicates/shortcuts."""
    my_drive = Path(my_drive)
    if not my_drive.is_dir():
        raise ValueError("MyDrive is not mounted")
    if name != "auto":
        if Path(name).name != name or name in ("", ".", ".."):
            raise ValueError("DRIVE_FOLDER must be a single folder name")
        root = my_drive / name
        if not (root/"datasets").is_dir():
            raise ValueError(f"Folder {name!r} has no datasets directory")
        return root
    choices = [p for p in my_drive.iterdir()
               if p.is_dir() and re.fullmatch(r"VoxBridge(?: \([0-9]+\))?", p.name)
               and (p/"datasets").is_dir()]
    if not choices:
        raise ValueError("Set DRIVE_FOLDER to the exact folder that contains datasets")
    # Prefer a unique directory containing the existing experiment, not the
    # first folder alphabetically. Multiple copies must be explicitly resolved.
    if experiment:
        active = [p for p in choices if (p/"experiments"/experiment/"input-data.json").is_file()]
        if len(active) == 1:
            return active[0]
        if len(active) > 1:
            raise ValueError("Multiple existing experiments; set DRIVE_FOLDER explicitly")
    complete = [p for p in choices if (p/"datasets"/CV_NAME).is_file()
                and ((p/"datasets"/NAME).is_file() or (p/"datasets"/(NAME+".parts.json")).is_file())]
    if len(complete) == 1:
        return complete[0]
    if len(choices) == 1:
        return choices[0]
    raise ValueError("Multiple VoxBridge directories; set DRIVE_FOLDER explicitly (no files moved)")


def verified_copy(source, dest, expected):
    """Cache by pinned digest. Do not change an invalid existing Drive source."""
    source, dest = Path(source), Path(dest)
    if dest.is_file() and sha(dest) == expected:
        return dest
    if not source.is_file():
        raise FileNotFoundError(source.name)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=dest.name+".", delete=False) as f:
            tmp = Path(f.name)
            with source.open("rb") as src:
                shutil.copyfileobj(src, f, 1024*1024)
        if sha(tmp) != expected:
            raise ValueError(f"Checksum mismatch: {source.name}")
        os.replace(tmp, dest)
        return dest
    finally:
        if tmp:
            tmp.unlink(missing_ok=True)


def cache_benchmark(datasets, local):
    datasets, local = Path(datasets), Path(local)
    local.mkdir(parents=True, exist_ok=True)
    dest = local / NAME
    if dest.is_file() and sha(dest) == EXPECTED_SHA256:
        return dest
    if (datasets/NAME).is_file():
        return verified_copy(datasets/NAME, dest, EXPECTED_SHA256)
    manifest = datasets/(NAME+".parts.json")
    if not manifest.is_file():
        raise FileNotFoundError(NAME)
    raw = manifest.read_bytes()
    spec = json.loads(raw)
    if spec["name"] != NAME or spec["sha256"] != EXPECTED_SHA256 or not spec["parts"]:
        raise ValueError("Unexpected reserved benchmark")
    # Only known exact part names; never recursively scan or rename Drive files.
    for i, part in enumerate(spec["parts"], 1):
        expected_name = f"{NAME}.part{i:02d}"
        if part["name"] != expected_name or part["size"] <= 0:
            raise ValueError("Invalid part name/size")
        if (datasets/expected_name).stat().st_size != part["size"]:
            raise ValueError(f"Part size mismatch: {expected_name}")
        verified_copy(datasets/expected_name, local/expected_name, part["sha256"])
    verified_copy(manifest, local/manifest.name, hashlib.sha256(raw).hexdigest())
    return reassemble(local/manifest.name, dest)
