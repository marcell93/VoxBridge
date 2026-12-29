"""Private, immutable Small checkpoints with adapter-first and sharded readback.

The adapter is independently recoverable even if a full archive fails. A full
checkpoint is accepted only after every byte has been reconstructed, checked
and indexed privately. Nothing is published via Actions artifacts.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

from colab_transfer import digest, MAX_FILE
from colab_remote_worker import make_zip, pack_checkpoint, unpack_checkpoint

PART_BYTES = 16 * 1024 * 1024
MAX_PARTS = 256
SAFE = re.compile(r"[a-z0-9][a-z0-9-]{0,59}")
HEX = re.compile(r"[0-9a-f]{64}")


def verified_put(factory, name, path):
    """Fresh OAuth/transport; deduplicate only exact, verified content.

    Never blindly recreate after an ambiguous write. If a response was lost,
    a new controller may verify its exact existing immutable object.
    """
    checksum = digest(path)
    store = factory()
    try:
        if not store.find(name):
            if store.put(name, path) != checksum:
                raise ValueError("Unexpected upload checksum")
            return checksum
    except Exception:
        # No additional create attempt. Only read the already-created name
        # via a fresh connection; fail closed if it cannot be found.
        store = factory()
        if not store.find(name):
            raise
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)/"verify.zip"
        actual = store.get(name, target)
        if actual != checksum or target.stat().st_size != path.stat().st_size:
            raise ValueError("Immutable object identity mismatch")
    return checksum


def index_json(path, data):
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("index.json", json.dumps(data, sort_keys=True, allow_nan=False))


def read_index(path):
    with zipfile.ZipFile(path) as z:
        if z.namelist() != ["index.json"] or z.getinfo("index.json").file_size > 128*1024:
            raise ValueError("Invalid checkpoint index")
        return json.loads(z.read("index.json"))


def validate_index(index, prefix):
    if not SAFE.fullmatch(prefix) or index.get("schema") != 1 or index.get("prefix") != prefix:
        raise ValueError("Invalid checkpoint index identity")
    if (not HEX.fullmatch(index.get("sha256", "")) or type(index.get("size")) is not int or
            not 0 < index["size"] <= MAX_FILE or not 1 <= len(index.get("parts", [])) <= MAX_PARTS):
        raise ValueError("Invalid full archive metadata")
    count = 0
    for i, part in enumerate(index["parts"], 1):
        if (part.get("name") != f"{prefix}-p{i:03}.zip" or not HEX.fullmatch(part.get("sha256", "")) or
                type(part.get("bytes")) is not int or not 0 < part["bytes"] <= PART_BYTES):
            raise ValueError("Invalid ordered part metadata")
        count += part["bytes"]
    if count != index["size"]:
        raise ValueError("Unexpected part length sum")


def restore_parts(factory, index, prefix, target):
    validate_index(index, prefix)
    if target.exists():
        raise FileExistsError("Refusing to replace an existing checkpoint")
    with tempfile.TemporaryDirectory() as tmp:
        partfile = Path(tmp)/"part.zip"
        try:
            with target.open("xb") as dst:
                for part in index["parts"]:
                    try:
                        if factory().get(part["name"], partfile) != part["sha256"]:
                            raise ValueError("Part checksum differs")
                        with zipfile.ZipFile(partfile) as z:
                            if z.namelist() != ["part.bin"] or z.getinfo("part.bin").file_size != part["bytes"]:
                                raise ValueError("Unexpected part member")
                            with z.open("part.bin") as src:
                                shutil.copyfileobj(src, dst)
                    finally:
                        partfile.unlink(missing_ok=True)
            if target.stat().st_size != index["size"] or digest(target) != index["sha256"]:
                raise ValueError("Reassembled archive differs")
        except BaseException:
            target.unlink(missing_ok=True)
            raise


def upload_parts(factory, archive, prefix, work, *, part_bytes=PART_BYTES):
    if not SAFE.fullmatch(prefix) or not 0 < part_bytes <= PART_BYTES or not zipfile.is_zipfile(archive):
        raise ValueError("Invalid sharded archive")
    if not 0 < archive.stat().st_size <= min(MAX_FILE, part_bytes*MAX_PARTS):
        raise ValueError("Archive exceeds bounded part storage")
    index = {"schema":1, "prefix":prefix, "sha256":digest(archive), "size":archive.stat().st_size, "parts":[]}
    with archive.open("rb") as src:
        i = 0
        while chunk := src.read(part_bytes):
            i += 1
            name = f"{prefix}-p{i:03}.zip"
            partfile = work/name
            with zipfile.ZipFile(partfile, "x", compression=zipfile.ZIP_STORED) as z:
                z.writestr("part.bin", chunk)
            try:
                checksum = verified_put(factory, name, partfile)
                index["parts"].append({"name":name, "sha256":checksum, "bytes":len(chunk)})
            finally:
                partfile.unlink(missing_ok=True)
    # Rebuild from fresh remote downloads, not local input. Only then commit index.
    rebuilt = work/"reassembled.zip"
    restore_parts(factory, index, prefix, rebuilt)
    idx = work/"index.zip"
    index_json(idx, index)
    verified_put(factory, f"{prefix}-index.zip", idx)
    # Verify actual remote index too, then hand back exact bytes for unpack.
    index_readback = work/"index-readback.zip"
    factory().get(f"{prefix}-index.zip", index_readback)
    if read_index(index_readback) != index:
        raise ValueError("Private index readback mismatch")
    return rebuilt, len(index["parts"])


def persist_adapter(factory, output, stage, prefix, work, meta):
    if not SAFE.fullmatch(prefix):
        raise ValueError("Invalid adapter prefix")
    clean = work/"adapter"
    clean.mkdir()
    shutil.copy2(output/"base.json", clean/"base.json")
    for name in ("complete.json", "adapter.safetensors"):
        shutil.copy2(output/stage/name, clean/name)
    files = {p.name:digest(p) for p in clean.iterdir()}
    (clean/"adapter-receipt.json").write_text(json.dumps({**meta, "files":files},sort_keys=True,allow_nan=False))
    archive = work/"adapter.zip"
    make_zip(clean, archive)
    verified_put(factory, f"{prefix}-adapter.zip", archive)
    # Independent byte-identical remote download; private adapter is usable
    # with the pinned base but not itself a validated native runtime.
    readback = work/"adapter-readback.zip"
    if factory().get(f"{prefix}-adapter.zip", readback) != digest(archive):
        raise ValueError("Adapter readback mismatch")


def persist_full(factory, output, stage, prefix, work, meta):
    clean = work/"full"
    (clean/stage).mkdir(parents=True)
    shutil.copy2(output/"base.json", clean/"base.json")
    for name in ("complete.json", "adapter.safetensors"):
        shutil.copy2(output/stage/name, clean/stage/name)
    shutil.copytree(output/stage/"adapted", clean/stage/"adapted")
    archive = work/"full.zip"
    pack_checkpoint(clean, archive, meta)
    rebuilt, count = upload_parts(factory, archive, prefix, work)
    unpack_checkpoint(rebuilt, work/"verified-full", meta)
    return count


def smoke(factory, prefix, work):
    # Small synthetic ZIP; no audio or weights. Two or more real Drive parts.
    arc = work/"smoke.zip"
    with zipfile.ZipFile(arc, "x", compression=zipfile.ZIP_STORED) as z:
        z.writestr("synthetic.bin", hashlib.sha256(b"voxbridge-storage-smoke-v2").digest()*1024)
    verified_put(factory, f"{prefix}-adapter.zip", arc)
    rebuilt, n = upload_parts(factory, arc, prefix, work, part_bytes=16384)
    if digest(rebuilt) != digest(arc) or n < 2:
        raise ValueError("Storage smoke failed")
    return n


def recover_full(factory, prefix, root, expected):
    """Recover a committed private index and its exact immutable full model.

    The compact adapter is independently checked against the merged archive.
    A model whose compact adapter fails verification is not accepted.
    """
    if not SAFE.fullmatch(prefix):
        raise ValueError("Invalid checkpoint prefix")
    root.mkdir(parents=True, exist_ok=False)
    idx=root/"index.zip"
    factory().get(f"{prefix}-index.zip",idx)
    index=read_index(idx)
    archive=root/"full.zip"
    restore_parts(factory,index,prefix,archive)
    extracted=root/"checkpoint"
    meta=unpack_checkpoint(archive,extracted,expected)
    archive.unlink()
    adapter=root/"adapter.zip"
    factory().get(f"{prefix}-adapter.zip",adapter)
    with zipfile.ZipFile(adapter) as z:
        names={"base.json","complete.json","adapter.safetensors","adapter-receipt.json"}
        if set(z.namelist())!=names or len(z.namelist())!=len(names):
            raise ValueError("Invalid adapter inventory")
        receipt=json.loads(z.read("adapter-receipt.json"))
        for key,value in expected.items():
            if receipt.get(key)!=value:
                raise ValueError("Compact adapter lineage differs")
        paths={"base.json":extracted/"base.json","complete.json":extracted/meta["stage"]/"complete.json",
               "adapter.safetensors":extracted/meta["stage"]/"adapter.safetensors"}
        if set(receipt["files"])!=set(paths):
            raise ValueError("Compact adapter checksum inventory differs")
        for name,path in paths.items():
            h=hashlib.sha256()
            with z.open(name) as f:
                for block in iter(lambda:f.read(1024*1024),b""):
                    h.update(block)
            if h.hexdigest()!=receipt["files"][name] or h.hexdigest()!=digest(path):
                raise ValueError("Compact/full checkpoint content differs")
    adapter.unlink()
    return extracted, index["sha256"], meta
