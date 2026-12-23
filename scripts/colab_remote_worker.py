"""Bounded train-only Colab worker; no secrets, test clips, or public outputs."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

from colab_transfer import digest, SHA, MAX_FILE
from kaggle_rioplatense_data import safe_extract, restore_input
from local_streaming_asr import tree_hash

SIZES = ("tiny", "small", "scratch")
STAGES = ("1h", "4h", "8h", "full")
MODULES = ("colab_remote_worker", "colab_transfer", "colab_runtime_smoke",
           "kaggle_rioplatense_data", "rioplatense_drive", "reassemble_rioplatense_benchmark",
           "prepare_rioplatense", "prepare_asr_finetune", "local_translation_data",
           "local_streaming_asr", "paired_corpus", "bench_speech", "evaluate_rioplatense",
           "train_rioplatense", "rioplatense_scratch", "rioplatense_free", "rioplatense_dual")


def make_zip(source, dest):
    """Only callers' dedicated allowlisted staging directory; no symlinks."""
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for path in sorted(source.rglob("*")):
            if path.is_symlink():
                raise ValueError("Symlink in bundle")
            if path.is_file():
                z.write(path, str(path.relative_to(source)))


def pack_checkpoint(root, dest, meta):
    paths = {str(p.relative_to(root)):digest(p) for p in root.rglob("*") if p.is_file()}
    if not paths or "training.pt" not in paths and not any(k.endswith("/complete.json") for k in paths):
        raise ValueError("No completed checkpoint")
    (root/"handoff.json").write_text(json.dumps({**meta,"files":paths},sort_keys=True,allow_nan=False))
    make_zip(root,dest)


def unpack_checkpoint(archive, root, expected):
    if not 0 < archive.stat().st_size <= MAX_FILE:
        raise ValueError("Bad checkpoint bundle size")
    safe_extract(archive, root)
    meta = json.loads((root/"handoff.json").read_text())
    for key, value in expected.items():
        if meta.get(key) != value:
            raise ValueError("Checkpoint lineage mismatch")
    files = {str(p.relative_to(root)):digest(p) for p in root.rglob("*")
             if p.is_file() and p != root/"handoff.json"}
    if files != meta["files"] or not files:
        raise ValueError("Checkpoint bundle contents differ")
    if meta.get("not_a_deployment_approval") is not True:
        raise ValueError("Expected research-only checkpoint")
    model, stage = meta["model"], meta["stage"]
    if model == "scratch":
        if set(files) != {"training.pt","training-summary.json"}:
            raise ValueError("Unexpected scratch checkpoint contents")
        summary=json.loads((root/"training-summary.json").read_text())
        if summary["epoch"] != meta["sequence"] or summary["checkpoint_sha256"] != files["training.pt"]:
            raise ValueError("Scratch optimizer checkpoint mismatch")
    elif model in ("tiny","small"):
        fixed = {"base.json", f"{stage}/complete.json",f"{stage}/adapter.safetensors"}
        if not fixed <= set(files) or any(k not in fixed and not k.startswith(f"{stage}/adapted/") for k in files):
            raise ValueError("Unexpected Moonshine checkpoint contents")
        rec=json.loads((root/stage/"complete.json").read_text())
        if rec["settings"]["stage"] != stage or tree_hash(root/stage/"adapted") != rec["checkpoint_files"]:
            raise ValueError("Incomplete Moonshine arm")
    else:
        raise ValueError("Unknown architecture")
    return meta


def train(root, config):
    import torch
    model, stage, seq, mode = (config[k] for k in ("model","stage","sequence","mode"))
    if model not in SIZES or stage not in STAGES or not 1 <= seq <= 200 or mode not in ("cpu","t4"):
        raise ValueError("Invalid training config")
    if model != "scratch" and (mode != "t4" or seq != 1):
        raise ValueError("Moonshine requires a GPU and a new complete arm")
    if mode == "t4" and (not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name(0)):
        raise ValueError("Expected actual T4 device")
    if digest(root/"input.zip") != config["input_sha256"]:
        raise ValueError("Input transfer checksum mismatch")
    safe_extract(root/"input.zip", root/"input")
    identity=restore_input(root/"input",root/"data",stage)
    output=root/"model"
    if seq > 1:
        if model != "scratch" or digest(root/"previous.zip") != config["parent_sha256"]:
            raise ValueError("Missing verified prior checkpoint")
        prior=unpack_checkpoint(root/"previous.zip",output,
             {"model":model,"stage":stage,"campaign":config["campaign"],"sequence":seq-1,
              "input_sha256":config["input_sha256"],"dev_sha256":identity["dev_sha256"]})
        (output/"handoff.json").unlink()
    else:
        if (root/"previous.zip").exists():
            raise ValueError("Unexpected parent for initial checkpoint")
        output.mkdir()
    device="cuda" if mode=="t4" else "cpu"
    scripts=Path(__file__).parent
    if model=="scratch":
        args=[str(scripts/"rioplatense_scratch.py"),"--mode","train","--data",str(root/"data"),
              "--output",str(output),"--stage",stage,"--epochs",str(seq),"--batch","16","--hidden","128",
              "--budget-minutes","7","--threads","2","--device",device]
    else:
        args=[str(scripts/"train_rioplatense.py"),"--data",str(root/"data"),"--output",str(output),
              "--work",str(root/"work"),"--size",model,"--stages",stage,"--portable-stage",stage,
              "--device",device,"--sites",config["sites"],"--rank",str(config["rank"]),
              "--batch",str(config["batch"]),"--epochs","1","--max-steps","5000","--revision",config["revision"]]
    # Full output stays in ephemeral VM; never forward trainer logs or transcripts.
    with (root/"train.log").open("wb") as log:
        subprocess.run([sys.executable,*args],check=True,timeout=500,stdout=log,stderr=log)
    clean=root/"handoff"
    clean.mkdir()
    if model=="scratch":
        summary=json.loads((output/"training-summary.json").read_text())
        if summary["epoch"]!=seq or summary["checkpoint_sha256"]!=digest(output/"training.pt"):
            raise ValueError("No new verified epoch")
        for name in ("training.pt","training-summary.json"):
            shutil.copy2(output/name,clean/name)
        elapsed=summary["history"][-1]["elapsed_seconds"]
    else:
        rec=json.loads((output/stage/"complete.json").read_text())
        if tree_hash(output/stage/"adapted")!=rec["checkpoint_files"]:
            raise ValueError("Completed arm is invalid")
        (clean/stage).mkdir()
        shutil.copy2(output/"base.json",clean/"base.json")
        for name in ("complete.json","adapter.safetensors"):
            shutil.copy2(output/stage/name,clean/stage/name)
        shutil.copytree(output/stage/"adapted",clean/stage/"adapted")
        elapsed=rec["elapsed_seconds"]
    if not math.isfinite(elapsed) or elapsed<=0:
        raise ValueError("Invalid training duration")
    pack_checkpoint(clean,root/"result.zip",{
        "schema":1,"model":model,"stage":stage,"sequence":seq,"campaign":config["campaign"],
        "commit":config["commit"],"input_sha256":config["input_sha256"],"dev_sha256":identity["dev_sha256"],
        "parent_sha256":config["parent_sha256"],"device":mode,"training_seconds":elapsed,
        "not_a_deployment_approval":True})
    # Verify the precise package before transfer.
    unpack_checkpoint(root/"result.zip",root/"verify",{"model":model,"sequence":seq})
    p=root/"result.zip"
    return {"bytes":p.stat().st_size,"sha256":digest(p)}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    a=p.parse_args()
    print("VOXBRIDGE_REMOTE:"+json.dumps(train(a.root,json.loads((a.root/"config.json").read_text()))))
