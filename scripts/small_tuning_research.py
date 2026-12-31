"""Bounded, independent Small tuning arms on the verified 8h train/dev input."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import tempfile
import time
from types import SimpleNamespace

from asr_research import aggregate, native_score
from colab_remote_training import storage, COMMIT
from colab_remote_worker import unpack_checkpoint
from evaluate_rioplatense import configure_cpu, cv_clips, export_runtime, json_write
from kaggle_rioplatense_data import safe_extract, restore_input
from local_streaming_asr import tree_hash
from rioplatense_scratch import verified_rows
from small_scale_research import REVISION, INCUMBENT, INCUMBENT_COMMIT, ORDERS, gates
from small_checkpoint_store import persist_adapter, persist_full, smoke
from train_rioplatense import BASES, read_jsonl, stage_fingerprint, training_run

# One factor at a time against B. A changes number of passes; G changes LR.
# All start from the immutable original base (not each other's adapter).
ARMS = {
    "a-epochs2": (2, 4, "encoder", False, 1.),
    "b-epochs4": (4, 4, "encoder", False, 1.),
    "c-rank8": (4, 8, "encoder", False, 1.),
    "d-rank16": (4, 16, "encoder", False, 1.),
    "e-both": (4, 4, "both", False, 1.),
    "f-augment": (4, 4, "encoder", True, 1.),
    "g-lrhalf": (4, 4, "encoder", False, .5),
}

STAGE = "8h"


def free_confirmed():
    if any(os.environ.get(k) != "true" for k in ("COLAB_FREE_CONFIRMED", "COLAB_REAL_TRAINING_CONFIRMED")):
        raise ValueError("Free research confirmation missing")


def run(root, args, public, progress):
    from huggingface_hub import snapshot_download
    from moonshine_voice import ModelArch, get_model_for_language

    epochs, rank, sites, augment, lr_scale = ARMS[args.arm]
    public["recipe"] = {"epochs":epochs, "rank":rank, "sites":sites, "augment":augment, "lr_scale":lr_scale}
    prefix = f"small-t3-{args.arm}-{args.run_key}"
    progress("private-input")
    store = storage()
    if not store.find("storage-proof-v1.zip"):
        raise ValueError("Missing private storage proof")
    input_sha = store.get("input-8h.zip", root/"input.zip")
    safe_extract(root/"input.zip", root/"input")
    data = root/"data"
    identity = restore_input(root/"input", data, STAGE)
    verified_rows(data, STAGE)
    store.get(INCUMBENT, root/"incumbent.zip")
    inc = root/"incumbent"
    unpack_checkpoint(root/"incumbent.zip", inc, {"model":"small", "stage":"1h", "sequence":1,
        "campaign":"asr-research-v2", "commit":INCUMBENT_COMMIT, "dev_sha256":identity["dev_sha256"]})
    if json.loads((inc/"1h/complete.json").read_text())["settings"]["revision"] != REVISION:
        raise ValueError("Incumbent revision mismatch")
    dev = list(cv_clips(data/"manifests/dev.jsonl"))
    public.update(train_clips=len(read_jsonl(data/"manifests/train-8h.jsonl")), dev_clips=len(dev),
                  base_public_revision=REVISION)
    progress("train")
    output = root/"model"
    training_run(SimpleNamespace(data=data, size="small", stages=[STAGE], portable_stage=STAGE,
        output=output, work=root/"train-work", sites=sites, rank=rank, batch=8, max_steps=6000,
        epochs=epochs, eval_every=200, device="cpu", revision=REVISION,
        research={"augment":augment,"lr_scale":lr_scale,"complete_budget":True}))
    rec = json.loads((output/STAGE/"complete.json").read_text())
    s,m = rec["settings"],rec["summary"]
    if (s["revision"] != REVISION or s["dev_sha256"] != identity["dev_sha256"]
        or s["stage_sha256"] != stage_fingerprint(read_jsonl(data/"manifests/train-8h.jsonl"))
        or tree_hash(output/STAGE/"adapted") != rec["checkpoint_files"]
        or s["rank"] != rank or s["sites"] != sites or s["research"]["epochs_requested"] != epochs):
        raise ValueError("Tuned checkpoint identity mismatch")
    public["training"] = {"seconds":round(rec["elapsed_seconds"],3), "steps":int(m["steps_run"]),
        "best_step":int(m["best_step"]), "steps_expected":int(s["steps_per_epoch"]*epochs),
        "steps_per_epoch":int(s["steps_per_epoch"]), "baseline_dev_loss":float(m["baseline_dev_loss"]),
        "best_dev_loss":float(m["best_dev_loss"]), "learning_rate":float(s["research"]["lr"]),
        "augmented_train_clips":s["research"]["augmented_train_clips"]}
    public["budget_complete"] = public["training"]["steps"] == public["training"]["steps_expected"]
    meta = {"schema":1,"model":"small","stage":STAGE,"sequence":1,"campaign":"small-tuning-v3",
            "commit":args.commit,"device":"cpu","input_sha256":input_sha,"dev_sha256":identity["dev_sha256"],
            "parent_sha256":None,"training_seconds":rec["elapsed_seconds"],"arm":args.arm,
            "not_a_deployment_approval":True}
    # Crucially, use a *fresh* controller rather than the connection that
    # downloaded the data hours ago. Store adapter first, then exact full model.
    checkpoint_work = root/"checkpoint"
    checkpoint_work.mkdir()
    progress("adapter-checkpoint")
    public["adapter_readback"] = False
    public["private_readback"] = False
    try:
        persist_adapter(storage, output, STAGE, prefix, checkpoint_work, meta)
        public["adapter_readback"] = True
    except Exception as exc:
        public["adapter_error_type"] = type(exc).__name__
    progress("full-checkpoint")
    try:
        public["checkpoint_parts"] = persist_full(storage, output, STAGE, prefix, checkpoint_work, meta)
        public["private_readback"] = True
    except Exception as exc:
        public["checkpoint_error_type"] = type(exc).__name__
    progress("export")
    base = Path(snapshot_download(BASES["small"], revision=REVISION,
         allow_patterns=["*.json","*.safetensors","*.model","*.txt","*.tiktoken"]))
    published, arch = get_model_for_language("es", ModelArch.SMALL_STREAMING)
    if arch != ModelArch.SMALL_STREAMING:
        raise ValueError("Wrong Spanish architecture")
    tokenizer = Path(published)/"tokenizer.bin"
    checkpoints = {"base":base,"incumbent":inc/"1h/adapted","candidate":output/STAGE/"adapted"}
    runtimes = {k:export_runtime(v,tokenizer,root/f"{k}-export",args.upstream,root/"export-work")
                for k,v in checkpoints.items()}
    public["repeats"] = []
    for i, order in enumerate(ORDERS,1):
        progress(f"replay-{i}")
        scores = {k:native_score(runtimes[k],"small",dev,root/f"score-{i}-{k}.json") for k in order}
        public["repeats"].append({"order":list(order),
            "metrics":{k:aggregate(v["summary"]) for k,v in scores.items()},
            "against_base":gates(scores["base"],scores["candidate"]),
            "against_incumbent":gates(scores["incumbent"],scores["candidate"])})
        progress(f"replay-{i}")
    public["strict_pass"] = (public["adapter_readback"] and public["private_readback"] and
        public["budget_complete"] and all(r[k]["strict_pass"] for r in public["repeats"]
        for k in ("against_base","against_incumbent")))
    public["status"] = "complete"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=(*ARMS,"storage-smoke"), required=True)
    p.add_argument("--run-key", required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--upstream", type=Path)
    p.add_argument("--metrics-output", type=Path, required=True)
    args = p.parse_args()
    if not COMMIT.fullmatch(args.commit) or not re.fullmatch(r"[0-9]{1,20}-[0-9]{1,4}",args.run_key):
        p.error("Invalid run identity")
    if args.arm != "storage-smoke" and args.upstream is None:
        p.error("Pinned upstream checkout required")
    started = time.monotonic()
    public = {"schema":1,"arm":args.arm,"status":"in-progress","phase":"preflight","not_a_deployment_approval":True}
    def progress(phase):
        public.update(phase=phase,wall_seconds=round(time.monotonic()-started,3))
        json_write(args.metrics_output,public)
    try:
        free_confirmed()
        with tempfile.TemporaryDirectory(prefix="voxbridge-small-t3-") as tmp:
            root = Path(tmp)
            if args.arm == "storage-smoke":
                progress("private-storage-smoke")
                if not storage().find("input-8h.zip") or not storage().find(INCUMBENT):
                    raise ValueError("Required immutable private inputs missing")
                public["checkpoint_parts"] = smoke(storage,f"small-t3-smoke-{args.run_key}",root)
                public.update(status="complete",adapter_readback=True,private_readback=True)
            else:
                configure_cpu(2)
                import torch
                torch.set_num_threads(2)
                run(root,args,public,progress)
    except Exception as exc:
        public.update(status="error",error_type=type(exc).__name__)
    progress(public["phase"])
    return int(public["status"] != "complete" or not public.get("private_readback") or not public.get("adapter_readback"))


if __name__ == "__main__":
    raise SystemExit(main())
