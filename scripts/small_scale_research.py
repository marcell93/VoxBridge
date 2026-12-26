"""Independent Small scaling arms; verified private train/dev, matched CPU replay."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from asr_research import aggregate, native_score
from bench_speech import edits, words
from colab_remote_training import storage, COMMIT
from colab_remote_worker import pack_checkpoint, unpack_checkpoint
from evaluate_rioplatense import configure_cpu, cv_clips, export_runtime, json_write
from kaggle_rioplatense_data import safe_extract, restore_input
from local_streaming_asr import tree_hash
from rioplatense_free import comparison
from rioplatense_scratch import verified_rows
from train_rioplatense import BASES, read_jsonl, stage_fingerprint, training_run

REVISION = "8cb0974f29ca24d6b645518c430efc8c57cd0073"
INCUMBENT = "asr-r2-small-51951489526-1.zip"
INCUMBENT_COMMIT = "f0b50c3bdae5cc5b7c134ff3d7c594d4f4cee877"
STAGES = ("4h", "8h")
ORDERS = (("base", "incumbent", "candidate"), ("candidate", "incumbent", "base"))


def gain_interval(a, b, draws=2000):
    """Paired clip bootstrap (not speaker-level); release aggregate only."""
    if not a or len(a) != len(b):
        raise ValueError("Unmatched bootstrap")
    refs, diffs = [], []
    for x, y in zip(a, b):
        if x["sample"] != y["sample"]:
            raise ValueError("Unmatched row identity")
        ref = words(x["sample"]["text"])
        refs.append(len(ref))
        diffs.append(edits(ref, words(x["text"])) - edits(ref, words(y["text"])))
    refs, diffs = np.array(refs), np.array(diffs)
    if not refs.sum():
        raise ValueError("Empty references")
    ids = np.random.default_rng(20261226).integers(0, len(a), size=(draws, len(a)))
    denominators = refs[ids].sum(axis=1)
    gains = 100 * diffs[ids].sum(axis=1)[denominators > 0] / denominators[denominators > 0]
    low, high = np.quantile(gains, [.025, .975])
    return {"point_pp": round(float(100 * diffs.sum() / refs.sum()), 4),
            "low_pp": round(float(low), 4), "high_pp": round(float(high), 4)}


def gates(a, b):
    pair = comparison(a, b)
    base, cand = aggregate(pair["baseline"]), aggregate(pair["candidate"])
    why = list(pair["reasons"])
    interval = gain_interval(a["rows"], b["rows"])
    if pair["wer_gain_pp"] < .2:
        why.append("gain-below-0.2pp")
    if cand["final_within_700ms"] < base["final_within_700ms"]:
        why.append("700ms-coverage-regression")
    if cand["p95_first_final_ms"] is None or cand["p95_first_final_ms"] > 700:
        why.append("700ms-p95-exceeded")
    if (base["p95_compute_ms"] is None or cand["p95_compute_ms"] is None or
            cand["p95_compute_ms"] > 1.1 * base["p95_compute_ms"]):
        why.append("compute-p95-regression")
    if interval["low_pp"] <= 0:
        why.append("bootstrap-improvement-uncertain")
    return {"research_pass": pair["eligible_for_further_testing"], "strict_pass": not why,
            "reasons": why, "wer_gain_pp": pair["wer_gain_pp"], "bootstrap": interval}


def persist(store, root, args, identity, input_sha, output, rec):
    clean = root / "handoff"
    stage = args.stage
    (clean / stage).mkdir(parents=True)
    shutil.copy2(output / "base.json", clean / "base.json")
    for filename in ("complete.json", "adapter.safetensors"):
        shutil.copy2(output / stage / filename, clean / stage / filename)
    shutil.copytree(output / stage / "adapted", clean / stage / "adapted")
    archive = root / "handoff.zip"
    meta = {"schema": 1, "model": "small", "stage": stage, "sequence": 1,
            "campaign": "small-scale-v1", "commit": args.commit, "device": "cpu",
            "input_sha256": input_sha, "dev_sha256": identity["dev_sha256"],
            "parent_sha256": None, "training_seconds": rec["elapsed_seconds"],
            "not_a_deployment_approval": True}
    pack_checkpoint(clean, archive, meta)
    unpack_checkpoint(archive, root / "verify-handoff", meta)
    store.put(f"small-scale-{stage}-{args.run_key}.zip", archive)


def run(root, args, public, progress):
    from huggingface_hub import snapshot_download
    from moonshine_voice import ModelArch, get_model_for_language

    store = storage()
    if not store.find("storage-proof-v1.zip"):
        raise ValueError("Missing storage proof")
    progress("private-input")
    input_sha = store.get(f"input-{args.stage}.zip", root / "input.zip")
    safe_extract(root / "input.zip", root / "input")
    data = root / "data"
    identity = restore_input(root / "input", data, args.stage)
    verified_rows(data, args.stage)
    # Validate the existing 1h research checkpoint, including dev identity.
    store.get(INCUMBENT, root / "incumbent.zip")
    incumbent = root / "incumbent"
    unpack_checkpoint(root / "incumbent.zip", incumbent, {
        "model": "small", "stage": "1h", "sequence": 1, "campaign": "asr-research-v2",
        "commit": INCUMBENT_COMMIT, "dev_sha256": identity["dev_sha256"]})
    settings = json.loads((incumbent / "1h/complete.json").read_text())["settings"]
    if settings["revision"] != REVISION or settings["dev_sha256"] != identity["dev_sha256"]:
        raise ValueError("Incumbent base/dev mismatch")
    dev = list(cv_clips(data / "manifests/dev.jsonl"))
    public["dev_clips"] = len(dev)
    public["train_clips"] = len(read_jsonl(data / "manifests" / f"train-{args.stage}.jsonl"))
    public["base_public_revision"] = REVISION
    progress("train")
    output = root / "model"
    training_run(SimpleNamespace(data=data, size="small", stages=[args.stage], portable_stage=args.stage,
        output=output, work=root / "train-work", sites="encoder", rank=4, batch=8,
        max_steps=5000, epochs=1, eval_every=100, device="cpu", revision=REVISION))
    rec = json.loads((output / args.stage / "complete.json").read_text())
    s, m = rec["settings"], rec["summary"]
    if (s["revision"] != REVISION or s["dev_sha256"] != identity["dev_sha256"]
            or s["stage_sha256"] != stage_fingerprint(read_jsonl(data/"manifests"/f"train-{args.stage}.jsonl"))
            or tree_hash(output / args.stage / "adapted") != rec["checkpoint_files"]):
        raise ValueError("Candidate identity mismatch")
    public["training"] = {"seconds": round(rec["elapsed_seconds"], 3), "steps": int(m["steps_run"]),
                          "best_step": int(m["best_step"]), "steps_per_epoch": int(s["steps_per_epoch"]),
                          "baseline_dev_loss": float(m["baseline_dev_loss"]),
                          "best_dev_loss": float(m["best_dev_loss"])}
    if public["training"]["steps"] != public["training"]["steps_per_epoch"]:
        raise ValueError("Incomplete training epoch")
    progress("checkpoint")
    try:
        persist(store, root, args, identity, input_sha, output, rec)
        public["private_readback"] = True
    except Exception as exc:
        # Keep the measurements even if persistence fails, never qualify.
        public["private_readback"] = False
        public["checkpoint_error_type"] = type(exc).__name__
    progress("export")
    base = Path(snapshot_download(BASES["small"], revision=REVISION,
                allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken"]))
    published, arch = get_model_for_language("es", ModelArch.SMALL_STREAMING)
    if arch != ModelArch.SMALL_STREAMING:
        raise ValueError("Wrong architecture")
    tokenizer = Path(published) / "tokenizer.bin"
    checkpoints = {"base": base, "incumbent": incumbent / "1h/adapted",
                   "candidate": output / args.stage / "adapted"}
    runtimes = {name: export_runtime(path, tokenizer, root / f"{name}-export", args.upstream,
                                      root / "export-work") for name, path in checkpoints.items()}
    public["repeats"] = []
    for i, order in enumerate(ORDERS, 1):
        progress(f"replay-{i}")
        scores = {name: native_score(runtimes[name], "small", dev, root / f"score-{i}-{name}.json")
                  for name in order}
        public["repeats"].append({"order": list(order),
            "metrics": {k: aggregate(v["summary"]) for k, v in scores.items()},
            "against_base": gates(scores["base"], scores["candidate"]),
            "against_incumbent": gates(scores["incumbent"], scores["candidate"])})
        progress(f"replay-{i}")
    public["strict_pass"] = public["private_readback"] and all(
        r[k]["strict_pass"] for r in public["repeats"] for k in ("against_base", "against_incumbent"))
    public["status"] = "complete"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=STAGES, required=True)
    p.add_argument("--run-key", required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--metrics-output", type=Path, required=True)
    args = p.parse_args()
    if not COMMIT.fullmatch(args.commit) or not re.fullmatch(r"[0-9]{1,20}-[0-9]{1,4}", args.run_key):
        p.error("Invalid run identity")
    started = time.monotonic()
    public = {"schema": 1, "stage": args.stage, "status": "in-progress", "phase": "preflight",
              "not_a_deployment_approval": True}
    def progress(phase):
        public["phase"] = phase
        public["wall_seconds"] = round(time.monotonic() - started, 3)
        json_write(args.metrics_output, public)
    try:
        if any(os.environ.get(k) != "true" for k in ("COLAB_FREE_CONFIRMED", "COLAB_REAL_TRAINING_CONFIRMED")):
            raise ValueError("Free training not confirmed")
        configure_cpu(2)
        import torch
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory(prefix="voxbridge-small-scale-") as tmp:
            run(Path(tmp), args, public, progress)
    except Exception as exc:
        public.update(status="error", error_type=type(exc).__name__)
    progress(public["phase"])
    return int(public["status"] != "complete" or not public["private_readback"])


if __name__ == "__main__":
    raise SystemExit(main())
