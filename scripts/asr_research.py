"""Owner-gated, private, CPU-only ASR research on verified 1h train/dev input.

Independent runs: Scratch learnability, Tiny and Small supervised LoRA,
and a reference-filtered sequence-distillation Tiny arm. Only aggregate
metrics leave the runner; no test corpus, model promotion or paid API.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import time
from types import SimpleNamespace

from bench_speech import edits, words
from evaluate_rioplatense import configure_cpu, cv_clips, export_runtime, score_runtime, json_write
from train_rioplatense import BASES, read_jsonl, stage_fingerprint, training_run
from rioplatense_free import comparison
from local_streaming_asr import load_engine, replay, summarize, tree_hash
from colab_remote_training import storage, COMMIT
from colab_remote_worker import make_zip, pack_checkpoint, unpack_checkpoint
from colab_transfer import digest
from kaggle_rioplatense_data import safe_extract, restore_input
from rioplatense_scratch import verified_rows

ARMS = ("scratch", "tiny", "small", "tiny-distill")
STAGE = "1h"
MAX_REPLACE_FRACTION = .25
MAX_TEACHER_WER = .20
CRITICAL = {"no", "nunca", "sin", "tampoco", "jamás", "ni", "nada"}


def critical(tokens):
    return [t for t in tokens if t.isdecimal() or t in CRITICAL]


def choose_target(reference, teacher):
    """Only short, near-reference, noncritical differences are eligible."""
    ref, hyp = words(reference), words(teacher)
    if (not ref or not hyp or ref == hyp or critical(ref) != critical(hyp) or
            edits(ref, hyp) / len(ref) > MAX_TEACHER_WER):
        return reference, False
    # Retain teacher punctuation/case but not arbitrary markup or excessive text.
    text = teacher.strip()
    if not text or len(text) > 2 * len(reference) or any(ord(c) < 32 for c in text):
        return reference, False
    return text, True


def distilled_rows(rows, hypotheses):
    if len(rows) != len(hypotheses) or not rows:
        raise ValueError("Teacher/manifest size mismatch")
    result, accepted, eligible = [], 0, 0
    cap = math.floor(len(rows) * MAX_REPLACE_FRACTION)
    for row, hyp in zip(rows, hypotheses):
        text, ok = choose_target(row["text"], hyp)
        eligible += int(ok)
        use = ok and accepted < cap
        result.append({**row, "text": text if use else row["text"]})
        accepted += int(use)
    return result, {"teacher_eligible": eligible, "teacher_targets_used": accepted,
                    "human_targets_retained": len(rows) - accepted}


def distillation_manifest(data, destination, hypotheses):
    src = read_jsonl(data / "manifests/train-1h.jsonl")
    report = json.loads((data / "data-report.json").read_text())
    if stage_fingerprint(src) != report["stages"][STAGE]["sha256"]:
        raise ValueError("Original train manifest changed")
    new, counts = distilled_rows(src, hypotheses)
    if [r["audio"] for r in new] != [r["audio"] for r in src]:
        raise ValueError("Distillation audio identity changed")
    manifest = destination / "manifests"
    manifest.mkdir(parents=True)
    (manifest / "train-1h.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in new))
    shutil.copy2(data / "manifests/dev.jsonl", manifest / "dev.jsonl")
    new_report = copy.deepcopy(report)
    new_report["stages"][STAGE]["sha256"] = stage_fingerprint(new)
    json_write(destination / "data-report.json", new_report)
    verified_rows(destination, STAGE)
    return counts


def aggregate(m):
    """Do not copy free-form fields, text, paths, speaker or dataset identities."""
    keys = ("n", "nonempty", "errors", "wer_pct", "critical_lexical_mismatches",
            "final_within_700ms", "rtf_p95")
    result = {key: m[key] for key in keys}
    for src, key in (("compute_ms", "p95_compute_ms"),
                     ("first_final_after_clip_ms", "p95_first_final_ms")):
        result[key] = m[src]["p95_ms"] if m.get(src) else None
    for value in result.values():
        if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
            raise ValueError("Non-numeric aggregate metric")
    return result


def resolve_base(size):
    from huggingface_hub import HfApi, snapshot_download
    from moonshine_voice import ModelArch, get_model_for_language
    repo = BASES[size]
    revision = HfApi().model_info(repo).sha
    if not COMMIT.fullmatch(revision):
        raise ValueError("No immutable public model revision")
    pinned = Path(snapshot_download(repo, revision=revision,
              allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken"]))
    arch = ModelArch.TINY_STREAMING if size == "tiny" else ModelArch.SMALL_STREAMING
    published, actual = get_model_for_language("es", arch)
    if actual != arch:
        raise ValueError("Wrong Spanish streaming architecture")
    return pinned, revision, Path(published) / "tokenizer.bin"


def native_score(runtime, size, clips, dest):
    score_runtime(runtime, size, clips, dest, 2)
    report = json.loads(dest.read_text())
    if report["summary"]["n"] != len(clips) or report["summary"]["errors"]:
        raise ValueError("Incomplete native dev score")
    return report


def teacher_labels(root, data, upstream, public):
    checkpoint, rev, tokenizer = resolve_base("small")
    public["teacher_public_revision"] = rev
    runtime = export_runtime(checkpoint, tokenizer, root / "teacher-export", upstream, root / "teacher-work")
    clips = list(cv_clips(data / "manifests/train-1h.jsonl"))
    engine = load_engine("moonshine-small", "es", 2, runtime)
    try:
        rows = [{"sample": sample, **replay(engine, pcm)} for sample, pcm in clips]
    finally:
        engine.close()
    m = summarize(rows)
    if m["errors"] or m["n"] != len(clips):
        raise ValueError("Teacher training replay incomplete")
    public["teacher_train"] = aggregate(m)
    return [r["text"] for r in rows]


def persist_arm(store, root, run_key, arm, size, identity, input_hash, output, rec, commit):
    name = f"asr-r2-{arm}-{run_key}.zip"
    if store.find(name):
        raise ValueError("Immutable research checkpoint already exists")
    clean = root / "private-handoff"
    (clean / STAGE).mkdir(parents=True)
    shutil.copy2(output / "base.json", clean / "base.json")
    for filename in ("complete.json", "adapter.safetensors"):
        shutil.copy2(output / STAGE / filename, clean / STAGE / filename)
    shutil.copytree(output / STAGE / "adapted", clean / STAGE / "adapted")
    archive = root / "private-handoff.zip"
    meta = {"schema": 1, "model": size, "stage": STAGE, "sequence": 1,
            "campaign": "asr-research-v2", "commit": commit, "device": "cpu",
            "input_sha256": input_hash, "dev_sha256": identity["dev_sha256"],
            "parent_sha256": None, "training_seconds": rec["elapsed_seconds"],
            "training_variant": arm, "not_a_deployment_approval": True}
    pack_checkpoint(clean, archive, meta)
    unpack_checkpoint(archive, root / "verify-handoff", meta)
    store.put(name, archive)  # immutable checksum and readback
    return True


def moonshine_run(store, root, args, identity, input_hash, public, progress):
    size = "small" if args.arm == "small" else "tiny"
    data = root / "data"
    original_data = data
    if args.arm == "tiny-distill":
        progress("teacher")
        hyps = teacher_labels(root, data, args.upstream, public)
        data = root / "distilled-data"
        public["distillation"] = distillation_manifest(original_data, data, hyps)
        if not public["distillation"]["teacher_targets_used"]:
            public["status"] = "no-eligible-teacher-targets"
            return
    progress("baseline")
    base, rev, tokenizer = resolve_base(size)
    public["base_public_revision"] = rev
    dev = list(cv_clips(original_data / "manifests/dev.jsonl"))
    public["train_clips"] = len(read_jsonl(data / "manifests/train-1h.jsonl"))
    public["dev_clips"] = len(dev)
    baseline = export_runtime(base, tokenizer, root / "baseline-export", args.upstream, root / "export-work")
    # Measure baseline now, before training, and remeasure after adaptation
    # below. The latter is the matched comparison on this runner.
    b = native_score(baseline, size, dev, root / "pretrain-baseline.json")
    public["baseline_initial"] = aggregate(b["summary"])
    progress("train")
    output = root / "model"
    training_run(SimpleNamespace(data=data, size=size, stages=[STAGE], portable_stage=STAGE,
        output=output, work=root / "train-work", sites="encoder", rank=4, batch=8,
        max_steps=5000, epochs=1, eval_every=25, device="cpu", revision=rev))
    rec = json.loads((output / STAGE / "complete.json").read_text())
    if (rec["settings"]["revision"] != rev or rec["settings"]["dev_sha256"] != identity["dev_sha256"]
            or rec["settings"]["stage_sha256"] != stage_fingerprint(read_jsonl(data / "manifests/train-1h.jsonl"))
            or tree_hash(output / STAGE / "adapted") != rec["checkpoint_files"]):
        raise ValueError("Adaptation identity mismatch")
    summary = rec["summary"]
    public["training"] = {"seconds": round(rec["elapsed_seconds"], 3),
                          "steps": int(summary["steps_run"]), "best_step": int(summary["best_step"]),
                          "baseline_dev_loss": float(summary["baseline_dev_loss"]),
                          "best_dev_loss": float(summary["best_dev_loss"]),
                          "steps_per_epoch": int(rec["settings"]["steps_per_epoch"])}
    progress("checkpoint")
    try:
        public["private_readback"] = persist_arm(store, root, args.run_key, args.arm, size, identity, input_hash,
                                                output, rec, args.commit)
    except Exception as exc:
        # Preserve native evaluation results even when the private transfer
        # fails; no candidate is eligible without verified readback.
        public["private_readback"] = False
        public["checkpoint_error_type"] = type(exc).__name__
    progress("paired-evaluation")
    candidate = export_runtime(output / STAGE / "adapted", tokenizer, root / "candidate-export",
                               args.upstream, root / "export-work")
    a = native_score(baseline, size, dev, root / "baseline.json")
    b = native_score(candidate, size, dev, root / "candidate.json")
    pair = comparison(a, b)
    public["paired"] = {"baseline": aggregate(pair["baseline"]), "candidate": aggregate(pair["candidate"]),
                        "wer_gain_pp": pair["wer_gain_pp"],
                        "eligible_for_further_testing": pair["eligible_for_further_testing"] and public["private_readback"],
                        "reasons": pair["reasons"] + ([] if public["private_readback"] else ["checkpoint-not-verified"])}
    public["status"] = "complete"


def scratch_run(store, root, args, identity, public, progress):
    import torch
    from scratch_learning_probe import run
    def save(model, opt, variant, epoch, metrics):
        temp = root / f"scratch-{epoch}"
        temp.mkdir()
        checkpoint = temp / "training.pt"
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "variant": variant,
                    "epoch": epoch, "identity": identity, "commit": args.commit}, checkpoint)
        json_write(temp / "receipt.json", {"epoch": epoch, "variant": variant, "metrics": metrics,
                "checkpoint_sha256": digest(checkpoint), "not_a_deployment_approval": True})
        archive = root / f"scratch-{epoch}.zip"
        make_zip(temp, archive)
        store.put(f"asr-r2-scratch-{args.run_key}-{epoch:03}.zip", archive)
    def update(report):
        public["scratch"] = report
        progress("scratch")
    public["scratch"] = run(root / "data", update, save)
    public["status"] = "complete"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--run-key", required=True)
    p.add_argument("--commit", required=True)
    p.add_argument("--upstream", type=Path)
    p.add_argument("--metrics-output", type=Path, required=True)
    args = p.parse_args()
    if not COMMIT.fullmatch(args.commit) or not re.fullmatch(r"[0-9]{1,20}-[0-9]{1,4}", args.run_key):
        p.error("Invalid immutable run identity")
    if args.arm != "scratch" and not args.upstream:
        p.error("Pinned upstream checkout required")
    public = {"schema": 1, "arm": args.arm, "status": "in-progress",
              "phase": "preflight", "not_a_deployment_approval": True}
    def progress(phase):
        public["phase"] = phase
        json_write(args.metrics_output, public)
    started = time.monotonic()
    try:
        if any(os.environ.get(v) != "true" for v in ("COLAB_FREE_CONFIRMED", "COLAB_REAL_TRAINING_CONFIRMED")):
            raise ValueError("Explicit free research confirmation missing")
        configure_cpu(2)
        import torch
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory(prefix="voxbridge-asr-r2-") as tmp:
            root = Path(tmp)
            progress("private-input")
            store = storage()
            if not store.find("storage-proof-v1.zip"):
                raise ValueError("Private storage proof missing")
            input_hash = store.get("input-1h.zip", root / "input.zip")
            safe_extract(root / "input.zip", root / "input")
            identity = restore_input(root / "input", root / "data", STAGE)
            verified_rows(root / "data", STAGE)
            if args.arm == "scratch":
                scratch_run(store, root, args, identity, public, progress)
            else:
                moonshine_run(store, root, args, identity, input_hash, public, progress)
    except Exception as exc:
        # Raw library logs stay in private ephemeral runner storage; don't
        # propagate the message or repr, which could contain a transcript.
        public["status"] = "error"
        public["error_type"] = type(exc).__name__
    public["wall_seconds"] = round(time.monotonic() - started, 3)
    progress(public["phase"])
    return int(public["status"] == "error" or public.get("private_readback") is False)


if __name__ == "__main__":
    raise SystemExit(main())
