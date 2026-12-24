#!/usr/bin/env python3
"""Budget-aware Colab companion: train on GPU, evaluate on CPU, never deploy.

Preserves the original experiment/receipts and reserves test data. Only train
pending independent arms. The upstream trainer does NOT support mid-arm
optimizer resume; completed arms are reusable, an interrupted arm may restart.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

from evaluate_rioplatense import (UPSTREAM, configure_cpu, cv_clips, export_runtime,
                                  json_write, score_runtime)
from local_streaming_asr import tree_hash
from train_rioplatense import BASES, read_jsonl, stage_fingerprint, training_budget

STAGES = ("1h", "4h", "8h", "full")
# Experimental thresholds, deliberately stricter than accuracy-only dev selection.
MIN_WER_GAIN_PP = 0.2
MAX_RELATIVE_SLOWDOWN = 0.10
MAX_FINAL_P95_EXTRA_MS = 50.0


def completed_arms(output, data, size, *, validate_weights=True):
    completed = {}
    base_file = output / "base.json"
    base = json.loads(base_file.read_text()) if base_file.is_file() else None
    for stage in STAGES:
        path = output / stage / "complete.json"
        if not path.is_file():
            continue
        rec = json.loads(path.read_text())
        settings = rec["settings"]
        if (not base or base["repo"] != BASES[size] or
                settings["base_repo"] != base["repo"] or settings["revision"] != base["revision"] or
                settings["stage"] != stage or
                settings["stage_sha256"] != data["stages"][stage]["sha256"] or
                settings["dev_sha256"] != data["splits"]["dev"]["sha256"] or
                settings["benchmark_manifest_sha256"] != data["benchmark_manifest_sha256"]):
            raise ValueError(f"Completed arm {stage} has incompatible identity")
        if validate_weights and tree_hash(output / stage / "adapted") != rec["checkpoint_files"]:
            raise ValueError(f"Completed checkpoint {stage} did not pass integrity check")
        completed[stage] = rec
    return completed


def plan_stages(data, completed, minutes, batch, max_steps):
    """Conservative estimates, not a guaranteed runtime or quota entitlement."""
    seconds = minutes * 60
    remaining = max(0, seconds - 300)  # overhead reserve before starting more work
    rates = [float(r["elapsed_seconds"]) / max(1, r["summary"]["steps_run"])
             for r in completed.values()
             if r.get("elapsed_seconds", 0) > 0 and r.get("summary", {}).get("steps_run", 0) > 0]
    rate = max(rates, default=None)
    tasks = []
    for stage in STAGES:
        if stage not in data["stages"] or stage in completed:
            continue
        clips = data["stages"][stage]["clips"]
        _, steps, _ = training_budget(clips, batch, 2, max_steps, 100)
        estimate = None if rate is None else math.ceil(steps * rate * 2.0 + 180)
        if estimate is None:
            # Without a measurement, run only the smallest missing arm.
            if not tasks and remaining > 0:
                tasks.append({"stage": stage, "steps": steps, "estimated_seconds": None})
            break
        if estimate > remaining:
            break
        remaining -= estimate
        tasks.append({"stage": stage, "steps": steps, "estimated_seconds": estimate})
    return tasks


def comparison(base, candidate):
    """Use only paired dev reports measured in the same evaluation process.

    Different model runs from arbitrary Colab machines are not comparable for
    timing. This gate is experimental—not authorization to deploy.
    """
    if (base["samples_sha256"] != candidate["samples_sha256"] or
            base["threads"] != candidate["threads"] or base["paced"] != candidate["paced"]):
        raise ValueError("Reports are not matched")
    a, b = base["summary"], candidate["summary"]
    if a["n"] != b["n"] or a["reference_words"] != b["reference_words"] or not a["n"]:
        raise ValueError("Different validation corpus")
    gain = a["wer_pct"] - b["wer_pct"]
    a_final, b_final = a["first_final_after_clip_ms"], b["first_final_after_clip_ms"]
    reasons = []
    if a["errors"] or b["errors"] or b["nonempty"] < a["nonempty"]:
        reasons.append("errors-or-completeness")
    if gain + 1e-10 < MIN_WER_GAIN_PP:
        reasons.append("insufficient-wer-gain")
    if b["critical_lexical_mismatches"] > a["critical_lexical_mismatches"]:
        reasons.append("critical-words-regression")
    if not a_final or not b_final or a_final["n"] != a["n"] or b_final["n"] != b["n"]:
        reasons.append("missing-final-timing")
    else:
        bound = max(0, a_final["p95_ms"]) * (1 + MAX_RELATIVE_SLOWDOWN) + MAX_FINAL_P95_EXTRA_MS
        if b_final["p95_ms"] > bound:
            reasons.append("first-final-p95-regression")
    if a["rtf_p95"] is None or b["rtf_p95"] is None or b["rtf_p95"] > min(1.0, a["rtf_p95"] * (1 + MAX_RELATIVE_SLOWDOWN)):
        reasons.append("rtf-p95-regression")
    return {"baseline": a, "candidate": b, "wer_gain_pp": round(gain, 4),
            "eligible_for_further_testing": not reasons, "reasons": reasons,
            "not_a_deployment_approval": True}


def get_local_export(checkpoint, tokenizer, output, upstream, work):
    """Reuse exact validated ORT export even if CPU environment versions changed."""
    receipt = output / "export.json"
    if receipt.is_file():
        saved = json.loads(receipt.read_text())
        settings = saved["settings"]
        if (settings["checkpoint_files"] != tree_hash(checkpoint) or
                settings["tokenizer_sha256"] != hashlib.sha256(tokenizer.read_bytes()).hexdigest() or
                settings["upstream"] != UPSTREAM or tree_hash(output / "ort") != saved["runtime_files"]):
            raise ValueError(f"Existing runtime export is invalid: {output}")
        return output / "ort"
    return export_runtime(checkpoint, tokenizer, output, upstream, work)


def paired_evaluate(args, data, completed):
    from huggingface_hub import snapshot_download
    from moonshine_voice import ModelArch, get_model_for_language
    from importlib.metadata import version

    if not completed:
        print("No completed arms to evaluate.")
        return
    configure_cpu(args.threads)
    base = json.loads((args.output / "base.json").read_text())
    incumbent = None
    incumbent_version = 0
    incumbent_hashes = None
    if args.incumbent:
        registry = json.loads((args.incumbent/"manifest.json").read_text())
        if (registry.get("status") != "approved" or registry.get("windows_end_to_end_validated") is not True or
                registry["size"] != args.size or type(registry["version"]) is not int or registry["version"] < 1):
            raise ValueError("Invalid incumbent model manifest")
        incumbent = args.incumbent/"ort"
        incumbent_hashes = tree_hash(incumbent)
        if incumbent_hashes != registry["runtime_files"]:
            raise ValueError("Incumbent runtime hash mismatch")
        incumbent_version = registry["version"]
    pinned = Path(snapshot_download(base["repo"], revision=base["revision"],
                    allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken"]))
    arch = ModelArch.TINY_STREAMING if args.size == "tiny" else ModelArch.SMALL_STREAMING
    published, actual_arch = get_model_for_language("es", arch)
    if arch != actual_arch:
        raise ValueError("Unexpected catalog model")
    tokenizer = Path(published) / "tokenizer.bin"
    manifest = args.data / "manifests/dev.jsonl"
    if stage_fingerprint(read_jsonl(manifest)) != data["splits"]["dev"]["sha256"]:
        raise ValueError("Dev manifest changed")
    clips = list(cv_clips(manifest))
    continual = data.get("continual")
    external_clips = None
    if continual:
        external = args.data/"manifests/continual-dev.jsonl"
        if stage_fingerprint(read_jsonl(external)) != continual["dev"]["sha256"]:
            raise ValueError("Continual dev manifest changed")
        external_clips = [(dict(row, origin="authorized-conversation-dev"), pcm)
                          for row,pcm in cv_clips(external)]
    # New process/unique run every time: never compare fresh latency with older
    # cached measurements from a different session. No evaluation on the test set.
    group = args.output / "free-eval"
    group.mkdir(exist_ok=True)
    session = group / ("session-" + uuid.uuid4().hex)
    session.mkdir()
    deadline = time.monotonic() + args.budget_minutes * 60
    runtimes = args.output / "exports"
    runtimes.mkdir(exist_ok=True)
    work = args.work / session.name
    work.mkdir(parents=True)
    report = {"session": session.name, "size": args.size, "threads": args.threads,
              "moonshine_voice": version("moonshine-voice"), "dev_sha256": data["splits"]["dev"]["sha256"],
              "continual_dev_sha256": continual["dev"]["sha256"] if continual else None,
              "incumbent_version":incumbent_version,
              "comparisons": {}, "not_a_deployment_approval": True}

    def score(stage, ckpt):
        runtime = incumbent if stage == "baseline" and incumbent else get_local_export(ckpt, tokenizer, runtimes / stage, args.upstream, work)
        # Copy to VM disk, avoiding Drive latency during inference.
        local = work / (stage + "-ort")
        shutil.copytree(runtime, local)
        if tree_hash(local) != tree_hash(runtime):
            raise ValueError("Local runtime copy differs from verified Drive export")
        path = session / (stage + ".json")
        try:
            score_runtime(local, args.size, clips, path, args.threads)
            primary = json.loads(path.read_text())
            extra = None
            if external_clips:
                extra_path = session/(stage+"-continual-dev.json")
                score_runtime(local,args.size,external_clips,extra_path,args.threads)
                extra = json.loads(extra_path.read_text())
            return primary,extra
        finally:
            shutil.rmtree(local)

    # Prior completed comparison is reusable evidence, never a fresh timing
    # comparison. Only skip when both checkpoint identities/settings match.
    pending = []
    prior = []
    for old in sorted(group.glob("session-*/pair-*.json")):
        record = json.loads(old.read_text())
        if (record["dev_sha256"] == report["dev_sha256"] and record["base_revision"] == base["revision"]
                and record["threads"] == args.threads and record["moonshine_voice"] == report["moonshine_voice"]
                and record.get("continual_dev_sha256") == report["continual_dev_sha256"]
                and record.get("incumbent_version") == incumbent_version
                and (not incumbent or record.get("baseline_runtime_files") == incumbent_hashes)
                and record.get("policy") == 3):
            prior.append(record)
    for stage, rec in completed.items():
        if not args.remeasure and any(r["stage"] == stage and r["checkpoint_files"] == rec["checkpoint_files"] for r in prior):
            continue
        pending.append(stage)
    if not pending:
        print("All completed arms already have same-session comparisons. Use --remeasure for a fresh comparison.")
        return
    if time.monotonic() >= deadline:
        return
    b, b_external = score("baseline", pinned)
    for stage in pending:
        if time.monotonic() >= deadline:
            break  # never kill a running evaluation; preserve completed comparisons
        c, c_external = score(stage, args.output / stage / "adapted")
        result = comparison(b, c)
        external_result = comparison(b_external,c_external) if external_clips else None
        if external_result is not None:
            result["continual_dev"] = external_result
            if not external_result["eligible_for_further_testing"]:
                result["eligible_for_further_testing"] = False
                result["reasons"].append("continual-dev-regression-or-insufficient-gain")
        record = {"policy": 3, "stage": stage, "base_revision": base["revision"],
                  "incumbent_version":incumbent_version,
                  "continual_dev_sha256": report["continual_dev_sha256"],
                  "dev_sha256": report["dev_sha256"], "threads": args.threads,
                  "moonshine_voice": report["moonshine_voice"], "checkpoint_files": completed[stage]["checkpoint_files"],
                  "baseline_runtime_files": b["model_files"], "candidate_runtime_files": c["model_files"],
                  "result": result}
        json_write(session / f"pair-{stage}.json", record)
        report["comparisons"][stage] = result
        json_write(session / "summary.json", report)
        print(json.dumps({"stage":stage, **result}, indent=2), flush=True)
    print(f"Reports saved to {session}; no model pushed or promoted.")


def run(args):
    data = json.loads((args.data / "data-report.json").read_text())
    completed = completed_arms(args.output, data, args.size)
    if args.mode == "evaluate":
        paired_evaluate(args, data, completed)
        return
    tasks = plan_stages(data, completed, args.budget_minutes, args.batch, args.max_steps)
    print(json.dumps({"completed":list(completed), "planned":tasks, "budget_minutes":args.budget_minutes,
                      "estimate_only":True, "mid_arm_resume":False},indent=2), flush=True)
    if args.mode == "plan" or not tasks:
        return
    if (args.output / "selection.json").exists():
        raise ValueError("Finalized experiment: keep it immutable; start another experiment")
    subprocess.run([sys.executable, str(Path(__file__).with_name("train_rioplatense.py")),
                    "--data", str(args.data), "--output", str(args.output), "--work", str(args.work),
                    "--size", args.size, "--sites", args.sites, "--batch", str(args.batch),
                    "--max-steps", str(args.max_steps), "--stages", *[t["stage"] for t in tasks],
                    "--device", "cuda"], check=True)
    print("Training phase finished. Switch to a CPU runtime for evaluation; do not leave GPU idle.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("plan","train","evaluate"), required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--size", choices=tuple(BASES), default="small")
    p.add_argument("--sites", choices=("both","encoder","decoder"), default="both")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--budget-minutes", type=int, default=180)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--remeasure", action="store_true")
    p.add_argument("--incumbent",type=Path,help="Approved version folder containing manifest.json and ort/")
    a = p.parse_args()
    if not (1 <= a.budget_minutes <= 660 and 1 <= a.batch <= 16 and
            1 <= a.max_steps <= 20000 and 1 <= a.threads <= 16):
        p.error("Invalid resource limits")
    run(a)
