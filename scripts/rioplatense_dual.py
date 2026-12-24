"""Train/evaluate separate Spanish ASR architectures without competing for the same GPU.

Each size has its own immutable receipts, checkpoints, exports and dev pairs.
The campaign shares a single soft wall-clock budget; no cloud credentials or
test data are used. Cross-size comparison is a dev-only research report.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

from evaluate_rioplatense import configure_cpu, cv_clips, json_write, score_runtime
from local_streaming_asr import tree_hash
from rioplatense_free import STAGES, completed_arms
from train_rioplatense import read_jsonl, stage_fingerprint

SIZES = ("tiny", "small")


def schedule(outputs, data, mode):
    completed = {size: completed_arms(outputs[size], data, size) for size in SIZES}
    active = [size for size in SIZES if mode != "train" or set(completed[size]) != set(data["stages"])]
    # First give the less explored architecture a turn (Tiny wins initial ties).
    active.sort(key=lambda size: (len(completed[size]), SIZES.index(size)))
    return active, completed


def run_campaign(args, *, clock=time.monotonic, runner=subprocess.run):
    data = json.loads((args.data / "data-report.json").read_text())
    outputs = {"tiny": args.tiny_output, "small": args.small_output}
    active, completed = schedule(outputs, data, args.mode)
    if args.scratch_output and (args.mode != "evaluate" or (args.scratch_output / args.scratch_stage / "training.pt").is_file()):
        # Scratch gets its own allocation; no shared pretrained optimizer.
        active.insert(1 if active else 0, "scratch")
    deadline = clock() + args.budget_minutes * 60
    for index, size in enumerate(active):
        remaining = math.floor((deadline - clock()) / 60)
        if remaining < 1:
            print("Session budget exhausted; resume the remaining architecture in a new session.")
            break
        # Reserve an equal share for each unvisited size. Unused time passes
        # to the next one; a running arm is never forcibly interrupted.
        minutes = max(1, remaining // (len(active) - index))
        if size == "scratch":
            command = [sys.executable, str(Path(__file__).with_name("rioplatense_scratch.py")),
                       "--mode", args.mode, "--data", str(args.data),
                       "--output", str(args.scratch_output / args.scratch_stage),
                       "--stage", args.scratch_stage, "--epochs", str(args.scratch_epochs),
                       "--batch", str(args.scratch_batch), "--budget-minutes", str(minutes),
                       "--device", "cuda" if args.mode == "train" else "cpu",
                       "--threads", str(args.threads)]
            runner(command, check=True)
            continue
        print(json.dumps({"size": size, "completed": list(completed[size]),
                          "allocated_minutes": minutes, "mode": args.mode}), flush=True)
        command = [sys.executable, str(Path(__file__).with_name("rioplatense_free.py")),
                   "--mode", args.mode, "--data", str(args.data), "--output", str(outputs[size]),
                   "--work", str(args.work / size), "--upstream", str(args.upstream),
                   "--size", size, "--sites", args.sites, "--batch", str(args.batch),
                   "--max-steps", str(args.max_steps), "--budget-minutes", str(minutes),
                   "--threads", str(args.threads)]
        if args.remeasure:
            command.append("--remeasure")
        runner(command, check=True)


def verified_exports(output, completed):
    for stage in ("baseline", *STAGES):
        if stage != "baseline" and stage not in completed:
            continue
        root = output / "exports" / stage
        receipt = root / "export.json"
        if not receipt.is_file():
            continue
        saved = json.loads(receipt.read_text())
        runtime = root / "ort"
        if tree_hash(runtime) != saved["runtime_files"]:
            raise ValueError("Export hash mismatch")
        if stage != "baseline" and saved["settings"]["checkpoint_files"] != completed[stage]["checkpoint_files"]:
            raise ValueError("Export is not the completed adaptation")
        if stage == "baseline":
            if not completed:
                continue
            base = json.loads((output / "base.json").read_text())
            pairs = [json.loads(p.read_text()) for p in (output / "free-eval").glob("session-*/pair-*.json")]
            if not any(r.get("incumbent_version") == 0 and r.get("base_revision") == base["revision"]
                       and r.get("baseline_runtime_files") == saved["runtime_files"] for r in pairs):
                continue  # wait for a verified paired export
        yield stage, runtime


def compare_dev(args):
    """Score all available verified exports in one CPU process on identical dev clips."""
    data = json.loads((args.data / "data-report.json").read_text())
    manifest = args.data / "manifests/dev.jsonl"
    if stage_fingerprint(read_jsonl(manifest)) != data["splits"]["dev"]["sha256"]:
        raise ValueError("Dev manifest changed")
    clips = list(cv_clips(manifest))
    groups = {"common-voice-dev": clips}
    if data.get("continual"):
        extra = args.data / "manifests/continual-dev.jsonl"
        if stage_fingerprint(read_jsonl(extra)) != data["continual"]["dev"]["sha256"]:
            raise ValueError("Conversation dev manifest changed")
        groups["conversation-dev"] = list(cv_clips(extra))
    configure_cpu(args.threads)
    outputs = {"tiny": args.tiny_output, "small": args.small_output}
    report_dir = args.report_dir / ("session-" + uuid.uuid4().hex)
    report_dir.mkdir(parents=True)
    report = {"dev_sha256": data["splits"]["dev"]["sha256"], "threads": args.threads,
              "models": {}, "not_a_deployment_approval": True}
    deadline = time.monotonic() + args.budget_minutes * 60
    expected = [f"{size}/{stage}" for size in SIZES for stage in ("baseline", *data["stages"])]
    if args.scratch_output:
        expected.append(f"scratch/{args.scratch_stage}")
    report["expected"] = expected
    candidates = {}
    for size in SIZES:
        complete = completed_arms(outputs[size], data, size)
        for stage, runtime in verified_exports(outputs[size], complete):
            candidates[(size, stage)] = (runtime, complete.get(stage))
    if args.scratch_output:
        scratch = args.scratch_output / args.scratch_stage
        if (scratch / "training.pt").is_file() and time.monotonic() < deadline:
            import torch
            from rioplatense_scratch import load_scratch, score, file_hash
            torch.set_num_threads(args.threads)
            args.work.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=args.work) as tmp:
                local = Path(tmp)
                shutil.copy2(scratch / "training.pt", local / "training.pt")
                if file_hash(local / "training.pt") != file_hash(scratch / "training.pt"):
                    raise ValueError("Scratch checkpoint copy failed integrity check")
                engine, identity = load_scratch(local, data, args.scratch_stage)
                elapsed = time.monotonic()
                summaries = {name: score(engine, rows) for name, rows in groups.items()}
                report["models"][f"scratch/{args.scratch_stage}"] = {
                    **identity, "cpu_scoring_seconds": time.monotonic() - elapsed, "dev": summaries}
                del engine  # do not compete for memory with the other models
                json_write(report_dir / "summary.json", report)
    # Interleave architecture by stage. Copy to VM disk before measuring.
    for stage in ("baseline", *STAGES):
        for size in SIZES:
            if (size, stage) not in candidates or time.monotonic() >= deadline:
                continue
            runtime, rec = candidates[(size, stage)]
            args.work.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=args.work) as tmp:
                dest = Path(tmp) / "ort"
                shutil.copytree(runtime, dest)
                hashes = tree_hash(dest)
                if hashes != tree_hash(runtime):
                    raise ValueError("Runtime copy failed integrity check")
                elapsed = time.monotonic()
                summaries = {name: score_runtime(dest, size, rows,
                              report_dir / f"{size}-{stage}-{name}.json", args.threads)
                             for name, rows in groups.items()}
                report["models"][f"{size}/{stage}"] = {
                    "runtime_files": hashes, "bytes": sum(p.stat().st_size for p in dest.rglob("*") if p.is_file()),
                    "gpu_arm_seconds": rec["elapsed_seconds"] if rec else 0,
                    "train_hours": rec["summary"]["hours_actual"] if rec else 0,
                    "cpu_scoring_seconds": time.monotonic() - elapsed, "dev": summaries}
                report["missing"] = [key for key in expected if key not in report["models"]]
                json_write(report_dir / "summary.json", report)
    report["missing"] = [key for key in expected if key not in report["models"]]
    json_write(report_dir / "summary.json", report)
    print(json.dumps(report, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("plan", "train", "evaluate", "compare"), required=True)
    for name in ("data", "tiny-output", "small-output", "work", "upstream", "report-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--scratch-output", type=Path)
    p.add_argument("--scratch-stage", choices=STAGES, default="1h")
    p.add_argument("--scratch-epochs", type=int, default=20)
    p.add_argument("--scratch-batch", type=int, default=16)
    p.add_argument("--sites", choices=("both", "encoder", "decoder"), default="both")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=5000)
    p.add_argument("--budget-minutes", type=int, default=180)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--remeasure", action="store_true")
    args = p.parse_args()
    if not 1 <= args.budget_minutes <= 660 or not 1 <= args.threads <= 16:
        p.error("Invalid resource bounds")
    outputs = [args.tiny_output.resolve(), args.small_output.resolve()]
    if args.scratch_output:
        outputs.append(args.scratch_output.resolve())
    if len(set(outputs)) != len(outputs):
        p.error("Architecture outputs must be distinct")
    if args.mode == "compare":
        compare_dev(args)
    else:
        run_campaign(args)


if __name__ == "__main__":
    main()
