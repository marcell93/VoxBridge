"""Offline Kaggle scratch worker. Only model/checkpoint and aggregate reports leave the VM."""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from kaggle_rioplatense_data import restore_input
from rioplatense_scratch import file_hash


def run(config, input_root=Path("/kaggle/input"), output=Path("/kaggle/working"), *, device="cuda"):
    started = time.monotonic()
    stage = config["stage"]
    previous = config["previous"]
    with tempfile.TemporaryDirectory(prefix="voxbridge-") as tmp:
        root = Path(tmp)
        data = root / "data"
        identity = restore_input(input_root, data, stage)
        work = root / "checkpoint"
        work.mkdir()
        checkpoint = work / "training.pt"
        if previous:
            matches = list(input_root.rglob("handoff.json"))
            if len(matches) != 1 or json.loads(matches[0].read_text()) != previous:
                raise ValueError("Previous Kaggle output identity mismatch")
            source = matches[0].parent / "training.pt"
            if file_hash(source) != previous["checkpoint_sha256"] or identity["archive_sha256"] != previous["data_sha256"]:
                raise ValueError("Previous checkpoint or corpus differs")
            shutil.copy2(source, checkpoint)
        else:
            # Never silently restart if a connector unexpectedly mounted a previous output.
            if list(input_root.rglob("handoff.json")):
                raise ValueError("Unexpected previous output")
        # Budget is soft at epoch boundaries; the platform timeout reserves
        # room for extraction, CPU evaluation and committing the outputs.
        trainer = Path(__file__).with_name("rioplatense_scratch.py")
        elapsed = (time.monotonic() - started) / 60
        minutes = max(1, int(config["budget_minutes"] - elapsed))
        common = [sys.executable, str(trainer), "--data", str(data), "--output", str(work),
                  "--stage", stage, "--batch", str(config["batch"]), "--hidden", str(config["hidden"])]
        subprocess.run(common + ["--mode", "train", "--epochs", str(config["max_epochs"]),
                                 "--budget-minutes", str(minutes), "--device", device], check=True)
        summary = json.loads((work / "training-summary.json").read_text())
        if summary["checkpoint_sha256"] != file_hash(checkpoint) or summary["epoch"] <= (previous["epoch"] if previous else 0):
            raise ValueError("No verified training progress")
        subprocess.run(common + ["--mode", "evaluate", "--device", "cpu"], check=True)
        scores = list(work.glob("dev-*.json"))
        if len(scores) != 1:
            raise ValueError("Expected a single dev report")
        score = json.loads(scores[0].read_text())
        dev = score["dev"]["common-voice-dev"]
        if dev["errors"] or not dev["n"] or score["identity"]["checkpoint_sha256"] != summary["checkpoint_sha256"]:
            raise ValueError("Dev replay or checkpoint verification failed")
        if previous and (identity["dev_sha256"] != previous["dev_sha256"] or
                         dev["n"] != previous["dev"]["n"] or dev["reference_words"] != previous["dev"]["reference_words"]):
            raise ValueError("Dev identity changed")
        history = (previous["progress"] if previous else []) + [
            {"epoch": summary["epoch"], "wer_pct": dev["wer_pct"], "date": config["date"]}]
        rec = {"schema": 1, "campaign": config["campaign"], "slot": config["slot"], "stage": stage,
               "commit": config["commit"], "date": config["date"], "epoch": summary["epoch"],
               "best_epoch": summary["best_epoch"], "checkpoint_sha256": summary["checkpoint_sha256"],
               "parent_sha256": previous["checkpoint_sha256"] if previous else None,
               "data_sha256": identity["archive_sha256"], "dev_sha256": identity["dev_sha256"],
               "dev": dev, "progress": history, "train_epoch_seconds": summary["train_epoch_seconds"],
               "elapsed_seconds": time.monotonic() - started, "not_a_deployment_approval": True}
        output.mkdir(parents=True, exist_ok=True)
        # The provider commits the working directory at successful completion.
        # Do not leave raw recordings, manifests, credentials or test clips there.
        for key, src in (("training.pt", checkpoint), ("training-summary.json", work / "training-summary.json"),
                         ("dev.json", scores[0])):
            shutil.copy2(src, output / key)
        (output / "handoff.json").write_text(json.dumps(rec, allow_nan=False))
        print(json.dumps({"epoch": rec["epoch"], "wer_pct": dev["wer_pct"],
                          "elapsed_seconds": rec["elapsed_seconds"], "research_only": True}))
        return rec
