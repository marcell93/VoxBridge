"""Bounded Kaggle training scheduler: two private notebook slots, one writer.

No cloud keys in generated code. A completed slot remains untouched until
the other slot produces a verified successor. Never retry a failed push or
launch on an unknown state. A provider's own quota is always authoritative.
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
from datetime import date, datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

from kaggle_rioplatense_data import STAGES, HEX

MODULES = ("kaggle_rioplatense_worker", "kaggle_rioplatense_data", "rioplatense_scratch",
           "rioplatense_drive", "reassemble_rioplatense_benchmark", "prepare_rioplatense",
           "prepare_asr_finetune", "local_translation_data", "local_streaming_asr",
           "paired_corpus", "bench_speech", "evaluate_rioplatense", "train_rioplatense")
ACTIVE = {"queued", "running", "cancel_requested", "new_script", "pending"}
FAILED = {"error", "failed", "cancelled", "canceled", "cancel_acknowledged"}
SLOTS = ("a", "b")
TIMEOUT_SECONDS = 4 * 3600
SUCCESS = "complete"


def command(*args):
    # Capture provider output; errors may include signed URLs. Never dump
    # raw responses to public Actions logs or retry an ambiguous mutation.
    return subprocess.run(["kaggle", *map(str, args)], text=True, capture_output=True, timeout=300)


def safe_diagnostic(result):
    """Restricted diagnostics: known exception classes/module/CLI flags only."""
    raw = result.stdout + "\n" + result.stderr
    modules = re.findall(r"ModuleNotFoundError: No module named ['\"]([A-Za-z0-9_.]+)['\"]", raw)
    errors = re.findall(r"(?m)^([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)):", raw)
    tags = [tag for tag, pattern in {
        "not-found": r"not found|does not exist|notfound",
        "authentication": r"unauthorized|unauthenticated|invalid token|authoriz",
        "forbidden": r"forbidden|permission denied",
        "phone-verification": r"phone.verif|verify.{0,20}phone",
        "argument-error": r"unrecognized arguments|invalid choice|usage:",
        "empty-inventory": r"no (?:kernels|notebooks|results) found",
        "quota": r"quota|exhausted|rate limit",
    }.items() if re.search(pattern, raw, re.I)]
    print(json.dumps({"exit": result.returncode, "exception_types": errors[-3:],
                      "missing_modules": modules[-3:], "tags": tags,
                      "stdout_lines": len(result.stdout.splitlines()), "stderr_lines": len(result.stderr.splitlines())}))
    message = result.stderr.strip().splitlines()
    if len(message) == 1:
        clean = message[0]
        for key, value in os.environ.items():
            if value and len(value) > 7 and any(word in key.upper() for word in ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")):
                clean = clean.replace(value, "[redacted]")
        clean = re.sub(r"https?://[^\s]+", "[URL]", clean)
        clean = re.sub(r"[A-Za-z0-9_=-]{24,}", "[redacted]", clean)
        print("Kaggle CLI message:", "".join(ch for ch in clean if ch.isprintable())[:300])


def owned_inventory(owner, cli, *, explicit_owner=False, kernel_type=None, observed=None, counts=None):
    """Return a complete verified owned inventory or None; never log handles."""
    if kernel_type not in (None, "notebook", "script"):
        raise ValueError("Unknown Kaggle code type")
    page_size = 100
    seen, tokens = set(), set()
    token = None
    for page in range(1, 21):
        flags = ["--page-token", token] if token else ["-p", page]
        owner_flags = ["--user", owner] if explicit_owner else []
        type_flags = ["--kernel-type", kernel_type] if kernel_type else []
        result = cli("kernels", "list", "--mine", "--csv", "--page-size", page_size, *owner_flags, *type_flags, *flags)
        if result.returncode:
            safe_diagnostic(result)
            return None
        lines = result.stdout.strip().splitlines()
        token = None
        if lines and lines[0].startswith("Next Page Token = "):
            token = lines.pop(0).split(" = ", 1)[1].strip()
            if (not token or len(token) > 4096 or any(c.isspace() for c in token)
                    or token in tokens):
                return None
            tokens.add(token)
        output = "\n".join(lines).strip()
        if (re.fullmatch(r"(?i)no (?:kernels|notebooks|results) (?:were )?found\.?", output)
                or re.fullmatch(r"(?i)not found\.?", output)):
            refs = []
        else:
            rows = list(csv.reader(io.StringIO(output)))
            if not rows or not rows[0] or rows[0][0].strip().lower() != "ref":
                safe_diagnostic(result)
                return None
            refs = [re.sub(r"^https://(?:www\.)?kaggle\.com/code/", "", row[0].strip()).rstrip("/").lower()
                    for row in rows[1:] if row]
        valid = {v for v in refs if re.fullmatch(re.escape(owner.lower()) + r"/[a-z0-9][a-z0-9_-]*", v)}
        if counts is not None:
            counts["valid_owned"] = counts.get("valid_owned",0)+len(valid)
            counts["null_ref"] = counts.get("null_ref",0)+sum(v in ("","none","null") for v in refs)
            counts["other_ref"] = counts.get("other_ref",0)+sum(v not in valid and v not in ("","none","null") and bool(re.fullmatch(r"[a-z0-9_-]+/[a-z0-9_-]+",v)) for v in refs)
            counts["malformed_ref"] = counts.get("malformed_ref",0)+sum(v not in valid and v not in ("","none","null") and not re.fullmatch(r"[a-z0-9_-]+/[a-z0-9_-]+",v) for v in refs)
        if observed is not None:
            observed.update(valid)
        if len(valid) != len(refs) or seen.intersection(refs):
            return None
        seen.update(refs)
        if token:
            continue
        if len(refs) == page_size:
            continue
        return seen
    return None


def typed_owned_inventory(owner, cli):
    """Require both supported Kaggle code-type inventories to be complete.

    A profile list can include an entry without a kernel reference. Do not
    discard it ourselves: ask Kaggle to filter to notebooks and scripts.
    """
    notebooks = owned_inventory(owner, cli, explicit_owner=True, kernel_type="notebook")
    scripts = owned_inventory(owner, cli, explicit_owner=True, kernel_type="script")
    if notebooks is None or scripts is None or notebooks.intersection(scripts):
        return None
    return notebooks | scripts


def absent_from_inventory(ref, cli):
    """Require complete authenticated owned inventory; 403 is not absence.

    Each query uses --mine. If the unfiltered profile is ambiguous, ask for
    owner-filtered code, then independently list all notebook and script
    types. Never skip invalid rows or use a partial inventory; require every
    observed owned handle and a readable notebook in the complete inventory.
    """
    owner = ref.split("/", 1)[0]
    observed = set()
    seen = owned_inventory(owner, cli, observed=observed)
    if seen is None:
        seen = owned_inventory(owner, cli, explicit_owner=True, observed=observed)
    if seen is None:
        seen = typed_owned_inventory(owner, cli)
    if not seen or not observed.issubset(seen) or ref.lower() in seen:
        return False
    for existing in sorted(seen)[:5]:
        check = cli("kernels", "status", existing)
        match = re.search(r'(?i)has status\s*["\']?(?:KernelWorkerStatus\.)?([a-z_]+)', check.stdout)
        if not check.returncode and match and match.group(1).lower() in ACTIVE | FAILED | {SUCCESS}:
            return True
    return False


def status(ref, cli=command):
    result = cli("kernels", "status", ref)
    if result.returncode:
        out = result.stdout + "\n" + result.stderr
        if re.search(r"(?i)(?:\b404\b.{0,80}\bnot found\b|\bnot found\b.{0,80}\b404\b)", out):
            return "missing"
        if not re.search(r"(?i)\b401\b|unauthenticated|invalid token", out) and absent_from_inventory(ref, cli):
            return "missing"
        # Log classifications only, never response bodies or signed URLs.
        safe_diagnostic(result)
        codes = sorted(set(re.findall(r"\b(?:400|401|403|404|409|429|500|502|503)\b", out)))
        raise RuntimeError(f"Kaggle status request failed (HTTP classifications: {codes}); inspect the account before retrying")
    match = re.search(r'(?i)has status\s*["\']?(?:KernelWorkerStatus\.)?([a-z_]+)', result.stdout)
    if not match:
        raise RuntimeError("Unrecognized Kaggle notebook status; no launch")
    value = match.group(1).lower()
    if value not in ACTIVE | FAILED | {SUCCESS}:
        raise RuntimeError(f"Unknown Kaggle notebook state: {value}")
    return value


def validate(rec, campaign, slot):
    assert isinstance(rec, dict)
    if (rec.get("schema") != 1 or rec.get("campaign") != campaign or rec.get("slot") != slot
            or rec.get("not_a_deployment_approval") is not True or
            not all(HEX.fullmatch(rec[k]) for k in ("checkpoint_sha256", "data_sha256", "dev_sha256"))
            or not re.fullmatch(r"[0-9a-f]{40}", rec["commit"]) or
            not isinstance(rec["epoch"], int) or not 1 <= rec["epoch"] <= 200
            or not 1 <= rec["best_epoch"] <= rec["epoch"]):
        raise ValueError("Invalid checkpoint handoff receipt")
    date.fromisoformat(rec["date"])
    parent = rec["parent_sha256"]
    if parent is not None and not HEX.fullmatch(parent):
        raise ValueError("Invalid checkpoint parent")
    dev = rec["dev"]
    if dev["errors"] != 0 or dev["n"] <= 0 or dev["reference_words"] <= 0 or not math.isfinite(dev["wer_pct"]):
        raise ValueError("Invalid dev metrics")
    history = rec["progress"]
    if (not history or len(history) > 200 or history[-1] !=
        {"epoch": rec["epoch"], "date": rec["date"], "wer_pct": dev["wer_pct"]}
        or any(a["epoch"] >= b["epoch"] or a["date"] >= b["date"] for a,b in zip(history, history[1:]))):
        raise ValueError("Nonmonotonic campaign history")
    return rec


def choose(states, receipts, today, *, allow_initialize, max_epochs):
    """A failed/unknown run stops the campaign; never discard last good weights."""
    if any(s in ACTIVE for s in states.values()):
        return None, "already-running"
    if any(s in FAILED for s in states.values()):
        return None, "provider-error-paused"
    if not receipts:
        if all(v == "missing" for v in states.values()) and allow_initialize:
            return ("a", None), "initial"
        return None, "needs-explicit-initialization"
    order = sorted(receipts, key=lambda s: receipts[s]["epoch"])
    latest_slot = order[-1]
    latest = receipts[latest_slot]
    if len(order) == 2:
        older = receipts[order[0]]
        if (older["checkpoint_sha256"] != latest["parent_sha256"] or
                latest["progress"][:-1] != older["progress"] or
                older["data_sha256"] != latest["data_sha256"] or older["dev_sha256"] != latest["dev_sha256"]):
            raise ValueError("Disconnected checkpoint chain; no launch")
    if date.fromisoformat(latest["date"]) >= today:
        return None, "daily-limit"
    if latest["epoch"] >= max_epochs:
        return None, "epoch-target-reached"
    # This dev-only stop triggers after three sessions with no meaningful
    # WER improvement; a human can select new data/a new campaign.
    progress = latest["progress"]
    if len(progress) >= 4:
        best_before = min(r["wer_pct"] for r in progress[:-3])
        if min(r["wer_pct"] for r in progress[-3:]) >= best_before - 0.1:
            return None, "dev-plateau"
    return ("b" if latest_slot == "a" else "a", latest), "resume"


def load_receipt(ref, campaign, slot, cli=command):
    with tempfile.TemporaryDirectory() as tmp:
        result = cli("kernels", "output", ref, "-p", tmp, "--file-pattern", r"^handoff\.json$")
        path = Path(tmp) / "handoff.json"
        if result.returncode or not path.is_file() or path.stat().st_size > 512*1024:
            raise RuntimeError("Completed Kaggle output unavailable; wait, do not launch")
        return validate(json.loads(path.read_text()), campaign, slot)


def build_kernel(root, config, owner, dataset, prior_ref):
    """Only known source files embedded. Offline kernel; no repository credentials."""
    root.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).parent
    embedded = {name+".py": base64.b64encode((source/(name+".py")).read_bytes()).decode() for name in MODULES}
    # Kaggle CLI sends one Python file. Unpack the small allowlisted source
    # bundle to temporary storage, not to notebook output.
    code = ("import base64, json, sys, tempfile\nfrom pathlib import Path\n"
            f"FILES = {embedded!r}\nCONFIG = {config!r}\n"
            "with tempfile.TemporaryDirectory(prefix='voxbridge-code-') as d:\n"
            "    for name, payload in FILES.items():\n"
            "        (Path(d)/name).write_bytes(base64.b64decode(payload))\n"
            "    sys.path.insert(0, d)\n"
            "    from kaggle_rioplatense_worker import run\n"
            "    run(CONFIG)\n")
    (root / "kernel.py").write_text(code)
    campaign = config["campaign"]
    slug = f"voxbridge-scratch-{campaign}-{config['slot']}"
    metadata = {"id": f"{owner}/{slug}", "title": slug.replace("-", " "),
                "code_file": "kernel.py", "language": "python", "kernel_type": "script",
                "is_private": "true", "enable_gpu": "true", "enable_internet": "false",
                "dataset_sources": [dataset], "competition_sources": [],
                "kernel_sources": [prior_ref] if prior_ref else [], "model_sources": []}
    (root / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    return metadata


def dispatch(owner, stage, commit, max_epochs, *, initialize=False, dry_run=False, cli=command, today=None):
    if (not re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,63}", owner) or stage not in STAGES or
            not re.fullmatch(r"[0-9a-f]{40}", commit) or not 1 <= max_epochs <= 200):
        raise ValueError("Invalid Kaggle scheduling configuration")
    campaign = "rioplatense-" + stage
    refs = {slot: f"{owner}/voxbridge-scratch-{campaign}-{slot}" for slot in SLOTS}
    today = today or datetime.now(timezone.utc).date()
    states = {slot: status(refs[slot], cli) for slot in SLOTS}
    if any(s in ACTIVE | FAILED for s in states.values()):
        choice, reason = choose(states, {}, today, allow_initialize=initialize, max_epochs=max_epochs)
    else:
        receipts = {slot: load_receipt(refs[slot], campaign, slot, cli) for slot in SLOTS if states[slot] == SUCCESS}
        choice, reason = choose(states, receipts, today, allow_initialize=initialize, max_epochs=max_epochs)
    print(json.dumps({"slot_states": states, "decision": reason, "dry_run": dry_run}))
    if not choice:
        return reason
    slot, previous = choice
    config = {"campaign": campaign, "stage": stage, "slot": slot, "commit": commit,
              "date": today.isoformat(), "previous": previous, "budget_minutes": 180,
              "max_epochs": max_epochs, "batch": 16, "hidden": 128}
    dataset = f"{owner}/voxbridge-rioplatense-{stage}"
    if dry_run:
        return "dry-run"
    with tempfile.TemporaryDirectory() as tmp:
        kernel = Path(tmp) / "kernel"
        build_kernel(kernel, config, owner, dataset, refs[previous["slot"]] if previous else None)
        result = cli("kernels", "push", "-p", kernel, "--timeout", TIMEOUT_SECONDS, "--accelerator", "NvidiaTeslaT4")
        if result.returncode:
            safe_diagnostic(result)
            raise RuntimeError("Kaggle launch failed or was ambiguous; verify status before another attempt")
    print(f"Submitted a single private GPU run: {refs[slot]}")
    return "submitted"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--owner", required=True)
    p.add_argument("--stage", choices=STAGES, default="1h")
    p.add_argument("--commit", required=True)
    p.add_argument("--max-epochs", type=int, default=60)
    p.add_argument("--initialize", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not os.environ.get("KAGGLE_API_TOKEN"):
        print("Kaggle token absent; no external request")
        return
    dispatch(a.owner, a.stage, a.commit, a.max_epochs, initialize=a.initialize, dry_run=a.dry_run)


if __name__ == "__main__":
    main()

