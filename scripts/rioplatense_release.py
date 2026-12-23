#!/usr/bin/env python3
"""Explicit, one-candidate holdout evaluation and numbered release proposal.

Never upload or activate weights. Freeze the candidate before test access.
A proposal is not a release: requires Windows/call verification and approval.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import shutil
import tempfile

from evaluate_rioplatense import configure_cpu, cv_clips, json_write, score_runtime
from local_streaming_asr import load_pcm, tree_hash
from paired_corpus import select
from rioplatense_drive import sha
from rioplatense_free import comparison
from train_rioplatense import read_jsonl, stage_fingerprint


def propose_version(current_version, size, candidate_files, checks):
    if type(current_version) is not int or current_version < 0 or size not in ("small","tiny"):
        raise ValueError("Invalid incumbent version/size")
    required = {"dev", "cv-test", "matched-es", "matched-es-paced"}
    if not required.issubset(checks) or not candidate_files:
        raise ValueError("Missing independent accuracy/latency evidence")
    if not all(v.get("eligible_for_further_testing") is True for v in checks.values()):
        return None
    return {"version":current_version+1,"size":size,"runtime_files":candidate_files,
            "status":"proposal-only","previous_version":current_version,
            "requires_windows_end_to_end_validation":True,
            "automatic_push":False}


def finalize(args):
    configure_cpu(args.threads)
    report = json.loads((args.data/"data-report.json").read_text())
    pair = json.loads(args.dev_pair.read_text())
    if (pair.get("policy") != 3 or pair.get("incumbent_version") is None or
            pair["dev_sha256"] != report["splits"]["dev"]["sha256"] or
            pair["result"].get("eligible_for_further_testing") is not True):
        raise ValueError("Candidate must first pass the matched dev screen")
    stage = pair["stage"]
    if stage not in report["stages"]:
        raise ValueError("Unknown trained stage")
    arm = args.experiment/stage
    receipt = json.loads((arm/"complete.json").read_text())
    if (receipt["settings"]["stage_sha256"] != report["stages"][stage]["sha256"] or
            receipt["checkpoint_files"] != pair["checkpoint_files"] or
            tree_hash(arm/"adapted") != receipt["checkpoint_files"]):
        raise ValueError("Candidate checkpoint mismatch")
    if report.get("continual") and (
            pair.get("continual_dev_sha256") != report["continual"]["dev"]["sha256"] or
            pair["result"].get("continual_dev",{}).get("eligible_for_further_testing") is not True):
        raise ValueError("Independent conversation dev screen required")
    current = pair["incumbent_version"]
    if current:
        if not args.incumbent:
            raise ValueError("Current approved model required")
        registry = json.loads((args.incumbent/"manifest.json").read_text())
        if (registry.get("status") != "approved" or registry.get("windows_end_to_end_validated") is not True
                or registry["version"] != current or registry["size"] != args.size):
            raise ValueError("Incumbent version mismatch")
        incumbent = args.incumbent/"ort"
        if tree_hash(incumbent) != registry["runtime_files"]:
            raise ValueError("Incumbent bytes changed")
    else:
        if args.incumbent:
            raise ValueError("A v0 dev screen must use the original baseline")
        incumbent = args.experiment/"exports/baseline/ort"
    candidate = args.experiment/"exports"/stage/"ort"
    base_files, cand_files = tree_hash(incumbent), tree_hash(candidate)
    if base_files != pair["baseline_runtime_files"] or cand_files != pair["candidate_runtime_files"]:
        raise ValueError("Runtime bytes changed after dev evaluation")
    if base_files == cand_files:
        raise ValueError("Candidate must differ from incumbent")
    state = args.experiment/"release-evaluation"
    state.mkdir(exist_ok=True)
    frozen = {"candidate":stage,"incumbent_version":current,"dev_pair_sha256":sha(args.dev_pair),
              "dev_sha256":report["splits"]["dev"]["sha256"],"test_sha256":report["splits"]["test"]["sha256"],
              "continual_test_sha256":report.get("continual",{}).get("test",{}).get("sha256"),
              "reserved_manifest_sha256":report["benchmark_manifest_sha256"],
              "incumbent_files":base_files,"candidate_files":cand_files,"size":args.size,
              "threads":args.threads}
    lock = state/"frozen.json"
    if lock.exists() and json.loads(lock.read_text()) != frozen:
        raise ValueError("A different candidate was already frozen for this experiment; use fresh, independent holdout data")
    if (state/"decision.json").exists():
        print("Release experiment already decided. Do not retune against the same test.")
        return
    if not lock.exists():
        # Atomic freeze before reading held-out samples.
        json_write(lock,frozen)
    bench = args.benchmark/"manifest.json"
    if sha(bench) != report["benchmark_manifest_sha256"]:
        raise ValueError("Reserved corpus changed")
    def checked_clips(name, fp, origin):
        manifest = args.data/"manifests"/(name+".jsonl")
        if stage_fingerprint(read_jsonl(manifest)) != fp:
            raise ValueError("Held-out manifest changed")
        return [(dict(row,origin=origin),pcm) for row,pcm in cv_clips(manifest)]
    cv = checked_clips("test",frozen["test_sha256"],"CommonVoice-Rioplatense-test")
    matched = [(row,load_pcm(args.benchmark,row)) for row in
               select(json.loads(bench.read_text()),fluid_pair=True) if row["source"]=="es"]
    if len(cv)<100 or len(matched)!=100:
        raise ValueError("Independent test size insufficient")
    # Each test set compared in one fresh process; do not reuse cached
    # timings across Colab machines. Interrupted runs get separate session.
    import uuid
    session = state/("session-"+uuid.uuid4().hex)
    session.mkdir()
    sets = [("cv-test",cv,False),("matched-es",matched,False),("matched-es-paced",matched[:30],True)]
    if frozen["continual_test_sha256"]:
        ext = checked_clips("continual-test",frozen["continual_test_sha256"],"authorized-conversation-test")
        if len(ext)<30:
            raise ValueError("Independent conversation test insufficient")
        sets.append(("continual-test",ext,False))
    checks = {"dev":pair["result"]}
    with tempfile.TemporaryDirectory(prefix="voxbridge-release-") as tmp:
        tmp=Path(tmp)
        for name,src,ids in (("incumbent",incumbent,base_files),("candidate",candidate,cand_files)):
            shutil.copytree(src,tmp/name)
            if tree_hash(tmp/name)!=ids:
                raise ValueError("Local runtime copy differs")
        for tag,clips,paced in sets:
            paths=[]
            for role in ("incumbent","candidate"):
                dest=session/f"{tag}-{role}.json"
                score_runtime(tmp/role,args.size,clips,dest,args.threads,paced=paced)
                paths.append(json.loads(dest.read_text()))
            checks[tag]=comparison(*paths)
            print(json.dumps({"set":tag,"result":checks[tag]},indent=2),flush=True)
    proposal=propose_version(current,args.size,cand_files,checks)
    decision={"frozen":frozen,"checks":checks,"proposal":proposal,
              "machine":platform.system(),"not_a_deployment_approval":True}
    json_write(state/"decision.json",decision)
    if proposal:
        json_write(state/"candidate-proposal.json",proposal)
        print("Candidate proposal ready; validate on Windows and approve before publishing.")
    else:
        print("Candidate rejected; keep current version, no push.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment",type=Path,required=True)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--benchmark",type=Path,required=True)
    p.add_argument("--dev-pair",type=Path,required=True)
    p.add_argument("--size",choices=("tiny","small"),default="small")
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--incumbent",type=Path)
    p.add_argument("--confirm-finalize",action="store_true",required=True,
                   help="Seal this one candidate; no iterative tuning on held-out data")
    a=p.parse_args()
    if not 1<=a.threads<=16:
        p.error("Invalid CPU thread count")
    finalize(a)
