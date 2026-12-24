"""Bounded CPU quality campaign with immutable private optimizer checkpoints.

No test set, paid API, model artifacts or raw transcripts in logs. Every
completed block is evaluated on the same dev set and verified in private Drive.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time

from colab_remote_training import storage, CAMPAIGN, COMMIT
from colab_runtime_smoke import Refused
from colab_remote_worker import make_zip
from colab_transfer import digest
from kaggle_rioplatense_data import safe_extract, restore_input, STAGES
import rioplatense_federated as fed
import rioplatense_quality as q
import rioplatense_quality_v3 as q3
from rioplatense_scratch import score, verified_rows
from evaluate_rioplatense import cv_clips, configure_cpu

CHECKPOINT_LIMIT=16*1024**2
BLOCK=4
MAX_EPOCHS=200


def checkpoint_name(campaign,epoch,kind="quality"):
    if not CAMPAIGN.fullmatch(campaign) or not 0<=epoch<=MAX_EPOCHS or kind not in ("quality","quality-attempt"):
        raise ValueError("Invalid quality checkpoint identity")
    return f"{kind}-{campaign}-{epoch:03}.zip"


def recipe_for(args):
    return q3 if getattr(args,"recipe",q.RECIPE)==q3.RECIPE else q


def recipe_module(recipe):
    if recipe == q3.RECIPE:
        return q3
    if recipe == q.RECIPE:
        return q
    raise ValueError(f"Unknown quality recipe: {recipe}")


def federated_pilot_dev(rec):
    if not rec.get("history"):
        raise ValueError("Quality receipt has no dev history")
    return rec["history"][-1]["dev"]


def federated_pilot_failures(rec, *, epoch, campaign, recipe, identity, checkpoint_sha256):
    """Identity + research gates required before non-legacy federated rounds."""
    mod = recipe_module(recipe)
    settings = rec["settings"]
    failures = []
    if rec.get("not_a_deployment_approval") is not True:
        failures.append("not_a_deployment_approval missing")
    if rec.get("epoch") != epoch:
        failures.append(f"receipt epoch {rec.get('epoch')} != required {epoch}")
    if settings.get("campaign") != campaign:
        failures.append(f"campaign {settings.get('campaign')!r} != {campaign!r}")
    if settings.get("recipe") != recipe:
        failures.append(f"recipe {settings.get('recipe')!r} != {recipe!r}")
    expected_recipe = digest(Path(mod.__file__))
    if settings.get("recipe_sha256") != expected_recipe:
        failures.append("recipe_sha256 mismatch")
    if settings.get("stage") != identity["stage"]:
        failures.append("stage mismatch")
    if settings.get("dev_sha256") != identity["dev_sha256"]:
        failures.append("dev_sha256 mismatch")
    if settings.get("stage_sha256") != identity["stage_sha256"]:
        failures.append("stage_sha256 mismatch")
    if rec.get("checkpoint_sha256") != checkpoint_sha256:
        failures.append("checkpoint_sha256 mismatch")
    if not rec.get("history") or rec["history"][-1].get("epoch") != epoch:
        failures.append("history tail epoch mismatch")
    dev = federated_pilot_dev(rec)
    if not mod.metrics_valid(dev):
        failures.append("invalid dev metrics")
    elif not mod.research_eligible(dev) or dev["wer_pct"] > 95.0:
        failures.append(
            f"WER {dev['wer_pct']:.2f}% (need <=95) and coverage "
            f"{dev['nonempty']}/{dev['n']} (need >=95% nonempty)"
        )
    return failures


def pilot_federated_gate(store, campaign, epoch, recipe, stage=None):
    name = checkpoint_name(campaign, epoch)
    if not store.find(name):
        return {"epoch": epoch, "present": False, "passes_federated_gate": False}
    with tempfile.TemporaryDirectory(prefix="voxbridge-pilot-gate-") as tmp:
        root = Path(tmp)
        archive = root / "pilot.zip"
        store.get(name, archive)
        folder = root / "pilot"
        safe_extract(archive, folder, limit=CHECKPOINT_LIMIT)
        if {p.name for p in folder.iterdir()} != {"summary.json", "training.pt"}:
            return {"epoch": epoch, "present": True, "passes_federated_gate": False,
                    "reason": "unexpected checkpoint contents"}
        rec = json.loads((folder / "summary.json").read_text())
        settings = rec["settings"]
        if settings.get("campaign") != campaign or settings.get("recipe") != recipe:
            return {"epoch": epoch, "present": True, "passes_federated_gate": False,
                    "failures": ["checkpoint campaign/recipe does not match plan"]}
        if stage is not None and settings.get("stage") != stage:
            return {"epoch": epoch, "present": True, "passes_federated_gate": False,
                    "failures": [f"checkpoint stage {settings.get('stage')!r} != {stage!r}"]}
        identity = {"stage": settings["stage"], "dev_sha256": settings["dev_sha256"],
                    "stage_sha256": settings["stage_sha256"]}
        failures = federated_pilot_failures(
            rec, epoch=epoch, campaign=campaign, recipe=recipe, identity=identity,
            checkpoint_sha256=digest(folder / "training.pt"))
        dev = federated_pilot_dev(rec)
        mod = recipe_module(recipe)
        return {"epoch": epoch, "present": True, "wer_pct": dev.get("wer_pct"),
                "nonempty": dev.get("nonempty"), "n": dev.get("n"),
                "research_eligible": mod.research_eligible(dev) if mod.metrics_valid(dev) else False,
                "passes_federated_gate": not failures,
                "failures": failures}


def settings(args,identity):
    q=recipe_for(args)
    # Source revision is recorded in receipts, not the optimizer identity:
    # recipe and exact code hash must stay unchanged for a resume.
    return {"recipe":q.RECIPE,"recipe_sha256":digest(Path(q.__file__)),
            "acoustic_code_sha256":digest(Path(q.__file__).with_name("rioplatense_scratch.py")),
            "stage":args.stage,"stage_sha256":identity["stage_sha256"],
            "dev_sha256":identity["dev_sha256"],"campaign":args.campaign,
            "hidden":fed.HIDDEN,"batch":fed.BATCH,"lr":q.LR}


def campaign_stop_reason(args,history):
    reason=recipe_for(args).stop_reason(history,args.target_epochs)
    # The explicit controlled comparison keeps training despite a plateau.
    # It still stops on the accuracy target, resource limits or invalid scores.
    if reason=="dev-plateau-review" and getattr(args,"fixed_horizon",False):
        return None
    return reason


def verify_reference_dev(store,root,args,config):
    reference=getattr(args,"compare_dev_campaign",None)
    if not reference:
        return
    archive=root/"dev-reference.zip"
    store.get(checkpoint_name(reference,args.compare_dev_epoch),archive)
    folder=root/"dev-reference"
    safe_extract(archive,folder,limit=CHECKPOINT_LIMIT)
    if {p.name for p in folder.iterdir()}!={"summary.json","training.pt"}:
        raise ValueError("Unexpected reference contents")
    receipt=json.loads((folder/"summary.json").read_text())
    reference_config=receipt["settings"]
    if (receipt["epoch"]!=args.compare_dev_epoch or reference_config["campaign"]!=reference
        or receipt["not_a_deployment_approval"] is not True
        or receipt["checkpoint_sha256"]!=digest(folder/"training.pt")
        or any(reference_config[key]!=config[key] for key in
               ("dev_sha256","recipe","recipe_sha256","acoustic_code_sha256","hidden","batch","lr"))):
        raise ValueError("Comparison reference identity mismatch")


def public_metrics(args,history,counts,started,train_seconds,reason):
    # Explicit aggregate whitelist. Never export settings, checkpoint paths,
    # fingerprints, clips, transcripts, weights or authentication data.
    blocks=[]
    q=recipe_for(args)
    for row in history:
        if row["epoch"]<=args.start_epoch:
            continue
        m=row["dev"]
        blocks.append({"epoch":row["epoch"],"wer_pct":m["wer_pct"],
            "nonempty":m["nonempty"],"n":m["n"],
            "p95_compute_ms":m["compute_ms"]["p95_ms"],
            "critical_lexical_mismatches":m["critical_lexical_mismatches"],
            "final_within_700ms":m["final_within_700ms"],
            "training_seconds":round(row["training_seconds"],3),
            "research_eligible":q.research_eligible(m)})
    return {"schema":1,"stage":args.stage,"start_epoch":args.start_epoch,
            "target_epochs":args.target_epochs,"train_clips":counts["clips"],
            "audio_hours":counts["audio_hours"],"blocks":blocks,
            "train_seconds":round(train_seconds,3),"wall_seconds":round(time.monotonic()-started,3),
            "reason":reason,"private_readback":True,"not_a_deployment_approval":True}


def write_public_metrics(args,history,counts,started,train_seconds,reason):
    path=getattr(args,"metrics_output",None)
    if path is not None:
        temp=path.with_suffix(".tmp")
        temp.write_text(json.dumps(public_metrics(args,history,counts,started,train_seconds,reason),
                                    sort_keys=True,allow_nan=False))
        temp.replace(path)


def load_previous(store,root,args,model,opt,config):
    q=recipe_for(args)
    if args.start_epoch==0:
        return [],[],None
    archive=root/"previous.zip"
    store.get(checkpoint_name(args.campaign,args.start_epoch),archive)
    safe_extract(archive,root/"previous",limit=CHECKPOINT_LIMIT)
    if {p.name for p in (root/"previous").iterdir()}!={"training.pt","summary.json"}:
        raise ValueError("Unexpected quality checkpoint contents")
    receipt=json.loads((root/"previous/summary.json").read_text())
    if (receipt["settings"]!=config or receipt["epoch"]!=args.start_epoch
        or receipt["checkpoint_sha256"]!=digest(root/"previous/training.pt")
        or receipt["not_a_deployment_approval"] is not True):
        raise ValueError("Quality checkpoint receipt mismatch")
    state=q.load_state(root/"previous/training.pt",model,opt,config)
    if state["epoch"]!=args.start_epoch or state["history"]!=receipt["history"]:
        raise ValueError("Checkpoint progress mismatch")
    if any(not q.metrics_valid(row["dev"]) for row in state["history"]):
        raise ValueError("Invalid dev history")
    if campaign_stop_reason(args,state["history"]):
        raise Refused("Prior quality research stopping condition reached")
    return state["losses"],state["history"],state["best"]


def persist(store,root,args,model,opt,config,epoch,losses,history,best):
    q=recipe_for(args)
    folder=root/f"checkpoint-{epoch}"
    folder.mkdir()
    q.save_state(folder/"training.pt",model,opt,config,epoch,losses,history,best)
    rec={"settings":config,"commit":args.commit,"epoch":epoch,"history":history,
         "checkpoint_sha256":digest(folder/"training.pt"),
         "best_epoch":best["epoch"] if best else None,"not_a_deployment_approval":True}
    (folder/"summary.json").write_text(json.dumps(rec,sort_keys=True,allow_nan=False))
    archive=root/f"epoch-{epoch}.zip"
    make_zip(folder,archive)
    if archive.stat().st_size>CHECKPOINT_LIMIT:
        raise ValueError("Oversized quality checkpoint")
    store.put(checkpoint_name(args.campaign,epoch),archive)
    return rec


def run(store,args,root):
    import torch
    q=recipe_for(args)
    if os.environ.get("COLAB_FREE_CONFIRMED")!="true" or os.environ.get("COLAB_REAL_TRAINING_CONFIRMED")!="true":
        raise Refused("Explicit free-only research confirmations required")
    if (not COMMIT.fullmatch(args.commit) or not 0<=args.start_epoch<args.target_epochs<=MAX_EPOCHS
        or not 1<=args.block_epochs<=16 or not 5<=args.budget_minutes<=90):
        raise ValueError("Invalid quality resource bounds")
    if not store.find("storage-proof-v1.zip"):
        raise Refused("Private storage proof missing")
    attempt=checkpoint_name(args.campaign,args.start_epoch,"quality-attempt")
    if store.find(attempt):
        raise Refused("Existing attempt from this checkpoint; inspect saved progress, no automatic retry")
    # Prevent branching over existing checkpoints, even when a previous job
    # was interrupted after saving an intermediate block.
    boundaries=range(args.start_epoch+1,min(args.target_epochs,args.start_epoch+args.block_epochs)+1)
    if any(store.find(checkpoint_name(args.campaign,e)) for e in boundaries):
        raise Refused("A successor already exists; resume the verified successor explicitly")
    store.get(f"input-{args.stage}.zip",root/"input.zip")
    safe_extract(root/"input.zip",root/"input")
    identity=restore_input(root/"input",root/"data",args.stage)
    verified_rows(root/"data",args.stage)
    config=settings(args,identity)
    verify_reference_dev(store,root,args,config)
    configure_cpu(fed.THREADS)
    torch.set_num_threads(fed.THREADS)
    model=fed.model_for(fed.initial(q.RECIPE))
    opt=torch.optim.AdamW(model.parameters(),lr=q.LR)
    losses,history,best=load_previous(store,root,args,model,opt,config)
    examples,counts=q.prepare_features(root/"data"/"manifests"/f"train-{args.stage}.jsonl")
    clips=list(cv_clips(root/"data"/"manifests/dev.jsonl"))
    if not clips:
        raise ValueError("Empty dev set")
    folder=root/"attempt"
    folder.mkdir()
    (folder/"config.json").write_text(json.dumps({"settings":config,"start":args.start_epoch,
       "target":args.target_epochs,"commit":args.commit,"budget_minutes":args.budget_minutes,
       "fixed_horizon":getattr(args,"fixed_horizon",False)}))
    make_zip(folder,root/"attempt.zip")
    store.put(attempt,root/"attempt.zip")
    # Measure budget from actual training start; setup/evaluation/transfer
    # counted separately, no claim of continuous compute.
    started=time.monotonic()
    deadline=started+args.budget_minutes*60
    epoch=args.start_epoch
    last_saved=epoch
    train_seconds=0.
    reason=None
    while epoch<args.target_epochs:
        if time.monotonic()>=deadline:
            break
        step=time.monotonic()
        value=q.train_epoch(model,opt,examples,fed.BATCH,epoch+1,deadline=deadline)
        train_seconds+=time.monotonic()-step
        if value is None:
            # Do not emit weights from a partial epoch. Restore last completed
            # local snapshot (or last durable checkpoint if no epoch finished).
            break
        epoch+=1
        losses.append(value)
        # Atomic local checkpoint every epoch; durable private block snapshots.
        q.save_state(root/"local.pt",model,opt,config,epoch,losses,history,best)
        if epoch%args.block_epochs==0 or epoch==args.target_epochs or time.monotonic()>=deadline:
            metrics=score(q.QualityEngine(model),clips)
            if not q.metrics_valid(metrics):
                raise ValueError("Invalid quality dev score")
            history.append({"epoch":epoch,"dev":metrics,"training_seconds":train_seconds,
                            "loss":value})
            if best is None or q.better(metrics,best["dev"]):
                if q.research_eligible(metrics):
                    best={"epoch":epoch,"dev":metrics,"weights":{
                        k:v.detach().cpu().clone() for k,v in model.state_dict().items()}}
            persist(store,root,args,model,opt,config,epoch,losses,history,best)
            last_saved=epoch
            print("VOXBRIDGE_QUALITY_BLOCK:"+json.dumps({"epoch":epoch,"dev":metrics,
                    "train_seconds_session":train_seconds,"private_readback":True,
                    "research_eligible":q.research_eligible(metrics)},allow_nan=False),flush=True)
            reason=campaign_stop_reason(args,history)
            write_public_metrics(args,history,counts,started,train_seconds,reason or "in-progress")
            if reason:
                break
    if epoch>last_saved:
        # Discard any partial next epoch before evaluating the completed weights.
        state=q.load_state(root/"local.pt",model,opt,config)
        assert state["epoch"]==epoch
        metrics=score(q.QualityEngine(model),clips)
        if not q.metrics_valid(metrics):
            raise ValueError("Invalid final quality dev score")
        history.append({"epoch":epoch,"dev":metrics,"training_seconds":train_seconds,"loss":losses[-1]})
        if q.research_eligible(metrics) and (best is None or q.better(metrics,best["dev"])):
            best={"epoch":epoch,"dev":metrics,"weights":{k:v.detach().cpu().clone() for k,v in model.state_dict().items()}}
        persist(store,root,args,model,opt,config,epoch,losses,history,best)
        last_saved=epoch
        reason=campaign_stop_reason(args,history)
    if last_saved==args.start_epoch:
        raise Refused("No complete epoch saved; inspect before further execution")
    write_public_metrics(args,history,counts,started,train_seconds,reason or "session-budget")
    return {"recipe":q.RECIPE,"stage":args.stage,"start_epoch":args.start_epoch,
            "completed_epochs":last_saved,"train_counts":counts,"train_seconds":train_seconds,
            "wall_seconds":time.monotonic()-started,"dev":history[-1]["dev"],
            "best_epoch":best["epoch"] if best else None,"best_dev":best["dev"] if best else None,
            "reason":reason or "session-budget","private_readback":True,
            "not_a_deployment_approval":True}


def choose_latest(store,campaign,target):
    if not 1<=target<=MAX_EPOCHS:
        raise ValueError("Invalid auto-resume target")
    for epoch in range(target,0,-1):
        if store.find(checkpoint_name(campaign,epoch)):
            return epoch
    return 0


def available_plan(store,args):
    latest=choose_latest(store,args.campaign,args.target_epochs)
    available={s:bool(store.find(f"input-{s}.zip")) for s in STAGES}
    pilot_epoch=min(16,args.target_epochs)
    pilot=pilot_federated_gate(store,args.campaign,pilot_epoch,args.recipe,args.stage)
    return {"stage":args.stage,"recipe":args.recipe,"campaign":args.campaign,
            "input_available":available[args.stage],"available_stages":available,
            "latest_checkpoint_epoch":latest,
            "latest_attempt_exists":bool(store.find(checkpoint_name(args.campaign,latest,"quality-attempt"))),
            "target_epochs":args.target_epochs,"budget_minutes":args.budget_minutes,
            "federated_pilot_checkpoint_epoch":pilot_epoch,"federated_pilot_gate":pilot,
            "read_only":True}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("run","plan"),default="run")
    p.add_argument("--recipe",choices=(q.RECIPE,q3.RECIPE),default=q.RECIPE)
    p.add_argument("--auto-resume",action="store_true")
    p.add_argument("--fixed-horizon",action="store_true")
    p.add_argument("--compare-dev-campaign")
    p.add_argument("--compare-dev-epoch",type=int)
    p.add_argument("--metrics-output",type=Path)
    p.add_argument("--stage",choices=STAGES,default="1h")
    p.add_argument("--campaign",default="ctc-coverage-v2")
    p.add_argument("--start-epoch",type=int,default=0)
    p.add_argument("--target-epochs",type=int,default=16)
    p.add_argument("--block-epochs",type=int,default=BLOCK)
    p.add_argument("--budget-minutes",type=int,default=20)
    p.add_argument("--commit",required=True)
    args=p.parse_args()
    if (args.compare_dev_campaign is None)!=(args.compare_dev_epoch is None):
        p.error("Both comparison reference arguments are required")
    try:
        store=storage()
        if args.mode=="plan":
            print("VOXBRIDGE_QUALITY_PLAN:"+json.dumps(available_plan(store,args)))
            return 0
        if args.auto_resume:
            args.start_epoch=choose_latest(store,args.campaign,args.target_epochs)
            if args.start_epoch>=args.target_epochs:
                print("Quality epoch target already reached; no launch.")
                return 0
        with tempfile.TemporaryDirectory(prefix="voxbridge-quality-") as tmp:
            rec=run(store,args,Path(tmp))
        print("VOXBRIDGE_QUALITY:"+json.dumps(rec,allow_nan=False),flush=True)
        return 0
    except Refused as exc:
        print(str(exc),file=sys.stderr)
    except Exception as exc:
        print(f"Quality campaign stopped ({type(exc).__name__}); no automatic retry.",file=sys.stderr)
    return 1

if __name__=="__main__":
    raise SystemExit(main())
