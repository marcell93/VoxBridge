"""Recover completed v3 arms; bounded warm-start LoRA and split matched evaluation."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import random
import re
import shutil
import tempfile
import time
from types import SimpleNamespace

import numpy as np
from asr_research import aggregate, native_score
from bench_speech import edits, words
from colab_remote_training import storage, COMMIT
from colab_remote_worker import unpack_checkpoint
from evaluate_rioplatense import configure_cpu, cv_clips, export_runtime, json_write
from kaggle_rioplatense_data import safe_extract, restore_input
from local_streaming_asr import tree_hash
from rioplatense_scratch import verified_rows
from small_scale_research import REVISION, INCUMBENT, INCUMBENT_COMMIT, gates
from small_checkpoint_store import recover_full, persist_adapter, persist_full, smoke
from small_tuning_research import free_confirmed
from small_latency_research import score as latency_score, speed_gate
from train_rioplatense import BASES, read_jsonl, training_run

PREVIOUS_RUN="52114748653-1"
PREVIOUS_COMMIT="c55a24a53c64442203ee85cbbcd947e460c8c007"
OLD=("b-epochs4","c-rank8","d-rank16","f-augment","g-lrhalf")
PARENTS=("b-epochs4","f-augment","g-lrhalf")
# (parent, epochs, LR multiplier of original encoder default, augmentation).
# A/B isolate augmentation from the exact same G checkpoint. F is an
# independent parent, not an optimizer-state continuation.
ARMS={
    "h-g-low":("g-lrhalf",2,.25,False),
    "i-g-augment":("g-lrhalf",2,.25,True),
    "j-f-low":("f-augment",2,.5,False),
}
STAGE="8h"


def prefix(arm, run_key):
    if arm in OLD:
        return f"small-t3-{arm}-{PREVIOUS_RUN}"
    if arm not in ARMS or not re.fullmatch(r"[0-9]{1,20}-[0-9]{1,4}",run_key):
        raise ValueError("Invalid new arm")
    return f"small-t4-{arm}-{run_key}"


def prepare(root):
    store=storage()
    input_sha=store.get("input-8h.zip",root/"input.zip")
    safe_extract(root/"input.zip",root/"input")
    data=root/"data"
    identity=restore_input(root/"input",data,STAGE)
    verified_rows(data,STAGE)
    (root/"input.zip").unlink()
    shutil.rmtree(root/"input")
    return data, identity, input_sha


def restore_arm(root, arm, args, identity, input_sha):
    old=arm in OLD
    expected={"schema":1,"model":"small","stage":STAGE,"sequence":1,
              "campaign":"small-tuning-v3" if old else "small-tuning-v4",
              "commit":PREVIOUS_COMMIT if old else args.commit,
              "input_sha256":input_sha,"dev_sha256":identity["dev_sha256"],
              "arm":arm,"not_a_deployment_approval":True}
    extracted, checksum, meta=recover_full(storage,prefix(arm,args.run_key),root/arm,expected)
    receipt=json.loads((extracted/STAGE/"complete.json").read_text())
    settings=receipt["settings"]
    if settings["revision"]!=REVISION or settings["dev_sha256"]!=identity["dev_sha256"]:
        raise ValueError("Checkpoint revision or dev lineage differs")
    if not old and (not meta["parent_sha256"] or settings["warm_start"]["archive_sha256"]!=meta["parent_sha256"]):
        raise ValueError("Missing continuation lineage")
    return extracted, checksum, receipt


def restore_incumbent(root, identity):
    store=storage()
    store.get(INCUMBENT,root/"incumbent.zip")
    path=root/"incumbent"
    unpack_checkpoint(root/"incumbent.zip",path,{"model":"small","stage":"1h","sequence":1,
        "campaign":"asr-research-v2","commit":INCUMBENT_COMMIT,"dev_sha256":identity["dev_sha256"]})
    if json.loads((path/"1h/complete.json").read_text())["settings"]["revision"]!=REVISION:
        raise ValueError("Incumbent revision differs")
    return path/"1h/adapted"


def train(root,args,public,progress):
    import torch
    parent,epochs,lr,aug=ARMS[args.arm]
    public["recipe"]={"parent":parent,"epochs":epochs,"lr_scale":lr,"augment":aug,"rank":4,"sites":"encoder"}
    progress("input")
    data,identity,input_sha=prepare(root)
    progress("parent-readback")
    extracted,parent_sha,rec=restore_arm(root,parent,args,identity,input_sha)
    parent_path=extracted/STAGE/"adapted"
    lineage={"archive_sha256":parent_sha,"checkpoint_files":tree_hash(parent_path),"parent_arm":parent}
    progress("training")
    torch.set_num_threads(2)
    output=root/"output"
    training_run(SimpleNamespace(data=data,size="small",stages=[STAGE],portable_stage=STAGE,
        output=output,work=root/"train-work",sites="encoder",rank=4,batch=8,max_steps=6000,
        epochs=epochs,eval_every=200,device="cpu",revision=REVISION,
        research={"augment":aug,"lr_scale":lr,"complete_budget":True},
        warm_start=parent_path,warm_identity=lineage))
    rec=json.loads((output/STAGE/"complete.json").read_text())
    s,m=rec["settings"],rec["summary"]
    if s["warm_start"]!=lineage or tree_hash(output/STAGE/"adapted")!=rec["checkpoint_files"]:
        raise ValueError("Continuation identity differs")
    public["training"]={"seconds":round(rec["elapsed_seconds"],3),"steps":int(m["steps_run"]),
        "best_step":int(m["best_step"]),"steps_expected":s["steps_per_epoch"]*epochs,
        "learning_rate":float(s["research"]["lr"]),"augmented_train_clips":s["research"]["augmented_train_clips"],
        "baseline_dev_loss":float(m["baseline_dev_loss"]),"best_dev_loss":float(m["best_dev_loss"])}
    public["budget_complete"]=public["training"]["steps"]==public["training"]["steps_expected"]
    meta={"schema":1,"model":"small","stage":STAGE,"sequence":1,"campaign":"small-tuning-v4",
        "commit":args.commit,"device":"cpu","input_sha256":input_sha,"dev_sha256":identity["dev_sha256"],
        "parent_sha256":parent_sha,"training_seconds":rec["elapsed_seconds"],"arm":args.arm,
        "not_a_deployment_approval":True}
    work=root/"persist"
    work.mkdir()
    progress("adapter-checkpoint")
    persist_adapter(storage,output,STAGE,prefix(args.arm,args.run_key),work,meta)
    public["adapter_readback"]=True
    progress("full-checkpoint")
    public["checkpoint_parts"]=persist_full(storage,output,STAGE,prefix(args.arm,args.run_key),work,meta)
    public["private_readback"]=True
    public["status"]="complete"


def repeated_gain(pairs, draws=2000):
    """Clip-clustered bootstrap of mean WER gain over repeated replays.

    Never treat two replays of the same clip as independent utterances.
    This is exploratory dev evidence; the strict per-repeat gate is retained.
    """
    if not pairs:
        raise ValueError("Missing repeated comparisons")
    reference=[r["sample"] for r in pairs[0][0]["rows"]]
    totals=np.array([len(words(r["text"])) for r in reference])
    gains=[]
    for a,b in pairs:
        if [r["sample"] for r in a["rows"]]!=reference or [r["sample"] for r in b["rows"]]!=reference:
            raise ValueError("Repeated replay sample identity changed")
        gains.append([edits(words(x["sample"]["text"]),words(x["text"]))-
                      edits(words(y["sample"]["text"]),words(y["text"])) for x,y in zip(a["rows"],b["rows"])])
    mean=np.mean(gains,axis=0)
    if not totals.sum():
        raise ValueError("Empty references")
    ids=np.random.default_rng(20261229).integers(0,len(totals),size=(draws,len(totals)))
    den=totals[ids].sum(axis=1)
    vals=100*mean[ids].sum(axis=1)[den>0]/den[den>0]
    lo,hi=np.quantile(vals,[.025,.975])
    return {"point_pp":round(float(100*mean.sum()/totals.sum()),4),
            "low_pp":round(float(lo),4),"high_pp":round(float(hi),4)}


def evaluate(root,args,public,progress):
    from huggingface_hub import snapshot_download
    from moonshine_voice import ModelArch,get_model_for_language
    progress("input")
    data,identity,input_sha=prepare(root)
    dev=list(cv_clips(data/"manifests/dev.jsonl"))
    public["dev_clips"]=len(dev)
    base=Path(snapshot_download(BASES["small"],revision=REVISION,
        allow_patterns=["*.json","*.safetensors","*.model","*.txt","*.tiktoken"]))
    published,arch=get_model_for_language("es",ModelArch.SMALL_STREAMING)
    if arch!=ModelArch.SMALL_STREAMING:
        raise ValueError("Wrong architecture")
    tokenizer=Path(published)/"tokenizer.bin"
    public["recoveries"]={}
    candidates=OLD if args.mode=="evaluate-old" else (*PARENTS,*ARMS)
    runtimes={}
    for arm,path in (("base",base),("incumbent",restore_incumbent(root,identity))):
        progress("export-"+arm)
        runtimes[arm]=export_runtime(path,tokenizer,root/f"export-{arm}",args.upstream,root/"export-work")
    shutil.rmtree(root/"incumbent")
    (root/"incumbent.zip").unlink()
    for arm in candidates:
        progress("restore-"+arm)
        try:
            path,checksum,rec=restore_arm(root,arm,args,identity,input_sha)
            public["recoveries"][arm]={"readback":True,"steps":int(rec["summary"]["steps_run"]),
                "expected_steps":int(rec["settings"]["steps_per_epoch"]*rec["settings"]["research"]["epochs_requested"])}
            progress("export-"+arm)
            runtimes[arm]=export_runtime(path/STAGE/"adapted",tokenizer,root/f"export-{arm}",args.upstream,root/"export-work")
        except Exception as exc:
            public["recoveries"].setdefault(arm,{"readback":False})["error_type"]=type(exc).__name__
        finally:
            if (root/arm).exists():
                shutil.rmtree(root/arm)
        progress("restore-"+arm)
    if len(runtimes)==2:
        raise ValueError("No candidates recovered and exported")
    public["repeats"]=[]
    raw=[]
    for i,order in enumerate((list(runtimes),list(reversed(runtimes))),1):
        scores={}
        report={"order":order,"metrics":{},"comparisons":{}}
        public["repeats"].append(report)
        for arm in order:
            progress(f"replay-{i}-{arm}")
            scores[arm]=native_score(runtimes[arm],"small",dev,root/f"score-{i}-{arm}.json")
            report["metrics"][arm]=aggregate(scores[arm]["summary"])
            progress(f"replay-{i}-{arm}")
        for arm in candidates:
            if arm not in scores:
                continue
            comparators=["base","incumbent"]
            # Continue from a parent only if the new candidate can beat
            # the same parent under the same evaluation conditions.
            if arm in ARMS:
                comparators.extend(k for k in PARENTS if k in scores)
            report["comparisons"][arm]={k:gates(scores[k],scores[arm]) for k in comparators}
        raw.append(scores)
        progress(f"replay-{i}-complete")
    public["pooled"]={}
    public["strict_pass"]={}
    for arm in candidates:
        if arm not in raw[0] or arm not in raw[1]:
            continue
        comparisons=public["repeats"][0]["comparisons"][arm]
        public["pooled"][arm]={k:repeated_gain([(r[k],r[arm]) for r in raw]) for k in comparisons}
        receipt=public["recoveries"][arm]
        # Missing required parent comparator is never a pass.
        parent_ok=arm not in ARMS or all(k in comparisons for k in PARENTS)
        public["strict_pass"][arm]=parent_ok and receipt["steps"]==receipt["expected_steps"] and all(
            v["strict_pass"] for r in public["repeats"] for v in r["comparisons"][arm].values())
    public["status"]="complete" if all(arm in runtimes for arm in candidates) else "error"


def latency(root,args,public,progress):
    """Compare CPU affinity budgets on G's actual verified native INT8 runtime."""
    from moonshine_voice import ModelArch,get_model_for_language
    progress("input")
    data,identity,input_sha=prepare(root)
    path,_,_=restore_arm(root,"g-lrhalf",args,identity,input_sha)
    published,arch=get_model_for_language("es",ModelArch.SMALL_STREAMING)
    if arch!=ModelArch.SMALL_STREAMING:
        raise ValueError("Wrong architecture")
    runtime=export_runtime(path/STAGE/"adapted",Path(published)/"tokenizer.bin",root/"export",args.upstream,root/"work")
    clips=list(cv_clips(data/"manifests/dev.jsonl"))
    random.Random(20261229).shuffle(clips)
    if len(clips)<100:
        raise ValueError("Insufficient validation clips")
    clips=clips[:100]
    available=sorted(os.sched_getaffinity(0))
    if len(available)<2:
        raise ValueError("At least two available logical CPUs required")
    counts=[2,1]+([4] if len(available)>=4 else [])
    public["cpu_budgets"]=counts
    public["repeats"]=[]
    def measure(n,chosen,paced=False):
        os.sched_setaffinity(0,available[:n])
        for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
            os.environ[key]=str(n)
        return latency_score(runtime,chosen,"default",paced=paced)
    for i,order in enumerate((counts,list(reversed(counts))),1):
        progress(f"cpu-replay-{i}")
        metrics={str(n):measure(n,clips) for n in order}
        public["repeats"].append({"metrics":metrics,"gates":{str(n):speed_gate(metrics["2"],metrics[str(n)]) for n in counts if n!=2}})
        progress(f"cpu-replay-{i}")
    eligible=[n for n in counts if n!=2 and all(r["gates"][str(n)]["pass"] for r in public["repeats"])]
    public["paced"]=[]
    if eligible:
        best=min(eligible,key=lambda n:sum(r["metrics"][str(n)]["p95_first_final_ms"] for r in public["repeats"]))
        for order in ((2,best),(best,2)):
            progress("paced")
            metrics={str(n):measure(n,clips[:20],True) for n in order}
            public["paced"].append({"candidate":best,"metrics":metrics,"gate":speed_gate(metrics["2"],metrics[str(best)])})
            progress("paced")
    os.sched_setaffinity(0,available)
    public["paced_confirmed"]=bool(public["paced"]) and all(r["gate"]["pass"] for r in public["paced"])
    public["status"]="complete"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("storage","train","evaluate-old","evaluate-new","latency"),required=True)
    p.add_argument("--arm",choices=tuple(ARMS))
    p.add_argument("--run-key",required=True)
    p.add_argument("--commit",required=True)
    p.add_argument("--upstream",type=Path)
    p.add_argument("--metrics-output",type=Path,required=True)
    args=p.parse_args()
    if not COMMIT.fullmatch(args.commit) or not re.fullmatch(r"[0-9]{1,20}-[0-9]{1,4}",args.run_key):
        p.error("Invalid run identity")
    if args.mode=="train" and not args.arm:
        p.error("Training arm required")
    if args.mode in ("evaluate-old","evaluate-new","latency") and not args.upstream:
        p.error("Pinned export checkout required")
    started=time.monotonic()
    public={"schema":1,"mode":args.mode,"arm":args.arm,"status":"in-progress","phase":"preflight",
            "not_a_deployment_approval":True}
    def progress(phase):
        public.update(phase=phase,wall_seconds=round(time.monotonic()-started,3))
        json_write(args.metrics_output,public)
    try:
        free_confirmed()
        with tempfile.TemporaryDirectory(prefix="voxbridge-small-t4-") as tmp:
            root=Path(tmp)
            if args.mode=="storage":
                progress("storage-smoke")
                store=storage()
                if not store.find("input-8h.zip") or not store.find(INCUMBENT):
                    raise ValueError("Missing original private inputs")
                for arm in OLD:
                    if not store.find(prefix(arm,args.run_key)+"-index.zip") or not store.find(prefix(arm,args.run_key)+"-adapter.zip"):
                        raise ValueError("Missing previous checkpoint")
                public["checkpoint_parts"]=smoke(storage,f"small-t4-smoke-{args.run_key}",root)
                public["status"]="complete"
            elif args.mode=="latency":
                latency(root,args,public,progress)
            else:
                configure_cpu(2)
                if args.mode=="train":
                    train(root,args,public,progress)
                else:
                    evaluate(root,args,public,progress)
    except Exception as exc:
        public.update(status="error",error_type=type(exc).__name__)
    progress(public["phase"])
    return int(public["status"]!="complete")


if __name__=="__main__":
    raise SystemExit(main())
