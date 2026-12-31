"""Free-only controller for TinyASR, private checkpoint transport and matched evaluation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import zipfile

from tinyasr_finetune import REVISION, FP32, STAGE, DEV_N, STEPS, sha, write

ROOT=Path(__file__).resolve().parent
REMOTE="content/voxbridge-remote"
RUN_KEY=re.compile(r"[0-9]{1,20}-[0-9]{1,4}")
COMMIT=re.compile(r"[0-9a-f]{40}")


def name(run_key, steps):
    if not RUN_KEY.fullmatch(run_key) or steps not in STEPS:
        raise ValueError("Invalid campaign identity")
    return f"tinyasr-{steps}-{run_key}"


def confirm():
    if any(os.environ.get(k)!="true" for k in ("COLAB_FREE_CONFIRMED","COLAB_REAL_TRAINING_CONFIRMED")):
        raise ValueError("Free-only owner confirmations required")


def validation(root, input_sha, dev_sha, steps):
    r=json.loads((root/"receipt.json").read_text())
    expected={"schema":1,"model":"tinyasr","revision":REVISION,"initial_fp32_sha256":FP32,
              "input_sha256":input_sha,"dev_sha256":dev_sha,"steps_requested":steps,
              "dev_clips":DEV_N,"not_a_deployment_approval":True}
    if any(r.get(k)!=v for k,v in expected.items()):
        raise ValueError("Wrong TinyASR training lineage")
    if r.get("last_checkpoint") not in (f"checkpoint-{steps}.pt",f"checkpoint-{steps+1}.pt"):
        raise ValueError("Missing completed step count")
    if not r.get("training_seconds",0)>0 or not r.get("train_clips",0)>0 or not r.get("train_audio_hours",0)>0:
        raise ValueError("Missing real training evidence")
    files={p.name:sha(p) for p in root.iterdir() if p.is_file() and p.name!="receipt.json"}
    if files != r["files"] or set(files)!={"training.pt","en-es-it-pt.tzf"}:
        raise ValueError("Checkpoint or runtime checksum mismatch")
    return r


def remote_process(mcp, runtime, command, phase, limit):
    """One bounded process, poll only its completion; never echo private logs."""
    from colab_transfer import execute
    code=f"""
import json,subprocess
from pathlib import Path
p=Path('/{REMOTE}')
log=(p/{(phase+".log")!r}).open('wb')
r=subprocess.Popen({command!r},cwd=p,stdout=log,stderr=log,start_new_session=True)
log.close()
print('VOXBRIDGE_REMOTE:'+json.dumps({{'pid':r.pid}}))
"""
    # Retain the Popen object in the same named kernel for poll()/wait().
    info=execute(mcp,runtime,code,timeout=60)
    if not isinstance(info.get("pid"),int):
        raise RuntimeError("No remote process identity")
    until=time.monotonic()+limit
    while time.monotonic()<until:
        time.sleep(20)
        report=execute(mcp,runtime,
            "print('VOXBRIDGE_REMOTE:'+json.dumps({'pid':r.pid,'returncode':r.poll()}))",timeout=60)
        if report.get("pid")!=info["pid"]:
            raise RuntimeError("Remote process mismatch")
        if report.get("returncode") is None:
            print(f"{phase}: running",flush=True)
            continue
        if report["returncode"]!=0:
            raise RuntimeError(f"{phase} exited unsuccessfully ({report['returncode']}); private log withheld")
        print(f"{phase}: complete",flush=True)
        return
    raise TimeoutError(f"{phase} exceeded its budget")


def remote(mcp,runtime,mode,root,steps,previous):
    from colab_transfer import RuntimeFiles, execute
    from colab_remote_worker import MODULES
    if mode!="t4":
        raise ValueError("TinyASR needs a T4, not CPU")
    fs=RuntimeFiles(mcp,runtime);fs.mkdir(REMOTE)
    names={m+".py" for m in MODULES}|{"tinyasr_finetune.py","tinyasr_gpu_setup.sh"}
    with zipfile.ZipFile(root/"source.zip","x",compression=zipfile.ZIP_DEFLATED) as z:
        for filename in sorted(names):
            z.write(ROOT/filename,filename)
    info=fs.upload(root/"source.zip",REMOTE+"/source.zip")
    result=execute(mcp,runtime,f"""
import json,hashlib,zipfile
from pathlib import Path
p=Path('/{REMOTE}')
assert hashlib.sha256((p/'source.zip').read_bytes()).hexdigest()=={info["sha256"]!r}
with zipfile.ZipFile(p/'source.zip') as z:
    assert set(z.namelist())=={names!r}
    z.extractall(p/'scripts')
print('VOXBRIDGE_REMOTE:'+json.dumps({{'verified':True}}))
""")
    if result!={"verified":True}:
        raise ValueError("Source transfer failed")
    # Confirm actual T4 and matching dependencies before uploading private audio.
    remote_process(mcp,runtime,["bash",f"/{REMOTE}/scripts/tinyasr_gpu_setup.sh",f"/{REMOTE}"],"gpu-setup",1500)
    fs=RuntimeFiles(mcp,runtime)
    input_info=fs.upload(root/"input.zip",REMOTE+"/input.zip")
    parent_info=fs.upload(previous,REMOTE+"/previous.pt") if previous else None
    result=execute(mcp,runtime,f"""
import hashlib,json
from pathlib import Path
p=Path('/{REMOTE}')
def h(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
assert h(p/'input.zip')=={input_info['sha256']!r}
if {bool(previous)!r}: assert h(p/'previous.pt')=={None if parent_info is None else parent_info['sha256']!r}
print('VOXBRIDGE_REMOTE:'+json.dumps({{'verified':True}}))
""")
    if result!={"verified":True}:
        raise ValueError("Input transfer failed")
    command=[f"/{REMOTE}/venv/bin/python",f"/{REMOTE}/scripts/tinyasr_finetune.py",
        "--mode","train","--root",f"/{REMOTE}/work","--portable",f"/{REMOTE}/input.zip",
        "--icefall",f"/{REMOTE}/icefall","--steps",str(steps)]
    if previous:
        command+=["--init",f"/{REMOTE}/previous.pt"]
    remote_process(mcp,runtime,command,"tinyasr-training-export",7200)
    result=execute(mcp,runtime,f"""
import json,hashlib,zipfile
from pathlib import Path
p=Path('/{REMOTE}')
q=p/'result.zip'
with zipfile.ZipFile(q,'x',compression=zipfile.ZIP_STORED) as z:
    for n in ('training.pt','en-es-it-pt.tzf','receipt.json'):
        z.write(p/'work'/'result'/n,n)
with q.open('rb') as f: h=hashlib.file_digest(f,'sha256').hexdigest()
print('VOXBRIDGE_REMOTE:'+json.dumps({{'bytes':q.stat().st_size,'sha256':h}}))
""",timeout=180)
    fs=RuntimeFiles(mcp,runtime)
    fs.download(REMOTE+"/result.zip",root/"result.zip",size=result["bytes"],sha256=result["sha256"])
    return {"export_and_checkpoint_downloaded":True}


def checkpoint(store_factory, prefix, root):
    from small_checkpoint_store import read_index, restore_parts
    from kaggle_rioplatense_data import safe_extract
    idx=root/"index.zip"
    store_factory().get(prefix+"-index.zip",idx)
    restore_parts(store_factory,read_index(idx),prefix,root/"checkpoint.zip")
    safe_extract(root/"checkpoint.zip",root/"checkpoint")
    return root/"checkpoint"


def run_training(args,root):
    from colab_remote_training import colab, storage
    from kaggle_rioplatense_data import safe_extract,restore_input
    from small_checkpoint_store import upload_parts
    confirm()
    prefix=name(args.run_key,args.steps)
    if not COMMIT.fullmatch(args.commit):
        raise ValueError("Immutable source commit required")
    try:
        store=storage()
    except Exception as exc:
        if type(exc).__name__=="RefreshError":
            print("Private Drive OAuth refresh failed before any allocation. Renew COLAB_STORAGE_OAUTH_JSON with the existing folder.",file=sys.stderr)
        raise
    if store.find(prefix+"-index.zip"):
        raise ValueError("Immutable TinyASR campaign already exists")
    input_sha=store.get("input-8h.zip",root/"input.zip")
    safe_extract(root/"input.zip",root/"input")
    rec=restore_input(root/"input",root/"data",STAGE)
    print("Verified private 8h train/dev input.",flush=True)
    previous=None
    if args.parent:
        # Only warm-start an independently evaluated, strictly accepted parent.
        if args.steps==100:
            raise ValueError("Pilot starts from original weights")
        parent_steps=100 if args.steps==500 else 500
        parent_name=name(args.parent,parent_steps)
        store.get(parent_name+"-eval.zip",root/"parent-eval.zip")
        with zipfile.ZipFile(root/"parent-eval.zip") as z:
            if z.namelist()!=["summary.json"]:raise ValueError("Unexpected parent evaluation")
            ev=json.loads(z.read("summary.json"))
        parent_dir=root/"parent";parent_dir.mkdir()
        trained=checkpoint(storage,parent_name,parent_dir)
        parent=validation(trained,input_sha,rec["dev_sha256"],parent_steps)
        if ev.get("candidate_sha256")!=parent["files"]["en-es-it-pt.tzf"] or not ev.get("strict_dev_pass"):
            raise ValueError("Parent did not meet the paired dev gate")
        previous=trained/"training.pt"
    elif args.steps!=100:
        raise ValueError("Longer experiments require a validated parent")
    # Existing lifecycle verifies FREE tier, eligibility, exact T4 and no other
    # active runtime. No quota bypass, no automatic retry, cleanup only its own VM.
    lifecycle=colab(lambda m,r,d:remote(m,r,d,root,args.steps,previous),"t4")
    safe_extract(root/"result.zip",root/"result")
    report=validation(root/"result",input_sha,rec["dev_sha256"],args.steps)
    report["source_commit"]=args.commit
    report["cleanup"]=lifecycle.get("cleanup")
    write(root/"result"/"receipt.json",report)
    # Repack with commit provenance; persist all weights privately, read back.
    from colab_remote_worker import make_zip
    make_zip(root/"result",root/"sealed.zip")
    work=root/"parts";work.mkdir()
    _,parts=upload_parts(storage,root/"sealed.zip",prefix,work)
    report["private_checkpoint_readback"]=True
    report["checkpoint_parts"]=parts
    report["campaign"]=prefix
    print(json.dumps(report,allow_nan=False))
    write(args.output,report)


def prep_evaluation(args,root):
    from colab_remote_training import storage
    from kaggle_rioplatense_data import safe_extract,restore_input
    from evaluate_rioplatense import cv_clips
    from hashlib import sha256
    confirm()
    store=storage()
    input_sha=store.get("input-8h.zip",root/"input.zip")
    safe_extract(root/"input.zip",root/"input")
    identity=restore_input(root/"input",root/"data",STAGE)
    cp=checkpoint(storage,name(args.run_key,args.steps),root)
    receipt=validation(cp,input_sha,identity["dev_sha256"],args.steps)
    candidate=root/"candidate";candidate.mkdir()
    shutil.copy2(cp/"en-es-it-pt.tzf",candidate/"en-es-it-pt.tzf")
    shutil.copy2(args.models/"silero_vad.onnx",candidate/"silero_vad.onnx")
    dev=root/"dev";dev.mkdir()
    records=[]
    for sample,pcm in cv_clips(root/"data/manifests/dev.jsonl"):
        key=sha256(pcm).hexdigest()
        if sample["id"]!=key:raise ValueError("Dev PCM mismatch")
        filename=key+".pcm";(dev/filename).write_bytes(pcm)
        records.append({"sample":sample,"filename":filename})
    if len(records)!=DEV_N:raise ValueError("Wrong dev count")
    write(dev/"records.json",records)
    write(root/"receipt.json",receipt)
    for p in ("input","data","checkpoint"):
        shutil.rmtree(root/p)
    for p in ("input.zip","checkpoint.zip","index.zip"):
        (root/p).unlink()


def eval_offline(args,root):
    from tinyasr_research import stats
    from small_scale_research import gates
    from small_v4_research import repeated_gain
    from tinyasr_native import SOURCE_COMMIT
    receipt=json.loads((root/"receipt.json").read_text())
    if sha(root/"candidate/en-es-it-pt.tzf")!=receipt["files"]["en-es-it-pt.tzf"]:
        raise ValueError("Candidate runtime checksum mismatch")
    output={"schema":1,"status":"in-progress","not_a_deployment_approval":True,
        "candidate_sha256":receipt["files"]["en-es-it-pt.tzf"],"dev_sha256":receipt["dev_sha256"],
        "steps":args.steps,"source_commit":SOURCE_COMMIT,"repeats":[],"strict_dev_pass":False,
        "english_evaluation":False}
    # Native ES/EN silence confirms both language paths load; it is not an English WER test.
    for directory in (args.models, root/"candidate"):
        subprocess.run([sys.executable,str(ROOT/"tinyasr_research.py"),"--mode","smoke",
                        "--library",str(args.library),"--tiny-models",str(directory)],check=True,timeout=120)
    pairs=[]
    for i,order in enumerate((("original","candidate"),("candidate","original")),1):
        scores={}
        for model in order:
            result=root/"private.json"
            command=[sys.executable,str(ROOT/"tinyasr_research.py"),"--mode","worker","--root",str(root),
                "--output",str(result),"--library",str(args.library),"--model","tinyasr-beam4",
                "--tiny-models",str(args.models if model=="original" else root/"candidate")]
            subprocess.run(command,check=True,timeout=1800)
            scores[model]=json.loads(result.read_text())
            result.unlink()
        if scores["original"]["samples_sha256"]!=scores["candidate"]["samples_sha256"]:
            raise ValueError("Different replay sample identity")
        pairs.append((scores["original"],scores["candidate"]))
        metrics={k:stats(v) for k,v in scores.items()}
        gate=gates(*pairs[-1])
        a,b=metrics["original"],metrics["candidate"]
        for k in ("p95_all_text_ms","rtf_p95"):
            if a[k] is None or b[k] is None or b[k]>1.10*a[k]:
                gate["reasons"].append(k+"-regression")
        if b["rtf_p95"] is None or b["rtf_p95"]>1:
            gate["reasons"].append("not-real-time")
        if b["runtime_bytes"]>1.1*a["runtime_bytes"]:
            gate["reasons"].append("runtime-size-regression")
        gate["strict_pass"]=not gate["reasons"]
        output["repeats"].append({"repeat":i,"metrics":metrics,"gate":gate})
        write(args.output,output)
    gain=repeated_gain(pairs)
    output["gain"]=gain
    output["strict_dev_pass"]=all(rep["gate"]["strict_pass"] for rep in output["repeats"]) and gain["low_pp"]>0
    output["target_under_5"]=all(rep["metrics"]["candidate"]["wer_pct"]<5 for rep in output["repeats"])
    output["status"]="complete"
    write(args.output,output)


def persist_eval(args):
    from colab_remote_training import storage
    from small_checkpoint_store import verified_put
    confirm()
    r=json.loads(args.output.read_text())
    if r.get("schema")!=1 or r.get("status")!="complete" or r.get("not_a_deployment_approval") is not True:
        raise ValueError("Incomplete aggregate evaluation")
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/"eval.zip"
        with zipfile.ZipFile(p,"x") as z:z.write(args.output,"summary.json")
        verified_put(storage,name(args.run_key,args.steps)+"-eval.zip",p)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",required=True,choices=("train","prepare-eval","evaluate","persist-eval"))
    p.add_argument("--run-key",required=True)
    p.add_argument("--steps",type=int,choices=STEPS,default=100)
    p.add_argument("--commit",default="")
    p.add_argument("--parent",default="")
    p.add_argument("--root",type=Path)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--models",type=Path)
    p.add_argument("--library",type=Path)
    a=p.parse_args()
    try:
        if a.mode=="train":
            with tempfile.TemporaryDirectory() as d:run_training(a,Path(d))
        elif a.mode=="prepare-eval":
            a.root.mkdir(parents=True,exist_ok=False);prep_evaluation(a,a.root)
        elif a.mode=="evaluate":
            eval_offline(a,a.root)
        else:
            persist_eval(a)
        return 0
    except Exception as e:
        # Private paths, transcripts and credential-bearing responses never leave this process.
        from colab_runtime_smoke import Refused
        safe_reasons=("Free subscription could not be confirmed",
                      "Existing Colab runtime(s) detected; disconnect manually before a smoke",
                      "Requested free-plan candidate not eligible",
                      "Runtime deletion not confirmed; disconnect only the printed smoke runtime manually")
        reason=str(e) if isinstance(e,Refused) and str(e) in safe_reasons else type(e).__name__
        print(f"TinyASR {a.mode} stopped: {reason}. No automatic retry.",file=sys.stderr)
        return 1


if __name__=="__main__":
    def interrupted(signum,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    raise SystemExit(main())
