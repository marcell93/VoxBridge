"""Explicitly gated Colab runner and private checkpoint/evaluation controller."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid
import zipfile

import colab_runtime_smoke as lifecycle
from colab_transfer import RuntimeFiles, digest, execute, transfer_smoke
from colab_private_store import credentials_service
from colab_remote_worker import MODULES, SIZES, STAGES, make_zip, unpack_checkpoint
from kaggle_rioplatense_data import safe_extract, restore_input

ROOT = Path(__file__).resolve().parent
REMOTE = "content/voxbridge-remote"
CAMPAIGN = re.compile(r"[a-z0-9][a-z0-9-]{0,29}")
COMMIT = re.compile(r"[0-9a-f]{40}")


def bundle_name(model,stage,campaign,sequence,kind="checkpoint"):
    if (model not in SIZES or stage not in STAGES or not CAMPAIGN.fullmatch(campaign)
            or not 1 <= sequence <= 200 or kind not in ("checkpoint","eval")):
        raise ValueError("Invalid bundle configuration")
    return f"{kind}-{model}-{stage}-{campaign}-{sequence:03}.zip"


def storage():
    raw=os.environ.get("COLAB_STORAGE_OAUTH_JSON")
    if not raw:
        raise lifecycle.Refused("Dedicated private Drive credential is missing")
    return credentials_service(raw)


def colab(task, mode):
    if os.environ.get("COLAB_FREE_CONFIRMED")!="true":
        raise lifecycle.Refused("Free-only confirmation missing")
    token=lifecycle.refresh(json.loads(os.environ["COLAB_EXEC_OAUTH_JSON"]))
    mcp=lifecycle.Mcp(token)
    mcp.connect()
    return lifecycle.run(lifecycle.Api(token),mcp,mode,True,task=task)


def proof(store, root):
    """Prove private, durable, byte-identical storage independent of Colab VM."""
    name="storage-proof-v1.zip"
    if store.find(name):
        store.get(name,root/name)
        with zipfile.ZipFile(root/name) as z:
            if z.namelist()!=["proof.json"] or not json.loads(z.read("proof.json")).get("synthetic"):
                raise ValueError("Invalid stored proof")
        return {"private_storage_readback":True,"existing":True}
    folder=root/"proof"
    folder.mkdir()
    (folder/"proof.json").write_text(json.dumps({"synthetic":True,"nonce":uuid.uuid4().hex}))
    make_zip(folder,root/name)
    store.put(name,root/name)
    return {"private_storage_readback":True,"existing":False}


def publish_input(store, args, root):
    """Only existing, verified official portable train/dev stage, never test files."""
    import shutil
    if not args.input_dir:
        raise ValueError("Prepared portable dataset directory required")
    src=args.input_dir
    # Restore and verify actual content/identities before crossing storage boundary.
    rec=restore_input(src,root/"verified",args.stage)
    dest=root/"package"
    dest.mkdir()
    for file in ("voxbridge-input.zip","input-receipt.json"):
        shutil.copy2(src/file,dest/file)
    archive=root/"input.zip"
    make_zip(dest,archive)
    store.put(f"input-{args.stage}.zip",archive)
    return {"stage":args.stage,"input_verified":True,"private_storage_readback":True,
            "data_source":"Common Voice Rioplatense train/dev only"}


def source_bundle(dest):
    with zipfile.ZipFile(dest,"x",compression=zipfile.ZIP_DEFLATED) as z:
        for mod in MODULES:
            name=mod+".py"
            z.write(ROOT/name,name)


def remote_train(mcp,runtime,mode,root,config,prior):
    fs=RuntimeFiles(mcp,runtime)
    fs.mkdir(REMOTE)
    for name in ("input.zip","source.zip","config.json",*(("previous.zip",) if prior else ())):
        fs.upload(root/name,REMOTE+"/"+name)
    # Source comes from the checked-out immutable PR commit. No credentials
    # or user documents are in the bundle. Bounded sync calls only.
    source_hash=digest(root/"source.zip")
    config_hash=digest(root/"config.json")
    init=execute(mcp,runtime,f"""
import hashlib,json,subprocess,sys,zipfile
from pathlib import Path
p=Path('/{REMOTE}')
assert hashlib.sha256((p/'source.zip').read_bytes()).hexdigest()=={source_hash!r}
assert hashlib.sha256((p/'config.json').read_bytes()).hexdigest()=={config_hash!r}
with zipfile.ZipFile(p/'source.zip') as z:
    assert all('/' not in n and n.endswith('.py') for n in z.namelist())
    z.extractall(p/'scripts')
print('VOXBRIDGE_REMOTE:'+json.dumps({{'source_verified':True}}))
""")
    if init!={"source_verified":True}:
        raise lifecycle.Refused("Source transfer not confirmed")
    if config["model"]!="scratch":
        installed=execute(mcp,runtime,f"""
import subprocess,sys,json
from pathlib import Path
p=Path('/{REMOTE}')
with (p/'install.log').open('wb') as f:
    subprocess.run([sys.executable,'-m','pip','install','-q','moonshine-voice[finetune]==0.1.6','transformers==5.15.0'],check=True,timeout=480,stdout=f,stderr=f)
print('VOXBRIDGE_REMOTE:'+json.dumps({{'installed':True}}))
""",timeout=540)
        if installed!={"installed":True}:
            raise lifecycle.Refused("Remote model dependencies unavailable")
    rec=execute(mcp,runtime,f"""
import subprocess,sys,json
from pathlib import Path
p=Path('/{REMOTE}')
r=subprocess.run([sys.executable,str(p/'scripts'/'colab_remote_worker.py'),'--root',str(p)],capture_output=True,text=True,timeout=540)
assert r.returncode==0
lines=[line for line in r.stdout.splitlines() if line.startswith('VOXBRIDGE_REMOTE:')]
assert len(lines)==1
print(lines[0])
""",timeout=580)
    fs=RuntimeFiles(mcp,runtime)  # refresh proxy token for output
    fs.download(REMOTE+"/result.zip",root/"result.zip",size=rec["bytes"],sha256=rec["sha256"])
    return {"remote_checkpoint_downloaded":True,"bytes":rec["bytes"]}


def scratch_progress_gate(store,args,root,input_hash,dev_hash,parent_hash=None):
    """Require evaluated parent before continuing; pause on target or plateau."""
    if args.sequence<=1:
        return
    reports=[]
    for seq in range(max(1,args.sequence-4),args.sequence):
        name=bundle_name("scratch",args.stage,args.campaign,seq,"eval")
        archive=root/("prior-eval-"+str(seq)+".zip")
        store.get(name,archive)
        with zipfile.ZipFile(archive) as z:
            if z.namelist()!=["summary.json"] or z.getinfo("summary.json").file_size>512*1024:
                raise ValueError("Invalid private evaluation bundle")
            rec=json.loads(z.read("summary.json"))
        if (rec.get("model")!="scratch" or rec.get("stage")!=args.stage or
                rec.get("campaign")!=args.campaign or rec.get("sequence")!=seq or
                rec.get("input_sha256")!=input_hash or rec.get("dev_sha256")!=dev_hash):
            raise ValueError("Previous evaluation identity mismatch")
        if seq==args.sequence-1 and parent_hash and rec.get("checkpoint_sha256")!=parent_hash:
            raise ValueError("Parent evaluation does not match stored checkpoint")
        metrics=rec["comparison"]["candidate"]
        wer=metrics["wer_pct"]
        if metrics["errors"] or not metrics["n"] or not math.isfinite(wer) or wer<0:
            raise ValueError("Invalid previous validation score")
        reports.append((wer,metrics["nonempty"]==metrics["n"]))
    if reports[-1][0]<5 and reports[-1][1]:
        raise lifecycle.Refused("Scratch dev target reached; review and evaluate holdout separately")
    if len(reports)==4 and min(x[0] for x in reports[1:])>=reports[0][0]-.1:
        raise lifecycle.Refused("Scratch dev plateau: inspect blank collapse or design a new campaign")


def train(store,args,root):
    if os.environ.get("COLAB_REAL_TRAINING_CONFIRMED")!="true" or os.environ.get("COLAB_FREE_CONFIRMED")!="true":
        raise lifecycle.Refused("Explicit real-training and free-only confirmations required")
    if args.device=="t4" and os.environ.get("COLAB_T4_VALIDATED")!="true":
        raise lifecycle.Refused("T4 lifecycle not validated; no GPU request")
    if args.model!="scratch" and (args.device!="t4" or args.sequence!=1):
        raise ValueError("Moonshine is a complete GPU arm; use a new campaign, not optimizer resume")
    if not COMMIT.fullmatch(args.commit):
        raise ValueError("Immutable source commit required")
    name=bundle_name(args.model,args.stage,args.campaign,args.sequence)
    if store.find(name) or not store.find("storage-proof-v1.zip"):
        raise ValueError("Checkpoint exists or private storage proof missing")
    input_hash=store.get(f"input-{args.stage}.zip",root/"input.zip")
    safe_extract(root/"input.zip",root/"input")
    identity=restore_input(root/"input",root/"verified",args.stage)
    previous=None
    if args.sequence>1:
        previous=store.get(bundle_name(args.model,args.stage,args.campaign,args.sequence-1),root/"previous.zip")
        scratch_progress_gate(store,args,root,input_hash,identity["dev_sha256"],previous)
        unpack_checkpoint(root/"previous.zip",root/"prior",{
            "model":args.model,"stage":args.stage,"campaign":args.campaign,"sequence":args.sequence-1,
            "input_sha256":input_hash,"dev_sha256":identity["dev_sha256"]})
    config={"model":args.model,"stage":args.stage,"campaign":args.campaign,"sequence":args.sequence,
            "commit":args.commit,"mode":args.device,"input_sha256":input_hash,"parent_sha256":previous,
            "sites":args.sites,"rank":args.rank,"batch":args.batch,"revision":args.revision}
    if args.model!="scratch" and not COMMIT.fullmatch(args.revision):
        raise ValueError("Pin PUBLIC Hugging Face model revision before launching")
    (root/"config.json").write_text(json.dumps(config,sort_keys=True))
    source_bundle(root/"source.zip")
    # Confirm all previous inputs and storage before creating the costly/limited runtime.
    report=colab(lambda mcp,runtime,mode: remote_train(mcp,runtime,mode,root,config,previous),args.device)
    meta=unpack_checkpoint(root/"result.zip",root/"verified_checkpoint",{
        "model":args.model,"stage":args.stage,"campaign":args.campaign,"sequence":args.sequence,
        "commit":args.commit,"device":args.device,"input_sha256":input_hash,
        "dev_sha256":identity["dev_sha256"],"parent_sha256":previous})
    store.put(name,root/"result.zip")
    return {"model":args.model,"stage":args.stage,"sequence":args.sequence,
            "training_seconds":meta["training_seconds"],"private_checkpoint_readback":True,
            "runtime_cleanup":report["cleanup"],"not_a_deployment_approval":True}


def evaluate(store,args,root):
    """Use one CPU, fixed train/dev identity; aggregate reports only in storage."""
    if not COMMIT.fullmatch(args.commit):
        raise ValueError("Immutable evaluator commit required")
    name=bundle_name(args.model,args.stage,args.campaign,args.sequence)
    evaluation=bundle_name(args.model,args.stage,args.campaign,args.sequence,"eval")
    if store.find(evaluation):
        raise ValueError("Immutable evaluation exists; do not overwrite")
    input_hash=store.get(f"input-{args.stage}.zip",root/"input.zip")
    checkpoint_hash=store.get(name,root/"checkpoint.zip")
    safe_extract(root/"input.zip",root/"input")
    identity=restore_input(root/"input",root/"data",args.stage)
    meta=unpack_checkpoint(root/"checkpoint.zip",root/"checkpoint",{
        "model":args.model,"stage":args.stage,"campaign":args.campaign,"sequence":args.sequence,
        "input_sha256":input_hash,"dev_sha256":identity["dev_sha256"]})
    common=["--data",str(root/"data"),"--output",str(root/"checkpoint"),"--threads","2"]
    if args.model=="scratch":
        command=[str(ROOT/"rioplatense_scratch.py"),"--mode","evaluate","--stage",args.stage,"--device","cpu",*common]
    else:
        if not args.upstream:
            raise ValueError("Pinned upstream Moonshine checkout required")
        command=[str(ROOT/"rioplatense_free.py"),"--mode","evaluate","--size",args.model,
                 "--upstream",str(args.upstream),"--work",str(root/"work"),"--budget-minutes","90",*common]
    with (root/"eval.log").open("wb") as log:
        subprocess.run([sys.executable,*command],stdout=log,stderr=log,check=True,timeout=5400)
    if args.model=="scratch":
        matches=list((root/"checkpoint").glob("dev-*.json"))
        if len(matches)!=1:
            raise ValueError("Missing single Scratch score")
        rec=json.loads(matches[0].read_text())
        metrics=rec["dev"]["common-voice-dev"]
        if rec["identity"]["checkpoint_sha256"]!=meta["files"]["training.pt"] or metrics["errors"] or not metrics["n"]:
            raise ValueError("Invalid Scratch dev report")
        result={"candidate":metrics,"eligible_for_further_testing":False,
                "reasons":["research-only-scratch"]}
    else:
        matches=list((root/"checkpoint"/"free-eval").glob("session-*/summary.json"))
        if len(matches)!=1:
            raise ValueError("Missing same-session Moonshine paired comparison")
        rec=json.loads(matches[0].read_text())
        if rec["dev_sha256"]!=identity["dev_sha256"] or set(rec["comparisons"])!={args.stage}:
            raise ValueError("Different validation set or incomplete comparison")
        result=rec["comparisons"][args.stage]
    report={"schema":1,"model":args.model,"stage":args.stage,"sequence":args.sequence,
            "dev_sha256":identity["dev_sha256"],"checkpoint_sha256":checkpoint_hash,
            "input_sha256":input_hash,"campaign":args.campaign,
            "evaluator_commit":args.commit,"training_seconds":meta["training_seconds"],
            "comparison":result,"not_a_deployment_approval":True}
    clean=root/"report"
    clean.mkdir()
    (clean/"summary.json").write_text(json.dumps(report,allow_nan=False))
    make_zip(clean,root/"eval.zip")
    store.put(evaluation,root/"eval.zip")
    # Only aggregate performance metrics; no IDs, reference text, or private paths.
    return {"model":args.model,"stage":args.stage,"sequence":args.sequence,
            "comparison":result,"private_evaluation_readback":True,"not_a_deployment_approval":True}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("transfer","storage","publish-input","train","evaluate"),required=True)
    p.add_argument("--model",choices=SIZES,default="scratch")
    p.add_argument("--stage",choices=STAGES,default="1h")
    p.add_argument("--device",choices=("cpu","t4"),default="cpu")
    p.add_argument("--campaign",default="rioplatense-v2")
    p.add_argument("--sequence",type=int,default=1)
    p.add_argument("--commit",default="")
    p.add_argument("--revision",default="")
    p.add_argument("--sites",choices=("encoder","decoder","both"),default="encoder")
    p.add_argument("--rank",type=int,choices=(4,8),default=4)
    p.add_argument("--batch",type=int,choices=(4,8,16),default=8)
    p.add_argument("--upstream",type=Path)
    p.add_argument("--input-dir",type=Path)
    a=p.parse_args()
    try:
        with tempfile.TemporaryDirectory(prefix="voxbridge-remote-") as tmp:
            root=Path(tmp)
            if a.mode=="transfer":
                result=colab(transfer_smoke,"cpu")
            else:
                store=storage()
                result={"storage":proof,"publish-input":lambda s,r:publish_input(s,a,r),
                        "train":lambda s,r:train(s,a,r),"evaluate":lambda s,r:evaluate(s,a,r)}[a.mode](store,root)
            print(json.dumps(result,allow_nan=False))
        return 0
    except lifecycle.Refused as exc:
        print(str(exc),file=sys.stderr)
    except Exception as exc:
        # No exception bodies, connection URLs, storage IDs or secret values.
        print(f"Remote campaign stopped ({type(exc).__name__}); no automatic retry.",file=sys.stderr)
    return 1


if __name__=="__main__":
    def interrupted(signum,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    raise SystemExit(main())
