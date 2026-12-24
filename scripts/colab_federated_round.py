"""One explicit free-only federated round, with private immutable checkpoints."""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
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
import zlib

import numpy as np

from colab_remote_training import colab, storage, ROOT, REMOTE, CAMPAIGN, COMMIT
from colab_runtime_smoke import Refused
from colab_remote_worker import make_zip
from colab_transfer import RuntimeFiles, digest, execute
from kaggle_rioplatense_data import safe_extract, restore_input
import kaggle_rioplatense_dispatch as kaggle
import rioplatense_federated as fed
import rioplatense_quality as quality
import rioplatense_quality_v3 as quality3
import colab_runtime_smoke as runtime_api
from kaggle_rioplatense_data import STAGES

MODULES = ("rioplatense_quality_v3", "rioplatense_quality", "rioplatense_federated", "colab_remote_worker", "colab_transfer",
           "colab_runtime_smoke", "kaggle_rioplatense_data", "rioplatense_drive",
           "reassemble_rioplatense_benchmark", "local_streaming_asr", "paired_corpus",
           "bench_speech", "evaluate_rioplatense", "train_rioplatense", "rioplatense_scratch")


def bundle(campaign, sequence, kind="federated"):
    if not CAMPAIGN.fullmatch(campaign) or not 1 <= sequence <= 50:
        raise ValueError("Invalid round identity")
    return f"{kind}-{campaign}-{sequence:03}.zip"


def srczip(path):
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for module in MODULES:
            name = module+".py"
            z.write(ROOT/name, name)


def local_worker(root):
    local = root/"local"
    local.mkdir()
    for name in ("input.zip","config.json","parent.npz"):
        shutil.copy2(root/name, local/name)
    with (local/"worker.log").open("wb") as log:
        subprocess.run([sys.executable, str(ROOT/"rioplatense_federated.py"), "--root", str(local),
                        "--shard", "b"], stdout=log, stderr=log, check=True, timeout=500)
    return local/"result.zip"


def colab_worker(mcp, runtime, mode, root, on_ready):
    fs = RuntimeFiles(mcp, runtime)
    fs.mkdir(REMOTE)
    names = ("input.zip", "source.zip", "config.json", "parent.npz")
    for name in names:
        fs.upload(root/name, REMOTE+"/"+name)
    hashes = {name:digest(root/name) for name in names}
    rec = execute(mcp, runtime, f"""
import hashlib,json,subprocess,sys,zipfile
from pathlib import Path
p=Path('/{REMOTE}')
for name, expected in {hashes!r}.items():
    with (p/name).open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==expected
with zipfile.ZipFile(p/'source.zip') as z:
    assert set(z.namelist())=={set(m+".py" for m in MODULES)!r}
    z.extractall(p/'scripts')
print('VOXBRIDGE_REMOTE:'+json.dumps({{'ready':True}}))
""", timeout=120)
    if rec != {"ready": True}:
        raise Refused("Remote source/input verification not confirmed")
    on_ready()
    rec = execute(mcp, runtime, f"""
import json,subprocess,sys
from pathlib import Path
p=Path('/{REMOTE}')
r=subprocess.run([sys.executable,str(p/'scripts'/'rioplatense_federated.py'),'--root',str(p),'--shard','a'],capture_output=True,text=True,timeout=500)
assert r.returncode==0
lines=[line for line in r.stdout.splitlines() if line.startswith('VOXBRIDGE_REMOTE:')]
assert len(lines)==1
print(lines[0])
""", timeout=550)
    if not 0 < rec["bytes"] <= fed.MAX_UPDATE:
        raise ValueError("Remote artifact exceeds bound")
    fs = RuntimeFiles(mcp, runtime)
    fs.download(REMOTE+"/result.zip", root/"colab.zip", size=rec["bytes"], sha256=rec["sha256"])
    return {"remote_update_downloaded": True}


def kaggle_preflight(owner, config, cli=kaggle.command):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,63}", owner):
        raise ValueError("Invalid Kaggle owner")
    ref = f"{owner}/voxbridge-fed-{config['campaign']}-{config['round']:03}"
    dataset = f"{owner}/voxbridge-rioplatense-{config.get('stage','1h')}"
    if os.environ.get("KAGGLE_TRAINING_ENABLED") == "true":
        raise Refused("Disable the separate Kaggle scheduler before a federated run")
    for slot in kaggle.SLOTS:
        if kaggle.status(f"{owner}/voxbridge-scratch-rioplatense-{config.get('stage','1h')}-{slot}", cli) in kaggle.ACTIVE:
            raise Refused("Existing Kaggle training active; no additional launch")
    if kaggle.status(ref, cli) != "missing":
        raise Refused("Kaggle round already exists; inspect it, do not overwrite")
    dataset_status = cli("datasets", "status", dataset)
    if dataset_status.returncode or not re.search(r"\bready\b", dataset_status.stdout, re.I):
        raise Refused("Kaggle dataset access not confirmed")
    # Require explicit permission to create before any actual run; no retries.
    return ref, dataset


# Kaggle notebook source has a documented/community-reported ~1 MB bound.
# Reserve headroom for encoding/wrappers; fail before provisioning.
KAGGLE_SOURCE_LIMIT = 900_000


def build_kernel(kernel, config, ref, dataset, parent):
    recipe=config.get("recipe","legacy")
    template = fed.initial(recipe)
    weights = fed.read_state(parent, template)
    expected = config["parent_sha256"]
    if fed.fingerprint(weights) != expected:
        raise ValueError("Kaggle parent fingerprint mismatch")
    encoded = {m+".py":base64.b64encode(zlib.compress((ROOT/(m+".py")).read_bytes(),9)).decode() for m in MODULES}
    # Round 1 uses the same deterministic initializer on each worker.
    # Do not inline its ~850 kB uncompressed checkpoint unnecessarily.
    # Later-round parent transport is allowed only if the complete source
    # fits the conservative cap; otherwise require a separate private handoff.
    if config["round"] == 1:
        if fed.fingerprint(template) != expected:
            raise ValueError("Round 1 parent is not deterministic initialization")
        checkpoint = None
    elif recipe!="legacy":
        # Round 2+ uses explicit, exactly representable float16 transport.
        checkpoint=base64.b64encode(fed.transport_bytes(weights)).decode()
    else:
        checkpoint = base64.b64encode(zlib.compress(parent.read_bytes(),9)).decode()
    source = ("import base64,sys,tempfile,zlib\nfrom pathlib import Path\n"
              f"FILES={encoded!r}\nCONFIG={config!r}\nPARENT={checkpoint!r}\n"
              "with tempfile.TemporaryDirectory(prefix='voxbridge-fed-') as d:\n"
              "    root=Path(d)\n"
              "    for name,payload in FILES.items(): (root/name).write_bytes(zlib.decompress(base64.b64decode(payload)))\n"
              "    sys.path.insert(0,d)\n"
              "    from rioplatense_federated import initial,read_state,read_transport,run_worker,fingerprint\n"
              "    parent=initial(CONFIG.get('recipe','legacy'))\n"
              "    if PARENT is not None:\n"
              "        payload=base64.b64decode(PARENT)\n"
              "        compact=CONFIG.get('recipe','legacy')!='legacy'\n"
              "        (root/'parent.npz').write_bytes(payload if compact else zlib.decompress(payload))\n"
              "        parent=(read_transport if compact else read_state)(root/'parent.npz',parent)\n"
              "    if fingerprint(parent)!=CONFIG['parent_sha256']: raise ValueError('Kaggle parent fingerprint mismatch')\n"
              "    run_worker(Path('/kaggle/input'),root,CONFIG,'b',parent,Path('/kaggle/working/update.zip'))\n")
    size = len(source.encode())
    if size > KAGGLE_SOURCE_LIMIT:
        raise Refused("Private Kaggle notebook exceeds safe source bound; use a verified private checkpoint handoff")
    kernel.mkdir()
    (kernel/"kernel.py").write_text(source)
    (kernel/"kernel-metadata.json").write_text(json.dumps({
        "id":ref,"title":ref.split("/")[1].replace("-"," "),"code_file":"kernel.py",
        "language":"python","kernel_type":"script","is_private":"true","enable_gpu":"false",
        "enable_internet":"false","dataset_sources":[dataset],"competition_sources":[],
        "kernel_sources":[],"model_sources":[]}))
    return size


def submit_kaggle(root,cli=kaggle.command):
    # Package was validated before any provisioning. Never rebuild after a
    # failed submission or attempt a silent retry.
    if not (root/"kernel/kernel.py").is_file():
        raise Refused("Kaggle source was not prepared")
    result = cli("kernels", "push", "-p", root/"kernel", "--timeout", 1000)
    if result.returncode:
        kaggle.safe_diagnostic(result)
        raise Refused("Kaggle submission unsuccessful or ambiguous; no retry")
    return True


def wait_kaggle_running(ref,cli=kaggle.command,seconds=540):
    deadline=time.monotonic()+seconds
    while time.monotonic()<deadline:
        status=kaggle.status(ref,cli)
        if status=="running":
            return
        if status not in kaggle.ACTIVE:
            raise Refused("Kaggle did not remain active before Colab launch; inspect, no retry")
        time.sleep(10)
    raise Refused("Kaggle did not start within queue budget; no Colab launch")


def confirm_colab_available():
    # Read-only subscription/eligibility/inventory preflight before Kaggle
    # submission; colab() validates again immediately before provisioning.
    token=runtime_api.refresh(json.loads(os.environ["COLAB_EXEC_OAUTH_JSON"]))
    mcp=runtime_api.Mcp(token)
    mcp.connect()
    runtime_api.preflight(runtime_api.Api(token),mcp,"cpu")


def kaggle_worker(root, config, ref, dataset, cli=kaggle.command, submitted=False):
    if not submitted:
        submit_kaggle(root,cli)
    deadline = time.monotonic()+1200
    while time.monotonic() < deadline:
        status = kaggle.status(ref, cli)
        if status == kaggle.SUCCESS:
            out = root/"kaggle-output"
            out.mkdir()
            if cli("kernels","output",ref,"-p",out,"--file-pattern",r"^update\.zip$").returncode:
                raise Refused("Kaggle update not available")
            path = out/"update.zip"
            if not path.is_file() or path.stat().st_size > fed.MAX_UPDATE:
                raise Refused("Missing or oversized Kaggle update")
            return path
        if status not in kaggle.ACTIVE:
            raise Refused("Kaggle round not active or complete; inspect state")
        time.sleep(15)
    raise Refused("Kaggle round exceeded polling budget; inspect notebook, no retry")


def restore_parent(store, root, args, identity, template):
    if args.sequence == 1:
        return template
    file = root/"previous.zip"
    store.get(bundle(args.campaign, args.sequence-1), file)
    safe_extract(file, root/"previous", limit=2*fed.MAX_UPDATE)
    prev = json.loads((root/"previous"/"summary.json").read_text())
    cfg = prev["config"]
    weights = fed.read_state(root/"previous"/"global.npz", template)
    if (cfg["campaign"] != args.campaign or cfg["round"] != args.sequence-1
            or cfg["stage_sha256"] != identity["stage_sha256"] or cfg["dev_sha256"] != identity["dev_sha256"]
            or prev["global_sha256"] != fed.fingerprint(weights)
            or prev["not_a_deployment_approval"] is not True):
        raise ValueError("Previous global checkpoint invalid")
    if (cfg.get("recipe","legacy")!=args.recipe or cfg["stage"]!=args.stage
            or cfg["local_epochs"]!=args.epochs
            or (args.recipe!="legacy" and cfg.get("recipe_sha256")!=digest(Path(fed.quality_recipe(args.recipe).__file__)))):
        raise Refused("Different round recipe; use a reviewed experiment, not a mismatched parent")
    current = prev["dev"]["candidate"]
    if current["errors"] or current["n"] <= 0 or not math_isfinite(current["wer_pct"]):
        raise ValueError("Previous validation not verified")
    if current["wer_pct"] < 5 and current["nonempty"] == current["n"]:
        raise Refused("Dev target reached; review separately")
    if args.recipe!="legacy" and not prev.get("compact_transport_validated"):
        raise Refused("Previous candidate did not validate compact transport")
    if args.recipe!="legacy" and (not fed.quality_recipe(args.recipe).research_eligible(current) or current["wer_pct"]>95.):
        raise Refused("Previous round has inadequate coverage or WER; review before further compute")
    if args.sequence > 4:
        # Deliberately require manual research review after four bounded rounds.
        raise Refused("Initial four-round research budget exhausted")
    return weights


def math_isfinite(value):
    return isinstance(value,(int,float)) and np.isfinite(value)


def select_attempt(store, campaign, sequence, mode, retry):
    """No automatic retries. An explicitly authorized Kaggle retry gets its
    own immutable marker and is allowed only when the original was attempted,
    there is no completed round, and no retry marker already exists.
    """
    name = bundle(campaign, sequence)
    original = bundle(campaign, sequence, "fed-attempt")
    retry_marker = bundle(campaign, sequence, "fed-attempt-reviewed-retry")
    if store.find(name) or not store.find("storage-proof-v1.zip"):
        raise Refused("Existing completed round or missing storage proof")
    exists = bool(store.find(original))
    repeated = bool(store.find(retry_marker))
    if retry:
        if mode != "kaggle" or not exists or repeated:
            raise Refused("Reviewed Kaggle retry needs one original attempt and no previous retry")
        return name, retry_marker, original
    if exists or repeated:
        raise Refused("Existing attempt; no automatic retry")
    return name, original, None


def validate_retry_config(store, root, original, config):
    """Same exact model/data/shards and round; only transport code may change."""
    archive = root/"original-attempt.zip"
    store.get(original,archive)
    safe_extract(archive,root/"original-attempt",limit=128*1024)
    previous=json.loads((root/"original-attempt/config.json").read_text())
    if not COMMIT.fullmatch(previous.get("commit","")) or previous.get("commit")==config["commit"]:
        raise Refused("Retry requires a different reviewed source revision")
    if {k:v for k,v in previous.items() if k!="commit"} != {k:v for k,v in config.items() if k!="commit"}:
        raise Refused("Retry config does not match original experiment")


def verify_quality_pilot(store,root,args,identity):
    from quality_campaign import checkpoint_name, CHECKPOINT_LIMIT
    archive=root/"quality-proof.zip"
    store.get(checkpoint_name(args.quality_campaign,args.quality_epoch),archive)
    safe_extract(archive,root/"quality-proof",limit=CHECKPOINT_LIMIT)
    rec=json.loads((root/"quality-proof/summary.json").read_text())
    settings=rec["settings"]
    if (rec["epoch"]!=args.quality_epoch or settings["campaign"]!=args.quality_campaign
            or settings["recipe"]!=args.recipe or settings["recipe_sha256"]!=digest(Path(fed.quality_recipe(args.recipe).__file__))
            or settings["stage"]!=args.stage or settings["dev_sha256"]!=identity["dev_sha256"]
            or settings["stage_sha256"]!=identity["stage_sha256"]
            or digest(root/"quality-proof/training.pt")!=rec["checkpoint_sha256"]
            or rec["not_a_deployment_approval"] is not True
            or rec["history"][-1]["epoch"]!=args.quality_epoch
            or not quality.research_eligible(rec["history"][-1]["dev"])
            or rec["history"][-1]["dev"]["wer_pct"]>95.):
        raise Refused("Measured quality pilot has not passed coverage and WER gates")

def run(store, args, root):
    if os.environ.get("COLAB_FREE_CONFIRMED") != "true" or os.environ.get("COLAB_REAL_TRAINING_CONFIRMED") != "true":
        raise Refused("Explicit free-only and training confirmations required")
    if not COMMIT.fullmatch(args.commit):
        raise ValueError("Immutable commit required")
    name, marker, original = select_attempt(store,args.campaign,args.sequence,args.mode,args.retry_after_rejected_submission)
    fed.round_settings(args.recipe,args.stage,args.epochs)
    store.get(f"input-{args.stage}.zip", root/"input.zip")
    safe_extract(root/"input.zip", root/"input")
    identity = restore_input(root/"input", root/"verified", args.stage)
    parent = restore_parent(store, root, args, identity, fed.initial(args.recipe))
    providers = {"a":"colab-cpu", "b":"kaggle-cpu" if args.mode=="kaggle" else "github-cpu"}
    config = fed.plan(root/"verified", identity, args.campaign, args.sequence, args.commit, parent, providers,
                      args.recipe,args.stage,args.epochs)
    if original is not None:
        validate_retry_config(store,root,original,config)
    if args.recipe!="legacy":
        verify_quality_pilot(store,root,args,identity)
    (root/"config.json").write_text(json.dumps(config, sort_keys=True))
    np.savez(root/"parent.npz", **parent)
    srczip(root/"source.zip")
    if args.mode == "kaggle":
        if not os.environ.get("KAGGLE_API_TOKEN"):
            raise Refused("Kaggle token not configured")
        ref, dataset = kaggle_preflight(args.owner, config)
        size = build_kernel(root/"kernel",config,ref,dataset,root/"parent.npz")
        print(json.dumps({"kaggle_source_bytes":size,"source_limit_bytes":KAGGLE_SOURCE_LIMIT}))
    # Fail closed after any attempted provisioning.
    (root/"attempt").mkdir()
    shutil.copy2(root/"config.json", root/"attempt"/"config.json")
    make_zip(root/"attempt", root/"attempt.zip")
    store.put(marker, root/"attempt.zip")
    before = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = []
        aligned = args.mode=="kaggle" and args.recipe!="legacy"
        if aligned:
            # Queue the slow-starting provider first. Do not start Colab if
            # Kaggle fails/never runs, and do not create replacement notebooks.
            confirm_colab_available()
            submit_kaggle(root)
            wait_kaggle_running(ref)
            pending.append(pool.submit(kaggle_worker,root,config,ref,dataset,submitted=True))
        def ready():
            if not aligned:
                pending.append(pool.submit(kaggle_worker,root,config,ref,dataset)
                               if args.mode=="kaggle" else pool.submit(local_worker,root))
        lifecycle = colab(lambda m,r,d:colab_worker(m,r,d,root,ready), "cpu")
        if len(pending) != 1 or lifecycle.get("cleanup") != "delete-confirmed":
            raise Refused("Missing peer or runtime cleanup")
        peer = pending[0].result()
    distributed_seconds = time.monotonic()-before
    a, ra = fed.contribution(root/"colab.zip",root/"a",config,"a",parent)
    b, rb = fed.contribution(peer,root/"b",config,"b",parent)
    combined = fed.average([a,b],[ra["counts"]["clips"],rb["counts"]["clips"]],parent)
    if fed.fingerprint(combined) == config["parent_sha256"]:
        raise ValueError("Merged checkpoint did not change")
    raw_overlap = max(0.,min(ra["finished_unix"],rb["finished_unix"])-max(ra["started_unix"],rb["started_unix"]))
    overlap = min(raw_overlap, ra["training_seconds"], rb["training_seconds"])
    dev = fed.evaluate_pair(root/"verified",parent,combined,args.recipe)
    compact_valid=False
    compact_metrics=None
    if args.recipe!="legacy":
        compact=fed.transport_roundtrip(combined)
        compact_metrics=fed.evaluate_pair(root/"verified",parent,compact,args.recipe)["candidate"]
        full=dev["candidate"]
        compact_valid=(compact_metrics["wer_pct"]<=full["wer_pct"]+.1
                       and compact_metrics["nonempty"]>=full["nonempty"]
                       and compact_metrics["critical_lexical_mismatches"]<=full["critical_lexical_mismatches"])
        if compact_valid:
            combined=compact
            dev["candidate"]=compact_metrics
    # Matched two-epoch single-machine control; optimizer trajectory differs.
    examples, counts = fed.preparer(args.recipe)(root/"verified"/"manifests"/f"train-{args.stage}.jsonl")
    if counts["clips"] != ra["counts"]["clips"]+rb["counts"]["clips"]:
        raise ValueError("Shards lost or duplicated feasible clips")
    t = time.monotonic()
    serial, losses = fed.train_arrays(parent,examples,epochs=args.epochs,recipe=args.recipe,
                                      epoch_offset=(args.sequence-1)*args.epochs)
    serial_seconds = time.monotonic()-t
    control = fed.evaluate_pair(root/"verified",parent,serial,args.recipe)["candidate"]
    summary = {"config":config,"global_sha256":fed.fingerprint(combined),"workers":[ra,rb],
               "distributed_wall_seconds":distributed_seconds,"training_overlap_seconds_estimate":overlap,
               "observed_parallel_training":overlap>5,"serial_training_seconds":serial_seconds,
               "serial_dev":control,"serial_losses":losses,"dev":dev,
               "compact_transport_validated":compact_valid,"compact_dev":compact_metrics,
               "runtime_cleanup":lifecycle["cleanup"],"not_a_deployment_approval":True}
    clean = root/"aggregate"
    clean.mkdir()
    np.savez(clean/"global.npz",**combined)
    (clean/"summary.json").write_text(json.dumps(summary,allow_nan=False,sort_keys=True))
    make_zip(clean, root/"aggregate.zip")
    store.put(name,root/"aggregate.zip")
    # Aggregate metrics only, no file IDs, transcripts or model weights.
    return {"campaign":args.campaign,"round":args.sequence,"providers":providers,
            "shard_clips":[ra["counts"]["clips"],rb["counts"]["clips"]],
            "shard_audio_hours":[ra["counts"]["audio_hours"],rb["counts"]["audio_hours"]],
            "local_training_seconds":[ra["training_seconds"],rb["training_seconds"]],
            "local_losses":[ra["losses"],rb["losses"]],"distributed_wall_seconds":distributed_seconds,
            "training_overlap_seconds_estimate":overlap,"observed_parallel_training":overlap>5,
            "serial_training_seconds":serial_seconds,"serial_dev":control,"dev":dev,
            "recipe":args.recipe,"stage":args.stage,"epochs":args.epochs,
            "compact_transport_validated":compact_valid,
            "research_eligible":quality.research_eligible(dev["candidate"]) and dev["candidate"]["wer_pct"]<=95.,
            "private_global_readback":True,"runtime_cleanup":lifecycle["cleanup"],
            "not_a_deployment_approval":True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("local","kaggle"),required=True)
    p.add_argument("--campaign",default="fedavg-v1")
    p.add_argument("--sequence",type=int,default=1)
    p.add_argument("--owner",default="marcellcalero")
    p.add_argument("--commit",required=True)
    p.add_argument("--recipe",choices=("legacy",quality.RECIPE,quality3.RECIPE),default="legacy")
    p.add_argument("--stage",choices=STAGES,default="1h")
    p.add_argument("--epochs",type=int,default=2)
    p.add_argument("--quality-campaign",default="ctc-coverage-v2")
    p.add_argument("--quality-epoch",type=int,default=16)
    p.add_argument("--retry-after-rejected-submission",action="store_true",
                   help="Explicitly owner-reviewed one-time retry; same failed Kaggle round only")
    a = p.parse_args()
    try:
        with tempfile.TemporaryDirectory(prefix="voxbridge-fed-") as tmp:
            result = run(storage(),a,Path(tmp))
        print("VOXBRIDGE_FEDERATED:"+json.dumps(result,allow_nan=False))
        return 0
    except Refused as exc:
        print(str(exc),file=sys.stderr)
    except Exception as exc:
        print(f"Federated round stopped ({type(exc).__name__}); no automatic retry.",file=sys.stderr)
    return 1


if __name__ == "__main__":
    def interrupted(signum,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,interrupted)
    raise SystemExit(main())
