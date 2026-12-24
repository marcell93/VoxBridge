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

import numpy as np

from colab_remote_training import colab, storage, ROOT, REMOTE, CAMPAIGN, COMMIT
from colab_runtime_smoke import Refused
from colab_remote_worker import make_zip
from colab_transfer import RuntimeFiles, digest, execute
from kaggle_rioplatense_data import safe_extract, restore_input
import kaggle_rioplatense_dispatch as kaggle
import rioplatense_federated as fed

MODULES = ("rioplatense_federated", "colab_remote_worker", "colab_transfer",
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
    dataset = f"{owner}/voxbridge-rioplatense-1h"
    if os.environ.get("KAGGLE_TRAINING_ENABLED") == "true":
        raise Refused("Disable the separate Kaggle scheduler before a federated run")
    for slot in kaggle.SLOTS:
        if kaggle.status(f"{owner}/voxbridge-scratch-rioplatense-1h-{slot}", cli) in kaggle.ACTIVE:
            raise Refused("Existing Kaggle training active; no additional launch")
    if kaggle.status(ref, cli) != "missing":
        raise Refused("Kaggle round already exists; inspect it, do not overwrite")
    dataset_status = cli("datasets", "status", dataset)
    if dataset_status.returncode or not re.search(r"\bready\b", dataset_status.stdout, re.I):
        raise Refused("Kaggle dataset access not confirmed")
    # Require explicit permission to create before any actual run; no retries.
    return ref, dataset


def build_kernel(kernel, config, ref, dataset, parent):
    kernel.mkdir()
    encoded = {m+".py":base64.b64encode((ROOT/(m+".py")).read_bytes()).decode() for m in MODULES}
    # Private notebook source carries only bounded global parameters and code,
    # never credentials, audio, transcripts or held-out test data.
    checkpoint = base64.b64encode(parent.read_bytes()).decode()
    source = ("import base64,sys,tempfile\nfrom pathlib import Path\n"
              f"FILES={encoded!r}\nCONFIG={config!r}\nPARENT={checkpoint!r}\n"
              "with tempfile.TemporaryDirectory(prefix='voxbridge-fed-') as d:\n"
              "    root=Path(d)\n"
              "    for name,payload in FILES.items(): (root/name).write_bytes(base64.b64decode(payload))\n"
              "    sys.path.insert(0,d)\n"
              "    from rioplatense_federated import initial,read_state,run_worker\n"
              "    (root/'parent.npz').write_bytes(base64.b64decode(PARENT))\n"
              "    parent=read_state(root/'parent.npz',initial())\n"
              "    run_worker(Path('/kaggle/input'),root,CONFIG,'b',parent,Path('/kaggle/working/update.zip'))\n")
    if len(source.encode()) > 3*1024**2:
        raise ValueError("Private notebook source size bound exceeded")
    (kernel/"kernel.py").write_text(source)
    (kernel/"kernel-metadata.json").write_text(json.dumps({
        "id":ref,"title":ref.split("/")[1].replace("-"," "),"code_file":"kernel.py",
        "language":"python","kernel_type":"script","is_private":"true","enable_gpu":"false",
        "enable_internet":"false","dataset_sources":[dataset],"competition_sources":[],
        "kernel_sources":[],"model_sources":[]}))


def kaggle_worker(root, config, ref, dataset, cli=kaggle.command):
    build_kernel(root/"kernel", config, ref, dataset, root/"parent.npz")
    result = cli("kernels", "push", "-p", root/"kernel", "--timeout", 1000)
    if result.returncode:
        kaggle.safe_diagnostic(result)
        raise Refused("Kaggle submission unsuccessful or ambiguous; no retry")
    deadline = time.monotonic()+900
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
    current = prev["dev"]["candidate"]
    if current["errors"] or current["n"] <= 0 or not math_isfinite(current["wer_pct"]):
        raise ValueError("Previous validation not verified")
    if current["wer_pct"] < 5 and current["nonempty"] == current["n"]:
        raise Refused("Dev target reached; review separately")
    if args.sequence > 4:
        # Deliberately require manual research review after four bounded rounds.
        raise Refused("Initial four-round research budget exhausted")
    return weights


def math_isfinite(value):
    return isinstance(value,(int,float)) and np.isfinite(value)


def run(store, args, root):
    if os.environ.get("COLAB_FREE_CONFIRMED") != "true" or os.environ.get("COLAB_REAL_TRAINING_CONFIRMED") != "true":
        raise Refused("Explicit free-only and training confirmations required")
    if not COMMIT.fullmatch(args.commit):
        raise ValueError("Immutable commit required")
    name = bundle(args.campaign, args.sequence)
    marker = bundle(args.campaign, args.sequence, "fed-attempt")
    if store.find(name) or store.find(marker) or not store.find("storage-proof-v1.zip"):
        raise Refused("Existing round/attempt or missing storage proof; no automatic retry")
    store.get("input-1h.zip", root/"input.zip")
    safe_extract(root/"input.zip", root/"input")
    identity = restore_input(root/"input", root/"verified", fed.STAGE)
    parent = restore_parent(store, root, args, identity, fed.initial())
    providers = {"a":"colab-cpu", "b":"kaggle-cpu" if args.mode=="kaggle" else "github-cpu"}
    config = fed.plan(root/"verified", identity, args.campaign, args.sequence, args.commit, parent, providers)
    (root/"config.json").write_text(json.dumps(config, sort_keys=True))
    np.savez(root/"parent.npz", **parent)
    srczip(root/"source.zip")
    if args.mode == "kaggle":
        if not os.environ.get("KAGGLE_API_TOKEN"):
            raise Refused("Kaggle token not configured")
        ref, dataset = kaggle_preflight(args.owner, config)
    # Fail closed after any attempted provisioning.
    (root/"attempt").mkdir()
    shutil.copy2(root/"config.json", root/"attempt"/"config.json")
    make_zip(root/"attempt", root/"attempt.zip")
    store.put(marker, root/"attempt.zip")
    before = time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = []
        # Start the other worker only once the Colab VM received verified data.
        def ready():
            pending.append(pool.submit(kaggle_worker, root, config, ref, dataset)
                           if args.mode == "kaggle" else pool.submit(local_worker, root))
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
    dev = fed.evaluate_pair(root/"verified",parent,combined)
    # Matched two-epoch single-machine control; optimizer trajectory differs.
    examples, counts = fed.prepare_features(root/"verified"/"manifests/train-1h.jsonl")
    if counts["clips"] != ra["counts"]["clips"]+rb["counts"]["clips"]:
        raise ValueError("Shards lost or duplicated feasible clips")
    t = time.monotonic()
    serial, losses = fed.train_arrays(parent,examples)
    serial_seconds = time.monotonic()-t
    control = fed.evaluate_pair(root/"verified",parent,serial)["candidate"]
    summary = {"config":config,"global_sha256":fed.fingerprint(combined),"workers":[ra,rb],
               "distributed_wall_seconds":distributed_seconds,"training_overlap_seconds_estimate":overlap,
               "observed_parallel_training":overlap>5,"serial_training_seconds":serial_seconds,
               "serial_dev":control,"serial_losses":losses,"dev":dev,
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
            "private_global_readback":True,"runtime_cleanup":lifecycle["cleanup"],
            "not_a_deployment_approval":True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("local","kaggle"),required=True)
    p.add_argument("--campaign",default="fedavg-v1")
    p.add_argument("--sequence",type=int,default=1)
    p.add_argument("--owner",default="marcellcalero")
    p.add_argument("--commit",required=True)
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
