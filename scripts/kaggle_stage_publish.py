"""Copy one verified, owner-approved Common Voice train/dev stage privately
from Drive into Kaggle. No GPU/session launch and no public/overwrite flag."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

from colab_remote_training import storage
from colab_runtime_smoke import Refused
from kaggle_rioplatense_data import STAGES, ARCHIVE, RECEIPT, safe_extract, restore_input
from kaggle_rioplatense_dispatch import command, safe_diagnostic


def dataset_state(ref,cli=command):
    p=cli("datasets","status",ref)
    if p.returncode:
        msg=p.stdout+"\n"+p.stderr
        if re.search(r"(?i)(?:\b404\b.{0,80}\bnot found\b|\bnot found\b.{0,80}\b404\b)",msg):
            return "missing"
        safe_diagnostic(p)
        raise Refused("Kaggle dataset status not confirmed; no mutation")
    out=p.stdout.strip().lower()
    if re.search(r"\bready\b",out) and not re.search(r"\bnot\s+ready\b",out):
        return "ready"
    return "pending"


def publish(store,root,owner,stage,cli=command):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,63}",owner) or stage not in STAGES:
        raise ValueError("Invalid Kaggle stage identity")
    ref=f"{owner}/voxbridge-rioplatense-{stage}"
    status=dataset_state(ref,cli)
    if status=="ready":
        return {"stage":stage,"already_ready":True,"no_training":True}
    if status!="missing":
        raise Refused("Existing or pending dataset; no overwrite")
    store.get(f"input-{stage}.zip",root/"input.zip")
    safe_extract(root/"input.zip",root/"input")
    if {p.name for p in (root/"input").iterdir()}!={ARCHIVE,RECEIPT}:
        raise ValueError("Unexpected private stage bundle")
    restore_input(root/"input",root/"verified",stage)
    target=root/"dataset"
    target.mkdir()
    for name in (ARCHIVE,RECEIPT):
        shutil.copy2(root/"input"/name,target/name)
    (target/"dataset-metadata.json").write_text(json.dumps({"id":ref,
        "title":f"VoxBridge Rioplatense {stage}","licenses":[{"name":"CC0-1.0"}]}))
    # One private create through the existing official CLI; never update,
    # expose to the public, or retry an ambiguous submission.
    p=cli("datasets","create","-p",target)
    if p.returncode:
        safe_diagnostic(p)
        raise Refused("Kaggle private dataset submission was unsuccessful or ambiguous")
    for _ in range(20):
        if dataset_state(ref,cli)=="ready":
            return {"stage":stage,"private_input_ready":True,"no_training":True}
        time.sleep(15)
    raise Refused("Dataset processing not yet confirmed; inspect, do not recreate")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--owner",required=True)
    p.add_argument("--stage",choices=STAGES,required=True)
    args=p.parse_args()
    try:
        with tempfile.TemporaryDirectory(prefix="voxbridge-kaggle-input-") as tmp:
            print(json.dumps(publish(storage(),Path(tmp),args.owner,args.stage)))
        return 0
    except Refused as exc:
        print(str(exc),file=sys.stderr)
    except Exception as exc:
        print(f"Private stage publish stopped ({type(exc).__name__}); no retry.",file=sys.stderr)
    return 1

if __name__=="__main__":
    raise SystemExit(main())
