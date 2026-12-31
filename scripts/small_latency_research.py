"""Same-CPU streaming chunk/update cadence study; no release or paid service."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import random
import tempfile
import time

from asr_research import aggregate
from colab_remote_training import storage
from colab_remote_worker import unpack_checkpoint
from evaluate_rioplatense import configure_cpu, cv_clips, export_runtime, json_write
from kaggle_rioplatense_data import safe_extract, restore_input
from local_streaming_asr import Moonshine, replay, summarize
from small_scale_research import REVISION, INCUMBENT, INCUMBENT_COMMIT
from small_tuning_research import free_confirmed

CONFIGS = {
    "default": (100,.2),
    "chunk50-update100": (50,.1),
    "chunk100-update100": (100,.1),
    "chunk200-update200": (200,.2),
}
SAMPLE_COUNT = 100
PACED_COUNT = 20


def score(runtime, clips, config, *, paced=False):
    chunk, interval = CONFIGS[config]
    engine = Moonshine("es","small",runtime,update_interval=interval)
    rows = []
    try:
        replay(engine, bytes(16000), chunk_ms=chunk)
        for sample, pcm in clips:
            rows.append({"sample":sample, **replay(engine,pcm,paced=paced,chunk_ms=chunk)})
    finally:
        engine.close()
    m = summarize(rows)
    result = aggregate(m)
    result["p95_first_partial_ms"] = (m["first_partial_after_clip_ms"] or {}).get("p95_ms")
    result["p95_all_text_ms"] = (m["all_text_after_clip_ms"] or {}).get("p95_ms")
    result["partial_revisions"] = sum(r["partial_revisions"] for r in rows)
    if m["errors"] or m["n"] != len(clips):
        raise ValueError("Incomplete streaming latency score")
    return result


def speed_gate(base, cand):
    a, b = base["p95_first_final_ms"], cand["p95_first_final_ms"]
    why = []
    if base["n"] != cand["n"] or not base["n"] or cand["errors"] or cand["nonempty"] < base["nonempty"]:
        why.append("coverage")
    if cand["wer_pct"] > base["wer_pct"] + .15:
        why.append("wer")
    if cand["critical_lexical_mismatches"] > base["critical_lexical_mismatches"]:
        why.append("critical")
    if cand["final_within_700ms"] < base["final_within_700ms"]:
        why.append("final-700ms-coverage")
    if a is None or b is None or a <= 0 or b > min(700,.9*a):
        why.append("first-final-speed")
    if (cand["p95_all_text_ms"] is None or base["p95_all_text_ms"] is None or
        cand["p95_all_text_ms"] > base["p95_all_text_ms"] + 50):
        why.append("all-text-latency")
    if (cand["rtf_p95"] is None or base["rtf_p95"] is None or
        cand["rtf_p95"] > min(1,1.1*base["rtf_p95"])):
        why.append("rtf")
    return {"pass":not why,"reasons":why, "p95_gain_ms":None if a is None or b is None else round(a-b,3)}


def run(root, args, public, progress):
    from moonshine_voice import ModelArch, get_model_for_language
    progress("private-input")
    store=storage()
    store.get("input-1h.zip",root/"input.zip")
    safe_extract(root/"input.zip",root/"input")
    identity=restore_input(root/"input",root/"data","1h")
    store.get(INCUMBENT,root/"incumbent.zip")
    inc=root/"incumbent"
    unpack_checkpoint(root/"incumbent.zip",inc,{"model":"small","stage":"1h","sequence":1,
        "campaign":"asr-research-v2","commit":INCUMBENT_COMMIT,"dev_sha256":identity["dev_sha256"]})
    if json.loads((inc/"1h/complete.json").read_text())["settings"]["revision"] != REVISION:
        raise ValueError("Incumbent revision mismatch")
    published,arch=get_model_for_language("es",ModelArch.SMALL_STREAMING)
    if arch != ModelArch.SMALL_STREAMING:
        raise ValueError("Wrong architecture")
    progress("export")
    runtime=export_runtime(inc/"1h/adapted",Path(published)/"tokenizer.bin",root/"export",args.upstream,root/"work")
    clips=list(cv_clips(root/"data/manifests/dev.jsonl"))
    if len(clips)<SAMPLE_COUNT:
        raise ValueError("Insufficient dev clips")
    random.Random(20261227).shuffle(clips)
    clips=clips[:SAMPLE_COUNT]
    public["configs"]={k:{"chunk_ms":v[0],"update_ms":int(v[1]*1000)} for k,v in CONFIGS.items()}
    public["repeats"]=[]
    for i,order in enumerate((list(CONFIGS),list(reversed(CONFIGS))),1):
        progress(f"unpaced-{i}")
        scores={k:score(runtime,clips,k) for k in order}
        public["repeats"].append({"metrics":scores,"gates":{k:speed_gate(scores["default"],scores[k])
             for k in CONFIGS if k!="default"}})
        progress(f"unpaced-{i}")
    eligible=[k for k in CONFIGS if k!="default" and all(r["gates"][k]["pass"] for r in public["repeats"])]
    if eligible:
        best=min(eligible,key=lambda k:sum(r["metrics"][k]["p95_first_final_ms"] for r in public["repeats"]))
        progress("paced-confirmation")
        # Same capture-clock subset and opposite order; only exploratory confirmation.
        public["paced"]=[]
        for order in (("default",best),(best,"default")):
            scores={k:score(runtime,clips[:PACED_COUNT],k,paced=True) for k in order}
            public["paced"].append({"candidate":best,"metrics":scores,"gate":speed_gate(scores["default"],scores[best])})
            progress("paced-confirmation")
    public["eligible_unpaced"]=eligible
    public["paced_confirmed"]=bool(public.get("paced")) and all(r["gate"]["pass"] for r in public["paced"])
    public["status"]="complete"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream",type=Path,required=True)
    p.add_argument("--metrics-output",type=Path,required=True)
    args=p.parse_args()
    started=time.monotonic()
    public={"schema":1,"arm":"latency","status":"in-progress","phase":"preflight","not_a_deployment_approval":True}
    def progress(phase):
        public.update(phase=phase,wall_seconds=round(time.monotonic()-started,3))
        json_write(args.metrics_output,public)
    try:
        free_confirmed()
        configure_cpu(2)
        with tempfile.TemporaryDirectory(prefix="voxbridge-small-latency-") as tmp:
            run(Path(tmp),args,public,progress)
    except Exception as exc:
        public.update(status="error",error_type=type(exc).__name__)
    progress(public["phase"])
    return int(public["status"]!="complete")


if __name__=="__main__":
    raise SystemExit(main())
