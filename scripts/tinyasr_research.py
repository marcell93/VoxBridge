"""Matched, private, CPU-only TinyASR vs verified Moonshine candidates."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re
import resource
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

from asr_research import aggregate
from evaluate_rioplatense import configure_cpu, cv_clips, export_runtime, json_write
from local_streaming_asr import Moonshine, replay, summarize
from small_scale_research import REVISION, gates
from small_tuning_research import free_confirmed
from small_v4_research import STAGE, prepare, restore_arm, repeated_gain
from tinyasr_native import TinyAsrNative, MODEL_SHA256, SOURCE_COMMIT
from train_rioplatense import BASES

V4_RUN = "52531372903-1"
V4_COMMIT = "d2e8c303ebba6889195020ccf18a289315141366"
MOON = ("base", "f-augment", "g-lrhalf", "j-f-low")
TINY = ("tinyasr-beam4", "tinyasr-beam1")
MODELS = MOON + TINY
THREADS = 2
PACED_N = 20
DEV_N = 266


def prepare_private(root, upstream):
    """Only this phase receives the existing dedicated Drive credential."""
    free_confirmed()
    from huggingface_hub import snapshot_download
    from moonshine_voice import ModelArch, get_model_for_language

    root.mkdir(parents=True, exist_ok=False)
    data, identity, input_sha = prepare(root)
    # Copy only the verified dev audio into the isolated evaluation root.
    dev = root/"dev"
    dev.mkdir()
    records = []
    for sample, pcm in cv_clips(data/"manifests/dev.jsonl"):
        key = hashlib.sha256(pcm).hexdigest()
        if sample["id"] != key:
            raise ValueError("Dev PCM identity differs")
        filename = key + ".pcm"
        path = dev/filename
        if path.exists():
            raise ValueError("Duplicate dev waveform")
        path.write_bytes(pcm)
        records.append({"sample": sample, "filename": filename})
    if len(records) != DEV_N:
        raise ValueError("Unexpected dev count")
    json_write(dev/"records.json", records)
    shutil.rmtree(data)
    base = Path(snapshot_download(BASES["small"], revision=REVISION,
        allow_patterns=["*.json","*.safetensors","*.model","*.txt","*.tiktoken"]))
    published, arch = get_model_for_language("es", ModelArch.SMALL_STREAMING)
    if arch != ModelArch.SMALL_STREAMING:
        raise ValueError("Wrong Moonshine architecture")
    tokenizer = Path(published)/"tokenizer.bin"
    export_runtime(base, tokenizer, root/"export-base", upstream, root/"export-work")
    for arm in MOON[1:]:
        path, _, rec = restore_arm(root, arm, SimpleNamespace(commit=V4_COMMIT,run_key=V4_RUN), identity,input_sha)
        if rec["summary"]["steps_run"] != rec["settings"]["steps_per_epoch"] * rec["settings"]["research"]["epochs_requested"]:
            raise ValueError("Incomplete training checkpoint")
        export_runtime(path/STAGE/"adapted", tokenizer, root/f"export-{arm}", upstream, root/"export-work")
        shutil.rmtree(root/arm)


def load_clips(root, paced):
    records = json.loads((root/"dev"/"records.json").read_text())
    if len(records) != DEV_N:
        raise ValueError("Unexpected dev count")
    if paced:
        records = random.Random(20261230).sample(records, PACED_N)
    clips = []
    for row in records:
        sample = row["sample"]
        key = sample["id"]
        if row["filename"] != key + ".pcm" or not re.fullmatch(r"[0-9a-f]{64}", key) or sample["source"] != "es":
            raise ValueError("Unexpected clip identity")
        pcm = (root/"dev"/row["filename"]).read_bytes()
        if hashlib.sha256(pcm).hexdigest() != key or not pcm or len(pcm) % 2:
            raise ValueError("Invalid replay waveform")
        clips.append((sample, pcm))
    return clips


def rss_kib():
    """Linux process resident set; not total host-wide memory."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1])
    raise ValueError("No process RSS")


def size_bytes(directory):
    return sum(p.stat().st_size for p in Path(directory).rglob("*") if p.is_file())


def timed_gate(base, candidate, gain):
    """Separate accuracy improvement from a speed/non-inferiority trade-off.

    Gain is base WER minus candidate WER, in percentage points. Positive is
    good; the lower paired CI must rule out loss greater than 0.25 pp.
    """
    a, b = base["summary"], candidate["summary"]
    am, bm = aggregate(a), aggregate(b)
    x, y = am["p95_first_final_ms"], bm["p95_first_final_ms"]
    reasons = []
    if gain["low_pp"] < -.25:
        reasons.append("accuracy-noninferiority-not-established")
    if b["errors"] or b["nonempty"] < a["nonempty"] or b["n"] != a["n"]:
        reasons.append("coverage-or-errors")
    if b["critical_lexical_mismatches"] > a["critical_lexical_mismatches"]:
        reasons.append("critical-regression")
    if (not a["first_final_after_clip_ms"] or not b["first_final_after_clip_ms"] or
        a["first_final_after_clip_ms"]["n"] != a["n"] or b["first_final_after_clip_ms"]["n"] != b["n"] or
        x is None or y is None or x <= 0 or y > min(700, .85*x)):
        reasons.append("first-final-speed")
    if b["final_within_700ms"] < a["final_within_700ms"]:
        reasons.append("700ms-coverage")
    if b["rtf_p95"] is None or a["rtf_p95"] is None or b["rtf_p95"] > min(1., a["rtf_p95"]):
        reasons.append("rtf-regression")
    if (not a["all_text_after_clip_ms"] or not b["all_text_after_clip_ms"] or
        b["all_text_after_clip_ms"]["p95_ms"] > a["all_text_after_clip_ms"]["p95_ms"]):
        reasons.append("all-text-regression")
    return {"pass":not reasons,"reasons":reasons}


def stats(report):
    summary = report["summary"]
    result = aggregate(summary)
    for key, source in (("p95_first_partial_ms","first_partial_after_clip_ms"),
                        ("p95_all_text_ms","all_text_after_clip_ms")):
        result[key] = (summary[source] or {}).get("p95_ms")
    result["partial_events_clips"] = sum(r["first_partial_after_clip_ms"] is not None for r in report["rows"])
    result["final_events_clips"] = sum(r["first_final_after_clip_ms"] is not None for r in report["rows"])
    result["partial_revisions"] = sum(r["partial_revisions"] for r in report["rows"])
    return {**result, **report["resources"]}


def worker(args):
    """Fresh process per model/replay (resource metrics don't leak between engines)."""
    configure_cpu(THREADS)
    clips = load_clips(args.root,args.paced)
    if args.model in MOON:
        model_dir = args.root/f"export-{args.model}"/"ort"
        create = lambda: Moonshine("es","small",model_dir)
    else:
        model_dir = args.tiny_models
        create = lambda: TinyAsrNative(args.library,model_dir,"es",THREADS,int(args.model[-1]))
    before = rss_kib()
    started = time.perf_counter()
    engine = create()
    load_ms = (time.perf_counter()-started)*1000
    loaded = rss_kib()
    rows=[]
    try:
        replay(engine,bytes(16000))
        for sample,pcm in clips:
            rows.append({"sample":sample, **replay(engine,pcm,paced=args.paced)})
    finally:
        engine.close()
    summary=summarize(rows)
    if summary["errors"] or summary["n"] != len(clips):
        raise ValueError("Incomplete replay")
    sample_sha=hashlib.sha256(json.dumps([s for s,_ in clips],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    report={"summary":summary,"rows":rows,"samples_sha256":sample_sha,
            "threads":THREADS,"paced":args.paced,"identity":engine.identity,
            "resources":{"runtime_bytes":size_bytes(model_dir),"load_ms":round(load_ms,3),
            "rss_before_kib":before,"rss_loaded_kib":loaded,
            "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}}
    json_write(args.output,report)


def evaluate(args):
    """No credential or networking. Only aggregate reports are released."""
    started=time.monotonic()
    public={"schema":1,"status":"in-progress","not_a_deployment_approval":True,
            "source_commit":SOURCE_COMMIT,"model_download_sha256":MODEL_SHA256,
            "threads":THREADS,"dev_clips":DEV_N,"paced_clips":PACED_N,"repeats":[]}
    def save():
        public["wall_seconds"]=round(time.monotonic()-started,3)
        json_write(args.output,public)
    save()
    try:
        all_results={}
        for paced in (False,True):
            key="paced" if paced else "unpaced"
            results=[]
            for idx,order in enumerate((MODELS,tuple(reversed(MODELS))),1):
                rep={"mode":key,"repeat":idx,"order":list(order),"metrics":{},"comparisons":{}}
                public["repeats"].append(rep)
                scores={}
                for name in order:
                    public["phase"]=f"{key}-{idx}-{name}"
                    save()
                    dest=args.root/f"private-{key}-{idx}-{name}.json"
                    command=[sys.executable,str(Path(__file__).resolve()),"--mode","worker","--root",str(args.root),
                        "--output",str(dest),"--library",str(args.library),"--tiny-models",str(args.tiny_models),"--model",name]
                    if paced:
                        command.append("--paced")
                    subprocess.run(command,check=True,timeout=1800)
                    raw=json.loads(dest.read_text())
                    dest.unlink()
                    scores[name]=raw
                    rep["metrics"][name]=stats(raw)
                    save()
                for name in TINY:
                    rep["comparisons"][name]={ref:gates(scores[ref],scores[name]) for ref in MOON}
                results.append(scores)
                save()
            all_results[key]=results
        public["pooled"]={}
        for key,results in all_results.items():
            public["pooled"][key]={}
            for name in TINY:
                public["pooled"][key][name]={}
                for ref in MOON:
                    pairs=[(sc[ref],sc[name]) for sc in results]
                    gain=repeated_gain(pairs)
                    public["pooled"][key][name][ref]={"gain":gain,
                        "strict_all_repeats":all(gates(a,b)["strict_pass"] for a,b in pairs),
                        "speed_noninferior_all_repeats":all(timed_gate(a,b,gain)["pass"] for a,b in pairs)}
        public["status"]="complete"
        public["phase"]="done"
    except Exception as exc:
        public["status"]="error"
        public["error_type"]=type(exc).__name__
    save()
    return int(public["status"] != "complete")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["prepare","evaluate","worker","smoke"],required=True)
    p.add_argument("--root",type=Path)
    p.add_argument("--upstream",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--library",type=Path)
    p.add_argument("--tiny-models",type=Path)
    p.add_argument("--model",choices=MODELS)
    p.add_argument("--paced",action="store_true")
    a=p.parse_args()
    if a.mode=="prepare":
        configure_cpu(THREADS)
        prepare_private(a.root,a.upstream)
    elif a.mode=="smoke":
        configure_cpu(THREADS)
        for lang in ("es","en"):
            for beam in (1,4):
                engine=TinyAsrNative(a.library,a.tiny_models,lang,THREADS,beam)
                try:
                    result=replay(engine,bytes(16000))
                    if not isinstance(result["text"],str):
                        raise RuntimeError("Silence smoke returned invalid text")
                finally:
                    engine.close()
        print("Official TinyASR v10 streaming silence smoke: ES/EN, beams 1/4 passed.")
    elif a.mode=="worker":
        worker(a)
    else:
        return evaluate(a)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
