#!/usr/bin/env python3
"""Export native INT8 streaming models, compare dev WER and seal final evaluation.

The test set and matched 100 Spanish clips are read only after explicit final
selection. No paid APIs, no published model unless a human reviews the report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

from local_streaming_asr import load_engine, replay, summarize, tree_hash
from train_rioplatense import read_jsonl, stage_fingerprint
from paired_corpus import select

UPSTREAM = "d8d8fa29d05ca67441a7719e70099f9f48917a93"
RUNTIME_FILES = {"frontend.model.ort", "frontend.weights.ort", "encoder.ort", "adapter.ort",
                 "cross_kv.ort", "decoder_kv.ort", "streaming_config.json", "tokenizer.bin"}


def json_write(path, value):
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        json.dump(value, tmp, indent=2, ensure_ascii=False, allow_nan=False)
        name = tmp.name
    os.replace(name, path)


def select_dev(reports):
    """Prefer accuracy only if the candidate does not regress completeness.

    Baseline is a valid outcome. Ties prefer baseline: no change without
    evidence of improvement. No test metric participates.
    """
    baseline = reports["baseline"]
    eligible = [(key, val) for key, val in reports.items()
                if val["errors"] == 0 and val["nonempty"] >= baseline["nonempty"]]
    if not eligible or baseline["errors"] or baseline["n"] == 0:
        raise ValueError("Invalid baseline or candidate results")
    if any(val["n"] != baseline["n"] or val["reference_words"] != baseline["reference_words"]
           for _, val in eligible):
        raise ValueError("Different dev samples")
    return min(eligible, key=lambda kv: (kv[1]["wer_pct"], kv[0] != "baseline", kv[0]))[0]


def configure_cpu(threads):
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(threads)
    if hasattr(os, "sched_getaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:threads])


def export_runtime(checkpoint, tokenizer, output, upstream, work):
    from moonshine_voice.lora import export_checkpoint
    from importlib.metadata import version

    if subprocess.check_output(["git", "-C", str(upstream), "rev-parse", "HEAD"], text=True).strip() != UPSTREAM:
        raise ValueError("Unexpected Moonshine export script revision")
    files = tree_hash(Path(checkpoint))
    settings = {"checkpoint_files": files, "tokenizer_sha256": hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
                "upstream": UPSTREAM,
                "packages": {name: version(name) for name in ("moonshine-voice","transformers","onnx",
                                                               "onnxruntime","onnx-shrink-ray")}}
    receipt = output / "export.json"
    if receipt.exists():
        saved = json.loads(receipt.read_text())
        if saved["settings"] != settings or tree_hash(output / "ort") != saved["runtime_files"]:
            raise ValueError("Existing export does not match checkpoint/runtime bytes")
        return output / "ort"
    if output.exists():
        output.rename(output.with_name(output.name + ".interrupted-" + str(os.getpid())))
    output.mkdir(parents=True)
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as temp:
        temp = Path(temp)
        export_checkpoint(str(checkpoint), temp, graphs="all", tokenizer_bin=str(tokenizer))
        subprocess.run(["bash", str(upstream / "scripts" / "quantize-streaming-model.sh"),
                        str(temp)], check=True)
        if not all((temp / f).is_file() for f in RUNTIME_FILES):
            raise RuntimeError("Export did not produce the complete native ORT streaming runtime")
        runtime = output / "ort"
        runtime.mkdir()
        for name in RUNTIME_FILES:
            shutil.copy2(temp / name, runtime / name)
        json_write(receipt, {"settings": settings, "runtime_files": tree_hash(runtime)})
        return runtime


def cv_clips(manifest):
    for row in read_jsonl(manifest):
        path = Path(row["audio"])
        with wave.open(str(path), "rb") as wav:
            if (wav.getframerate(), wav.getsampwidth(), wav.getnchannels()) != (16000, 2, 1):
                raise ValueError("Invalid PCM format")
            pcm = wav.readframes(wav.getnframes())
        if hashlib.sha256(pcm).hexdigest() != path.stem:
            raise ValueError("Prepared content-addressed waveform changed")
        yield {"id": path.stem, "source": "es", "text": row["text"], "origin": "CommonVoice-Rioplatense"}, pcm


def score_runtime(model, size, clips, output, threads, *, paced=False):
    identity = tree_hash(model)
    sample_hash = hashlib.sha256(json.dumps([(r["id"],r["text"],hashlib.sha256(pcm).hexdigest())
                                            for r,pcm in clips],ensure_ascii=False).encode()).hexdigest()
    if output.exists():
        old = json.loads(output.read_text())
        if old["model_files"] != identity or old["samples_sha256"] != sample_hash or old["paced"] != paced or old["threads"] != threads:
            raise ValueError("Stale score; choose a fresh output")
        if old["summary"]["n"] == len(clips) and old["summary"]["errors"] == 0:
            return old["summary"]
    engine = load_engine("moonshine-"+size, "es", threads, model)
    rows = []
    try:
        replay(engine, bytes(16000))
        for row, pcm in clips:
            try:
                result = replay(engine, pcm, paced=paced)
            except Exception as exc:
                result = {"text": "", "error": type(exc).__name__}
            rows.append({"sample": row, **result})
        summary = summarize(rows)
        json_write(output, {"model_files": identity, "samples_sha256": sample_hash,
                            "threads": threads, "machine": platform.platform(), "cpu": platform.processor(), "paced": paced, "summary": summary, "rows": rows})
        if summary["errors"]:
            raise RuntimeError("Streaming replay errors; no candidate promotion")
        return summary
    finally:
        engine.close()


def run(args):
    from huggingface_hub import snapshot_download
    from moonshine_voice import ModelArch, get_model_for_language
    from local_streaming_asr import load_pcm

    configure_cpu(args.threads)
    base = json.loads((args.output / "base.json").read_text())
    if base["repo"] != f"moonshine-ai/moonshine-streaming-{args.size}-es":
        raise ValueError("Base size/language mismatch")
    revision = base["revision"]
    pinned = Path(snapshot_download(base["repo"], revision=revision,
                      allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken"]))
    arch = ModelArch.TINY_STREAMING if args.size == "tiny" else ModelArch.SMALL_STREAMING
    published, actual_arch = get_model_for_language("es", arch)
    if actual_arch != arch:
        raise ValueError("Requested Spanish model unavailable")
    tokenizer = Path(published) / "tokenizer.bin"
    data = json.loads((args.data / "data-report.json").read_text())
    manifests = args.data / "manifests"
    bench = args.benchmark / "manifest.json"
    if hashlib.sha256(bench.read_bytes()).hexdigest() != data["benchmark_manifest_sha256"]:
        raise ValueError("Reserved corpus identity changed")
    export_dir = args.output / "exports"
    export_dir.mkdir(exist_ok=True)
    scores_dir = args.output / "scores"
    scores_dir.mkdir(exist_ok=True)
    dev = list(cv_clips(manifests / "dev.jsonl"))
    dev_fp = stage_fingerprint(read_jsonl(manifests / "dev.jsonl"))
    if dev_fp != data["splits"]["dev"]["sha256"]:
        raise ValueError("Dev manifest fingerprint changed")
    arms = {"baseline": pinned}
    for stage in data["stages"]:
        arm = args.output / stage
        receipt = arm / "complete.json"
        if receipt.exists():
            checkpoint_receipt = json.loads(receipt.read_text())
            settings = checkpoint_receipt["settings"]
            if tree_hash(arm / "adapted") != checkpoint_receipt["checkpoint_files"]:
                raise ValueError("Checkpoint content changed")
            if (settings["base_repo"] != base["repo"] or settings["revision"] != revision
                    or settings["stage_sha256"] != data["stages"][stage]["sha256"]
                    or settings["dev_sha256"] != dev_fp):
                raise ValueError("Checkpoint/data mismatch")
            arms[stage] = arm / "adapted"
    if len(arms) == 1:
        raise ValueError("No finished adaptation")
    if args.finalize and set(arms) != {"baseline", *data["stages"]} and not args.finalize_partial:
        raise ValueError("Finish all available budgets or explicitly pass --finalize-partial")
    frozen_file = args.output / "selection.json"
    if frozen_file.exists() and set(json.loads(frozen_file.read_text())["dev"]) != set(arms):
        raise ValueError("Final selection already frozen; use a fresh experiment for new arms")
    runtimes, reports = {}, {}
    for name, ckpt in arms.items():
        runtimes[name] = export_runtime(ckpt, tokenizer, export_dir / name, args.upstream, args.work)
        reports[name] = score_runtime(runtimes[name], args.size, dev, scores_dir / f"dev-{name}.json", args.threads)
    winner = select_dev(reports)
    print(json.dumps({"dev": reports, "candidate": winner}, indent=2))
    if not args.finalize:
        return
    frozen = {"base": base, "dev": reports, "winner": winner, "data": data, "dev_sha256": dev_fp}
    if frozen_file.exists():
        if frozen != json.loads(frozen_file.read_text()):
            raise ValueError("Frozen dev decision differs; stop")
    else:
        json_write(frozen_file, frozen)
    # Test access occurs strictly after the fixed dev choice. Benchmark 100 ES
    # clips use the historic Soniox selection and original checksums.
    if stage_fingerprint(read_jsonl(manifests / "test.jsonl")) != data["splits"]["test"]["sha256"]:
        raise ValueError("Held-out test manifest fingerprint changed")
    test = list(cv_clips(manifests / "test.jsonl"))
    matched = [(r, load_pcm(args.benchmark, r)) for r in select(json.loads(bench.read_text()), fluid_pair=True)
               if r["source"] == "es"]
    final = {}
    for name in dict.fromkeys(["baseline", winner]):
        final[name] = {}
        for tag, clips, paced in (("rioplatense-test", test, False), ("matched-es", matched, False),
                                  ("matched-es-paced", matched[:10], True)):
            final[name][tag] = score_runtime(runtimes[name], args.size, clips,
                scores_dir / f"{tag}-{name}.json", args.threads, paced=paced)
    # No production change, even if below target; verify two-way call playback.
    result = {"winner": winner, "final": final,
              "target_matched_es_wer_below_8": final[winner]["matched-es"]["wer_pct"] < 8
                  and final[winner]["matched-es"]["nonempty"] == 100,
              "not_a_deployment_approval": True}
    json_write(args.output / "final-report.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--benchmark", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--size", choices=("tiny","small"), default="small")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--finalize", action="store_true")
    p.add_argument("--finalize-partial", action="store_true", help="Seal a deliberately smaller experiment")
    a = p.parse_args()
    if not 1 <= a.threads <= 16 or (a.finalize_partial and not a.finalize):
        p.error("Invalid evaluation arguments")
    run(a)
