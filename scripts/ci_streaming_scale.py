#!/usr/bin/env python3
"""Bounded, opt-in bilingual streaming test: 200 authored examples plus public FLEURS."""
from __future__ import annotations

import argparse
import asyncio
import csv
from functools import partial
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import wave

import httpx

import bench_speech as bench
from ci_cloud_benchmark import PIPER_REPO, PIPER_SUBDIR, PIPER_NAME, service
from ci_streaming_benchmark import stream_clip
from streaming_gateway import soniox_session
from streaming_guard import handle_guarded_client, pooled_groq_fallback

ROOT = Path(__file__).resolve().parents[1]
SHARDS = 4
SYNTHETIC = 200
HUMAN_PER_LANGUAGE = 20
MAX_AUDIO_SECONDS = 2400
# Exact publicly available revisions (CC BY 4.0).
FLEURS = {"es": ("es_419", "0b98f0538af50329c9b336824d7d697c594b9c26"),
          "en": ("en_us", "fdd74f7cdf01fc7641ab3072b6a38d364b3667f6")}
VOICES = {"es": ["es-419", "es", "es-419+f3", "es+m3"],
          "en": ["en-us", "en-gb", "en-us+f3", "en-gb+m3"]}


def plan():
    with (ROOT / "benchmarks/bilingual-dialogues.tsv").open(encoding="utf-8") as f:
        pairs = list(csv.DictReader(f, delimiter="\t"))
    rows = []
    for i, pair in enumerate(pairs):
        for j, source in enumerate(("es", "en")):
            target = "en" if source == "es" else "es"
            n = i * 2 + j
            # Opposite directions balanced in every shard; varied voice, rate,
            # gain, and seeded additive noise. Not independent human speakers.
            rows.append({"id": f"s{n:03}", "source": source, "target": target,
                         "text": pair[source], "reference_translation": pair[target],
                         "topic": pair["topic"], "origin": "synthetic",
                         "voice": VOICES[source][i % 4], "speed": [145, 175, 155, 195, 135][i % 5],
                         "condition": ["clean", "clean", "quiet", "noise-15db", "clean"][i % 5],
                         "shard": (i + j * 2) % SHARDS, "paired": i % 5 == 0})
    if len(rows) != SYNTHETIC or len({(r["source"], r["text"]) for r in rows}) != SYNTHETIC:
        raise ValueError("Expected 200 distinct authored utterances")
    return rows


def convert(raw, destination):
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(raw), "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                    str(destination)], check=True, timeout=45)


def distort(path, condition, seed):
    if condition == "clean":
        return
    with wave.open(str(path), "rb") as f:
        samples = [v[0] for v in struct.iter_unpack("<h", f.readframes(f.getnframes()))]
    rng = random.Random(seed)
    rms = math.sqrt(sum(v*v for v in samples) / len(samples))
    def modify(v):
        if condition == "quiet":
            return round(v * .25)
        return round(v + rng.gauss(0, rms / 10**(.75)))
    pcm = b"".join(struct.pack("<h", max(-32768, min(32767, modify(v)))) for v in samples)
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        f.writeframes(pcm)


def human_rows(folder, source):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    config, revision = FLEURS[source]
    path = hf_hub_download("google/fleurs", repo_type="dataset", revision=revision,
                           filename=f"{config}/validation-00000-of-00001.parquet")
    rows, seen = [], set()
    target = "en" if source == "es" else "es"
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8):
        for item in batch.to_pylist():
            raw = item["audio"]["bytes"]
            text = (item.get("raw_transcription") or item["transcription"]).strip()
            if not raw or text in seen or not bench.words(text):
                continue
            name = f"h-{source}-{len(rows):02}"
            input_path = folder / "human-input"
            input_path.write_bytes(raw)
            destination = folder / "audio" / f"{name}.wav"
            convert(input_path, destination)
            duration = bench.duration_ms(destination.read_bytes())
            if not 1500 <= duration <= 12000:
                destination.unlink()
                continue
            seen.add(text)
            rows.append({"id": name, "source": source, "target": target, "text": text,
                         "reference_translation": None, "topic": "read-speech", "origin": "FLEURS",
                         "voice": f"{config}:{item.get('gender', 'unknown')}",
                         "condition": "original", "shard": (len(rows) + (2 if source == "en" else 0)) % SHARDS,
                         "paired": False, "dataset_id": str(item.get("id", "")), "revision": revision})
            if len(rows) == HUMAN_PER_LANGUAGE:
                input_path.unlink(missing_ok=True)
                return rows
    (folder / "human-input").unlink(missing_ok=True)
    raise ValueError("Not enough eligible FLEURS examples")


def prepare(folder, include_human=True):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "audio").mkdir(exist_ok=True)
    rows = plan()
    for row in rows:
        raw = folder / "source.wav"
        path = folder / "audio" / f"{row['id']}.wav"
        subprocess.run(["espeak-ng", "-v", row["voice"], "-s", str(row["speed"]),
                        "-w", str(raw), row["text"]], check=True, timeout=20)
        convert(raw, path)
        distort(path, row["condition"], row["id"])
    raw.unlink()
    if include_human:
        # Optional bonus; synthetic corpus always has >=200. Do not substitute
        # fake human data if the public dataset is unavailable.
        for source in ("es", "en"):
            try:
                rows.extend(human_rows(folder, source))
            except Exception as exc:
                print(f"FLEURS {source} unavailable ({type(exc).__name__}); no human claim for that language", flush=True)
                for path in (folder / "audio").glob(f"h-{source}-*.wav"):
                    path.unlink()
    for row in rows:
        data = (folder / "audio" / f"{row['id']}.wav").read_bytes()
        row["duration_ms"] = bench.duration_ms(data)
        row["sha256"] = hashlib.sha256(data).hexdigest()
    if sum(row["duration_ms"] for row in rows) / 1000 > MAX_AUDIO_SECONDS:
        raise ValueError("Corpus exceeds paid-test duration cap")
    (folder / "manifest.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
    print(f"Prepared {len(rows)} unique WAVs: {sum(r['origin']=='FLEURS' for r in rows)} human; "
          f"{sum(r['duration_ms'] for r in rows)/60000:.1f} minutes of input", flush=True)


def download_models():
    from huggingface_hub import hf_hub_download
    paths = {}
    for lang, sub, name in (("en", PIPER_SUBDIR, PIPER_NAME),
                             ("es", "es/es_ES/sharvard/medium", "es_ES-sharvard-medium.onnx")):
        paths[lang] = hf_hub_download(PIPER_REPO, filename=name, subfolder=sub)
        hf_hub_download(PIPER_REPO, filename=name + ".json", subfolder=sub)
    return paths


def empty_result(error):
    # Every failed request remains a scored example. Never log raw API errors.
    return {"missing": ["provider"], "error": type(error).__name__,
            "text": "", "translation": "", "spoken": "", "first_audio_ms": None,
            "first_stable_text_ms": None, "audio_after_clip_ms": None,
            "ideal_playout_end_after_clip_ms": None, "audio_before_clip_end": False,
            "audio_before_finish": False, "fallback_requests": [], "speculations": [],
            "warnings": [], "confidences": []}


async def run_rows(folder, rows, key, output):
    factory = partial(soniox_session, profile="tuned", context="software", endpoint_ms=800)
    results = []
    async with httpx.AsyncClient(timeout=4, trust_env=False, follow_redirects=False) as backup, \
            httpx.AsyncClient(timeout=20, trust_env=False) as tts:
        fallback = partial(pooled_groq_fallback, backup)
        for mode, selected in (("early", rows), ("late", [r for r in rows if r["paired"]])):
            async def handler(reader, writer):
                await handle_guarded_client(reader, writer, key, factory, fallback,
                                            speculate_ms=300 if mode == "early" else 0)
            server = await asyncio.start_server(handler, "127.0.0.1", 0)
            async with server:
                port = server.sockets[0].getsockname()[1]
                for row in selected:
                    data = (folder / "audio" / f"{row['id']}.wav").read_bytes()
                    if hashlib.sha256(data).hexdigest() != row["sha256"]:
                        raise ValueError("Corpus checksum mismatch")
                    clip = bench.Clip(data, row["duration_ms"], bench.words(row["text"]))
                    try:
                        result = await stream_clip(port, clip, tts, source=row["source"], target=row["target"],
                                                   frame_bytes=640)
                    except Exception as exc:
                        result = empty_result(exc)
                    record = {"sample": row, "mode": mode, "result": result}
                    results.append(record)
                    output.write_text(json.dumps(results, ensure_ascii=False, indent=2))
                    print(f"{mode} {row['id']} {row['source']} audio={result['audio_after_clip_ms']} "
                          f"missing={result['missing']} backup={len(result['fallback_requests'])} "
                          f"spec={len(result['speculations'])}", flush=True)
                    # Stop a broken credentials/quota/provider run rather than
                    # burning the remaining budget on repeated failures.
                    if sum("error" in x["result"] for x in results[-5:]) == 5:
                        raise RuntimeError("Five consecutive provider failures; aborting shard")


def run(folder, shard, models):
    key = os.environ.get("SONIOX_API_KEY", "").strip()
    groq = os.environ.get("GROQ_API_KEY", "").strip()
    if not key or not groq:
        raise ValueError("Both repository secrets required")
    rows = json.loads((folder / "manifest.json").read_text())
    if not SYNTHETIC <= len(rows) <= SYNTHETIC + 2 * HUMAN_PER_LANGUAGE or \
            len({r["id"] for r in rows}) != len(rows) or \
            sum(r["duration_ms"] for r in rows) / 1000 > MAX_AUDIO_SECONDS or \
            any(not 0 < r["duration_ms"] <= 25000 for r in rows):
        raise ValueError("Invalid or unbounded benchmark corpus")
    selected = [r for r in rows if r["shard"] == shard]
    if len(selected) > 70 or sum(r["paired"] for r in selected) > 12:
        raise ValueError("Shard budget exceeded")
    env = {k: v for k, v in os.environ.items()
           if k not in ("SONIOX_API_KEY", "GROQ_API_KEY", "GITHUB_TOKEN", "GH_TOKEN")}
    env |= {"VOXBRIDGE_PIPER_MODEL": models["en"], "VOXBRIDGE_PIPER_MODEL_ES": models["es"],
            "HF_HUB_DISABLE_TELEMETRY": "1"}
    with httpx.Client(timeout=60, trust_env=False) as client, \
            service(client, folder, "piper_http_server.py", 8081, env), \
            service(client, folder, "cloud_http_server.py", 8084,
                    env | {"GROQ_API_KEY": groq}, "--allow-cloud", "--stt", "groq"):
        asyncio.run(run_rows(folder, selected, key, folder / f"shard-{shard}.json"))


def critical(tokens, lang):
    # Literal lexical warning, not semantic scoring. Report explicitly.
    neg = {"es": {"no", "nunca", "sin", "tampoco", "jamás", "ni"},
           "en": {"no", "not", "never", "without", "neither", "nor", "don", "didn", "isn", "won", "doesn", "couldn", "wouldn"}}[lang]
    return [t for t in tokens if t.isdecimal() or t in neg]


def metrics(records):
    results = [r["result"] for r in records]
    n = len(results)
    edits = count = critical_errors = 0
    for record in records:
        sample, result = record["sample"], record["result"]
        ref, heard = bench.words(sample["text"]), bench.words(result["text"])
        count += len(ref)
        edits += bench.edits(ref, heard)
        critical_errors += critical(ref, sample["source"]) != critical(heard, sample["source"])
    def latency(field):
        values = [r[field] for r in results if r[field] is not None]
        return bench.stats(values) if values else None
    return {"n": n, "complete": sum(not r["missing"] for r in results),
            "wer_pct": round(100 * edits / count, 2) if count else None,
            "critical_lexical_mismatches": critical_errors,
            "first_audio_after_clip_ms": latency("audio_after_clip_ms"),
            "ideal_playout_end_after_clip_ms": latency("ideal_playout_end_after_clip_ms"),
            "early_audio": sum(r["audio_before_clip_end"] for r in results),
            "groq_recoveries": sum(len(r["fallback_requests"]) for r in results),
            "speculative_requests": sum(len(r["speculations"]) for r in results),
            "warnings": sum(bool(r["warnings"]) for r in results),
            "spoken_matches_mt": sum(bool(r["spoken"]) and bench.words(r["spoken"]) ==
                                     bench.words(r["translation"]) for r in results)}


def aggregate(folder, corpus):
    manifest = json.loads((corpus / "manifest.json").read_text())
    records = []
    for path in sorted(folder.rglob("shard-*.json")):
        records.extend(json.loads(path.read_text()))
    expected = {(r["id"], "early") for r in manifest} | {(r["id"], "late") for r in manifest if r["paired"]}
    got = {(r["sample"]["id"], r["mode"]) for r in records}
    complete_run = got == expected and len(got) == len(records)
    early = [r for r in records if r["mode"] == "early"]
    late = [r for r in records if r["mode"] == "late"]
    paired_ids = {r["sample"]["id"] for r in late}
    groups = {"early/all": early, "early/es": [r for r in early if r["sample"]["source"] == "es"],
              "early/en": [r for r in early if r["sample"]["source"] == "en"],
              "early/synthetic": [r for r in early if r["sample"]["origin"] == "synthetic"],
              "early/human": [r for r in early if r["sample"]["origin"] == "FLEURS"],
              "paired/early": [r for r in early if r["sample"]["id"] in paired_ids],
              "paired/late": late}
    for group in ("clean", "quiet", "noise-15db", "short", "long"):
        groups[f"early/{group}"] = [r for r in early if r["sample"].get("condition") == group
                                    or r["sample"].get("topic") == group]
    reports = {name: metrics(group) for name, group in groups.items() if group}
    result = {"expected": len(expected), "measured": len(records), "complete_run": complete_run,
              "corpus_size": len(manifest), "groups": reports}
    (folder / "summary.json").write_text(json.dumps(result, indent=2))
    lines = ["# Bilingual streaming scale test", "",
             f"Measured **{len(records)}/{len(expected)}** runs; **{len(early)}/{len(manifest)}** unique audio examples.",
             "", "| Set | Complete | WER | Critical lexical mismatches | Audio p50/p95 ms | Groq recovery | Speculative |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in reports.items():
        t = r["first_audio_after_clip_ms"]
        ms = f"{t['p50_ms']:.0f}/{t['p95_ms']:.0f} (n={t['n']})" if t else "N/A"
        lines.append(f"| {name} | {r['complete']}/{r['n']} | {r['wer_pct']}% | {r['critical_lexical_mismatches']} | {ms} | {r['groq_recoveries']} | {r['speculative_requests']} |")
    lines += ["", "Raw WER includes spelling/number formatting; lexical warnings are not semantic correctness. "
              "First full Piper WAV ready relative to source clip end, not measured speaker playback. "
              "Missing audio excluded from timing only. Human samples are public read speech, not live conversations. "
              "The early route was measured on all utterances; old late recovery only on an identical 40-example subset."]
    summary = "\n".join(lines) + "\n"
    (folder / "summary.md").write_text(summary)
    print(summary, flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(summary)
    if not complete_run:
        raise RuntimeError("Incomplete benchmark; partial results retained")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "models", "run", "aggregate"])
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.mode == "prepare":
        prepare(args.folder, not args.synthetic_only)
    elif args.mode == "models":
        (args.folder / "models.json").write_text(json.dumps(download_models()))
    elif args.mode == "run":
        run(args.folder, args.shard, json.loads((args.folder / "models.json").read_text()))
    else:
        aggregate(args.folder, args.corpus)
