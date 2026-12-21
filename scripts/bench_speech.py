#!/usr/bin/env python3
"""Replay labeled Spanish WAVs through local or opt-in cloud services. See docs/PERFORMANCE.md."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import re
import sys
import time
import unicodedata
import wave
from dataclasses import dataclass
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
STT = "http://127.0.0.1:8080"
MT = "http://127.0.0.1:8082/v1/chat/completions"
TTS = "http://127.0.0.1:8081/v1/tts"
CLOUD = "http://127.0.0.1:8084"


@dataclass
class Clip:
    audio: bytes
    duration_ms: float
    reference: list[str]


def words(text: str) -> list[str]:
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold())


def edits(reference: list[str], heard: list[str]) -> int:
    """Levenshtein distance in words, with one DP row per reference token."""
    row = list(range(len(heard) + 1))
    for i, expected in enumerate(reference, 1):
        previous, row = row, [i]
        for j, actual in enumerate(heard, 1):
            row.append(min(previous[j] + 1, row[-1] + 1,
                           previous[j - 1] + (expected != actual)))
    return row[-1]


def critical(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t.isdecimal() or t in {"no", "nunca", "sin", "tampoco", "nada"}]


def duration_ms(raw: bytes) -> float:
    with wave.open(io.BytesIO(raw), "rb") as f:
        n = f.getnframes()
        if (not n or f.getnchannels() != 1 or f.getsampwidth() != 2
                or len(f.readframes(n)) != n * 2):
            raise ValueError("expected a non-empty, complete mono PCM16 WAV")
        return 1000 * n / f.getframerate()


def read_corpus(manifest: Path, folder: Path) -> tuple[list[Clip], str]:
    digest = hashlib.sha256()
    clips = []
    seen = set()
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            name = row["wav"]
            reference = words(row["text"])
            if not reference or name in seen or Path(name).name != name or not name.endswith(".wav"):
                raise ValueError(f"invalid or duplicate example on line {len(clips) + 2}")
            seen.add(name)
            raw = (folder / name).read_bytes()
            clips.append(Clip(raw, duration_ms(raw), reference))
            digest.update(hashlib.sha256(raw).digest())
            digest.update(hashlib.sha256(" ".join(reference).encode()).digest())
    if not clips:
        raise ValueError("empty corpus")
    return clips, digest.hexdigest()


def stats(values: list[float]) -> dict:
    ordered = sorted(values)
    def percentile(q):
        return round(ordered[math.ceil(q * len(ordered)) - 1], 3)
    return {"n": len(values), "p50_ms": percentile(.50), "p95_ms": percentile(.95)}


def add_cost(result, costs, stage):
    value = result.get("estimated_usd")
    if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("cloud service did not report a valid cost estimate")
    costs[stage] += value


def replay(client, clip: Clip, full: bool, *, cloud=False, cloud_mt=False,
           costs=None) -> tuple[str, str, dict]:
    start = time.perf_counter()
    result = client.post(
        (CLOUD if cloud else STT) + "/v1/audio/transcriptions",
        files={"file": ("audio.wav", clip.audio, "audio/wav")},
        data={"language": "es", "model": "whisper-1", "response_format": "json"},
    ).raise_for_status().json()
    text = result["text"].strip()
    stt_end = time.perf_counter()
    elapsed = {"stt": 1000 * (stt_end - start)}
    if cloud:
        add_cost(result, costs, "stt")
    translation = ""
    if full and words(text):
        result = client.post(CLOUD + "/v1/chat/completions" if cloud_mt else MT,
                             json={"model": "opus-mt", "messages": [
            {"role": "system", "content": "Translate from es into en."},
            {"role": "user", "content": text},
        ]}).raise_for_status().json()
        translation = result["choices"][0]["message"]["content"].strip()
        if not translation:
            raise ValueError("MT returned empty text")
        mt_end = time.perf_counter()
        if cloud_mt:
            add_cost(result, costs, "mt")
        raw = client.post(TTS, json={"text": translation, "language": "en"}).raise_for_status().content
        end = time.perf_counter()
        duration_ms(raw)  # Validate the full Piper WAV outside the timing window.
        elapsed.update(mt=1000 * (mt_end - stt_end), tts=1000 * (end - mt_end),
                       total=1000 * (end - start))
    return text, translation, elapsed


def run(client, clips, digest, *, full, repeats, show_text=False, cloud=False, pace_seconds=0):
    health = client.get((CLOUD if cloud else STT) + "/health").raise_for_status().json()
    if bool(health.get("cloud")) != cloud:
        raise ValueError("cloud mode must be explicitly selected with --cloud")
    cloud_mt = cloud and full and bool(health.get("mt_model"))
    costs = {"stt": 0., "mt": 0.}

    def replay_one(clip):
        if cloud:
            result = replay(client, clip, full, cloud=True, cloud_mt=cloud_mt, costs=costs)
            # Wait between turns outside the recorded STT/MT/TTS timings. This
            # keeps deliberate quota pacing out of the latency comparisons.
            if pace_seconds:
                time.sleep(pace_seconds)
            return result
        return replay(client, clip, full)
    if health.get("save_clips") is not False:
        raise ValueError("restart Whisper with VOXBRIDGE_SAVE_CLIPS=0 to keep test audio out of calibration")
    if health.get("context_max") or health.get("context_size"):
        raise ValueError("restart Whisper with VOXBRIDGE_WHISPER_CONTEXT=0 for independent clips")
    stages = {"stt": []}
    providers = {}
    if full:
        mt = health if cloud_mt else client.get("http://127.0.0.1:8082/health").raise_for_status().json()
        voice = client.get("http://127.0.0.1:8081/health").raise_for_status().json()
        providers = {
            "mt": {"engine": mt["engine"], "cpu_threads": mt.get("cpu_threads"),
                   **({"model": mt["mt_model"]} if cloud_mt else {})},
            "tts": {"model": re.split(r"[/\\]", voice["model"])[-1],
                    "sample_rate": voice["sample_rate"]},
        }
        stages.update(mt=[], tts=[], total=[])
    # Warm up every requested service, excluding all warm-up requests from the score.
    for clip in clips:
        _, _, elapsed = replay_one(clip)
        if elapsed.keys() == stages.keys():
            break
    else:
        raise ValueError("no complete warm-up, check STT input levels")
    warmup_costs = costs.copy()
    costs.update(stt=0., mt=0.)
    errors = count = empty = changed = 0
    for _ in range(repeats):
        for index, clip in enumerate(clips, 1):
            text, translation, elapsed = replay_one(clip)
            heard = words(text)
            errors += edits(clip.reference, heard)
            count += len(clip.reference)
            changed += critical(clip.reference) != critical(heard)
            empty += not heard
            for name, ms in elapsed.items():
                stages[name].append(ms)
            if show_text:
                print(index, " ".join(clip.reference), "=>", text, "=>", translation, file=sys.stderr)
    if any(not samples for samples in stages.values()):
        raise ValueError("no completed pipeline runs")
    return {
        **providers,
        "stt_provider": health.get("provider", "local"),
        **({"estimated_cloud_cost_usd": {
            "warmup": round(sum(warmup_costs.values()), 8),
            "measured_stt": round(costs["stt"], 8),
            "measured_mt": round(costs["mt"], 8),
            "per_hour_of_input_audio": round(sum(costs.values()) * 3_600_000 /
                (repeats * sum(c.duration_ms for c in clips)), 6),
        }} if cloud else {}),
        "schema": 1, "corpus_sha256": digest, "clips": len(clips), "repeats": repeats,
        "mode": "full" if full else "stt", "platform": [platform.system(), platform.machine()],
        "whisper": {key: health.get(key) for key in
                    ("cpu_threads", "compute", "device", "beam_short", "beam", "lexicon_mode")}
                   | {"model": re.split(r"[/\\]", health["model"])[-1]},
        "quality": {"edits": errors, "reference_words": count, "wer_pct": round(100 * errors / count, 4),
                    "empty": empty, "critical_mismatches": changed},
        "stt_rtf": round(sum(stages["stt"]) / (repeats * sum(c.duration_ms for c in clips)), 4),
        "timings": {name: stats(values) for name, values in stages.items()},
    }


def regressions(old, new, tolerance_pct, min_speedup_pct=0):
    for key in ("schema", "corpus_sha256", "mode", "repeats", "platform", "clips"):
        if old[key] != new[key]:
            raise ValueError(f"incompatible baseline ({key})")
    failures = []
    for key in ("edits", "empty", "critical_mismatches"):
        if new["quality"][key] > old["quality"][key]:
            failures.append(key)
    for stage, metrics in new["timings"].items():
        baseline = old["timings"][stage]
        if metrics["n"] < baseline["n"]:
            failures.append(f"{stage}.completed")
        for key in ("p50_ms", "p95_ms"):
            if metrics[key] > baseline[key] * (1 + tolerance_pct / 100):
                failures.append(f"{stage}.{key}")
    if min_speedup_pct:
        primary = "total" if new["mode"] == "full" else "stt"
        target = old["timings"][primary]["p50_ms"] * (1 - min_speedup_pct / 100)
        if new["timings"][primary]["p50_ms"] > target:
            failures.append(f"{primary}.minimum_speedup")
        if new["mode"] == "full" and new["timings"]["total"]["n"] != new["clips"] * new["repeats"]:
            failures.append("total.incomplete")
    return failures


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "benchmarks/es.csv")
    parser.add_argument("--audio-dir", type=Path, default=ROOT / "bench-local")
    parser.add_argument("--full", action="store_true", help="also time MT and Piper")
    parser.add_argument("--cloud", action="store_true",
                        help="consent to sending benchmark clips to the cloud gateway on 8084")
    parser.add_argument("--show-text", action="store_true", help="show private text on stderr")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--tolerance-pct", type=float, default=10)
    parser.add_argument("--pace-seconds", type=float, default=0,
                        help="wait between cloud turns, outside measured timings")
    parser.add_argument("--max-cost-per-hour", type=float,
                        help="optional maximum estimated USD per input audio hour (cloud only)")
    parser.add_argument("--min-speedup-pct", type=float, default=0,
                        help="require this p50 reduction relative to baseline (0 disables)")
    args = parser.parse_args(argv)
    if args.out.suffix.lower() != ".json":
        parser.error("choose a .json report path")
    if args.repeats < 1 or not math.isfinite(args.tolerance_pct) or args.tolerance_pct < 0:
        parser.error("expected positive repeats and finite non-negative tolerance")
    if (not math.isfinite(args.min_speedup_pct) or not 0 <= args.min_speedup_pct < 100
            or (args.min_speedup_pct and not args.baseline)):
        parser.error("--min-speedup-pct needs a baseline and a value from 0 to under 100")
    if (not math.isfinite(args.pace_seconds) or args.pace_seconds < 0
            or (args.pace_seconds and not args.cloud)):
        parser.error("--pace-seconds requires --cloud and a finite non-negative delay")
    if args.max_cost_per_hour is not None and (
        not args.cloud or not math.isfinite(args.max_cost_per_hour) or args.max_cost_per_hour < 0
    ):
        parser.error("--max-cost-per-hour requires --cloud and a finite non-negative limit")
    try:
        baseline = None
        if args.baseline:
            if args.baseline.resolve() == args.out.resolve():
                raise ValueError("pick a different output path to preserve the baseline")
            baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        clips, digest = read_corpus(args.manifest, args.audio_dir)
        with httpx.Client(timeout=120, trust_env=False, follow_redirects=False) as client:
            report = run(client, clips, digest, full=args.full,
                         repeats=args.repeats, show_text=args.show_text, cloud=args.cloud,
                         pace_seconds=args.pace_seconds)
        failures = regressions(baseline, report, args.tolerance_pct, args.min_speedup_pct) if args.baseline else []
        if (args.max_cost_per_hour is not None and
                report["estimated_cloud_cost_usd"]["per_hour_of_input_audio"] > args.max_cost_per_hour):
            failures.append("cloud.estimated_cost")
        output = json.dumps(report, indent=2, allow_nan=False)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")
        print(output)
        if failures:
            print("Regression in " + ", ".join(failures), file=sys.stderr)
            return 1
        return 0
    except (httpx.HTTPError, OSError, ValueError, KeyError, TypeError, IndexError,
            AttributeError, wave.Error, EOFError, csv.Error) as exc:
        parser.error(f"benchmark failed ({type(exc).__name__}) {exc}")


if __name__ == "__main__":
    sys.exit(main())
