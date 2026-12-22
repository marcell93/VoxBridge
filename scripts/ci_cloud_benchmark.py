#!/usr/bin/env python3
"""Bounded real A/B benchmark. Only the checked-in synthetic prompts go to Groq."""
from __future__ import annotations

import argparse
import csv
import json
import os
from contextlib import contextmanager
from pathlib import Path
import subprocess
import sys
import time

import httpx

import bench_speech as bench

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/es.csv"
REPEATS = 2
PACE_SECONDS = 7
MODELS = ("groq", "groq-large")
PIPER_REPO = "rhasspy/piper-voices"
PIPER_SUBDIR = "en/en_US/lessac/medium"
PIPER_NAME = "en_US-lessac-medium.onnx"


def prepare(folder):
    from huggingface_hub import hf_hub_download, snapshot_download
    from faster_whisper.utils import download_model

    folder.mkdir(parents=True, exist_ok=True)
    audio = folder / "audio"
    audio.mkdir(exist_ok=True)
    with MANIFEST.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            # Manifest is public synthetic text, not user recordings.
            raw = folder / "source.wav"
            subprocess.run(["espeak-ng", "-v", "es-419", "-s", "148",
                            "-w", str(raw), row["text"]], check=True)
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                            "-i", str(raw), "-ac", "1", "-ar", "16000",
                            "-c:a", "pcm_s16le", str(audio / row["wav"])], check=True)
            raw.unlink()
    clips, digest = bench.read_corpus(MANIFEST, audio)
    if len(clips) != 12 or any(c.duration_ms > 10000 for c in clips):
        raise ValueError("CI corpus must be exactly 12 synthetic clips, at most 10 s each")
    print(f"Generated {len(clips)} synthetic excerpts, corpus {digest}", flush=True)

    voice_path = hf_hub_download(PIPER_REPO, filename=PIPER_NAME, subfolder=PIPER_SUBDIR)
    hf_hub_download(PIPER_REPO, filename=PIPER_NAME + ".json", subfolder=PIPER_SUBDIR)
    whisper_path = download_model("small")
    # Cache only the files Marian needs; Transformers loads the cached repo offline.
    snapshot_download("Helsinki-NLP/opus-mt-es-en", allow_patterns=[
        "config.json", "generation_config.json", "pytorch_model.bin", "model.safetensors",
        "source.spm", "target.spm", "vocab.json", "tokenizer_config.json",
        "special_tokens_map.json"])
    (folder / "models.json").write_text(json.dumps(
        {"whisper": whisper_path, "piper": voice_path}), encoding="utf-8")


def environment(folder):
    models = json.loads((folder / "models.json").read_text(encoding="utf-8"))
    env = dict(os.environ)
    # Never pass paid credentials or GitHub tokens to the local engines.
    for key in ("GROQ_API_KEY", "DEEPGRAM_API_KEY", "GH_TOKEN", "GITHUB_TOKEN"):
        env.pop(key, None)
    env.update({"VOXBRIDGE_WHISPER_MODEL": models["whisper"],
                "VOXBRIDGE_PIPER_MODEL": models["piper"],
                "VOXBRIDGE_WHISPER_THREADS": "3", "VOXBRIDGE_WHISPER_COMPUTE": "int8",
                "VOXBRIDGE_WHISPER_DEVICE": "cpu",
                "VOXBRIDGE_WHISPER_BEAM_SHORT": "2", "VOXBRIDGE_WHISPER_BEAM": "2",
                "VOXBRIDGE_SAVE_CLIPS": "0", "VOXBRIDGE_WHISPER_CONTEXT": "0",
                "VOXBRIDGE_STT_LEXICON": "hints", "VOXBRIDGE_MT_THREADS": "3",
                "VOXBRIDGE_MT_PRELOAD": "es-en", "OMP_NUM_THREADS": "3",
                "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "PYTHONUNBUFFERED": "1"})
    return env


@contextmanager
def service(client, folder, script, port, env, *args):
    log_path = folder / (script + "-" + str(port) + ".log")
    with log_path.open("wb") as log:
        proc = subprocess.Popen([sys.executable, str(ROOT / "scripts" / script), *args],
                                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"{script} stopped before readiness; see service log")
                try:
                    result = client.get(f"http://127.0.0.1:{port}/health", timeout=5)
                    if result.status_code == 200 and result.json().get("ok") is True:
                        break
                except (httpx.HTTPError, ValueError):
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f"{script} health timed out")
            yield
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def write_report(folder, name, report):
    (folder / f"{name}.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # This report contains aggregate values only; no tokens/credentials.
    print(f"{name} report: {json.dumps(report, allow_nan=False)}", flush=True)


def table(reports):
    baseline = reports.get("local")
    header = ["| Mode | STT p50 ms | MT p50 ms | TTS p50 ms | Total p50/p95 ms | WER | Critical / empty | Est. USD per input audio hour | Gate |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for name, r in reports.items():
        t, q = r["timings"], r["quality"]
        cost = r.get("estimated_cloud_cost_usd", {}).get("per_hour_of_input_audio", 0.)
        gate = "reference"
        if name != "local":
            failures = bench.regressions(baseline, r, 10, 30) if baseline else ["no baseline"]
            if cost > .25:
                failures.append("estimated cost")
            gate = ", ".join(failures) if failures else "quantitative gate passed"
        header.append(f"| {name} | {t['stt']['p50_ms']:.0f} | {t['mt']['p50_ms']:.0f} | "
                      f"{t['tts']['p50_ms']:.0f} | {t['total']['p50_ms']:.0f}/{t['total']['p95_ms']:.0f} | "
                      f"{q['wer_pct']:.2f}% | {q['critical_mismatches']} / {q['empty']} | "
                      f"{cost:.4f} | {gate} |")
    header.append("\nSynthetic Spanish speech; two passes per provider, warm-up excluded. "
                  "Quota pacing excluded from timings. No live-call or general accuracy claim. "
                  "Human review of translation is still required.")
    return "\n".join(header) + "\n"


def run(folder):
    key = os.environ.get("GROQ_API_KEY", "").strip()
    if not key:
        raise ValueError("GROQ_API_KEY repository secret is not configured")
    clips, digest = bench.read_corpus(MANIFEST, folder / "audio")
    if len(clips) != 12 or any(c.duration_ms > 10000 for c in clips):
        raise ValueError("refusing unbounded or non-CI corpus")
    env = environment(folder)
    reports = {}
    errors = []
    with httpx.Client(timeout=120, trust_env=False, follow_redirects=False) as client:
        with service(client, folder, "piper_http_server.py", 8081, env):
            try:
                with service(client, folder, "whisper_http_server.py", 8080, env), \
                     service(client, folder, "mt_http_server.py", 8082, env):
                    reports["local"] = bench.run(client, clips, digest, full=True,
                                                  repeats=REPEATS, show_text=True)
                    write_report(folder, "local", reports["local"])
            except (RuntimeError, httpx.HTTPError, ValueError) as exc:
                errors.append(f"local: {type(exc).__name__}: {exc}")
                print(errors[-1], file=sys.stderr, flush=True)

            # Only this process receives the key. No automatic retries, at most
            # 36 requests per stage/model even if all warm-up attempts are empty.
            for model in MODELS:
                try:
                    with service(client, folder, "cloud_http_server.py", 8084,
                                 env | {"GROQ_API_KEY": key}, "--allow-cloud", "--stt", model):
                        reports[model] = bench.run(client, clips, digest, full=True,
                                                   repeats=REPEATS, show_text=True, cloud=True,
                                                   pace_seconds=PACE_SECONDS)
                        write_report(folder, model, reports[model])
                except (RuntimeError, httpx.HTTPError, ValueError) as exc:
                    errors.append(f"{model}: {type(exc).__name__}: {exc}")
                    print(errors[-1], file=sys.stderr, flush=True)
                    (folder / f"{model}-error.txt").write_text(errors[-1] + "\n", encoding="utf-8")
                    # Stop on API errors; no implicit retry / extra spend.
                    break
    summary = "# Groq hybrid A/B benchmark\n\n" + table(reports)
    if errors:
        summary += "\nIncomplete runs: " + "; ".join(errors) + "\n"
    (folder / "summary.md").write_text(summary, encoding="utf-8")
    print(summary, flush=True)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(summary)
    return 1 if errors else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run"])
    parser.add_argument("--folder", required=True, type=Path)
    args = parser.parse_args()
    folder = args.folder.resolve()
    if args.mode == "prepare":
        prepare(folder)
        return 0
    return run(folder)


if __name__ == "__main__":
    sys.exit(main())
