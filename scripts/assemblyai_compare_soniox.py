#!/usr/bin/env python3
"""Replay Soniox-problem clips through the AssemblyAI POC gateway."""
from __future__ import annotations

import argparse
import asyncio
import json
import re
from pathlib import Path

from assemblyai_poc_eval import load_pcm, stream_wav
from load_env import cloud_opt_in, load_repo_env

CORPUS = Path(__file__).resolve().parents[1] / "bench-local" / "soniox-eval"
SONIOX = CORPUS / "results-final.json"
GROQ_REF = CORPUS / "conversation-groq-ref.json"

# Clips that failed qualitatively or had fallback / high WER in Soniox final run.
DEFAULT_IDS = [
    "tts-es-04",  # voseo → past (Soniox fallback)
    "fleurs-en-02",  # Lakkha Singh hallucination
    "fleurs-en-06",  # partial garble
    "conv-ar-01",  # low confidence / fragmentación
    "conv-ar-06",  # no final translation
    "conv-ar-07",  # invertiste → reverse
    "conv-ar-03",
    "conv-ar-00",
]


def norm_words(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"[^\w\sáéíóúñü]", " ", text, flags=re.I)
    return [w for w in text.split() if w]


def wer(ref: str, hyp: str) -> float | None:
    r, h = norm_words(ref), norm_words(hyp)
    if not r:
        return None
    # Levenshtein at word level
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j
    for i, rw in enumerate(r, 1):
        for j, hw in enumerate(h, 1):
            cost = 0 if rw == hw else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
    return 100.0 * d[len(r)][len(h)] / len(r)


async def main_async(port: int, clip_ids: list[str]):
    soniox_rows = {r["id"]: r for r in json.loads(SONIOX.read_text(encoding="utf-8"))["rows"]}
    groq_ref = {r["id"]: r for r in json.loads(GROQ_REF.read_text(encoding="utf-8"))}
    manifest = {r["id"]: r for r in json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))}
    audio_dir = CORPUS / "audio"
    out = []
    for cid in clip_ids:
        row = manifest[cid]
        pcm = load_pcm(audio_dir / row["wav"])
        source, target = row["source"], row["target"]
        print(f"=== {cid} ({source}->{target}) ===", flush=True)
        try:
            aa = await stream_wav(port, cid, pcm, source=source, target=target)
        except Exception as exc:
            aa = {"error": str(exc), "transcript": "", "translation": "", "speech": []}
        sx = soniox_rows.get(cid, {})
        ref = row.get("text") or ""
        groq = groq_ref.get(cid, {}).get("groq", "")
        sc_ref = groq if cid.startswith("conv-ar") and groq else ref
        result = {
            "id": cid,
            "soniox_heard": sx.get("heard", ""),
            "soniox_translation": sx.get("translation", ""),
            "soniox_fallback": sx.get("fallback", []),
            "assemblyai_stt": aa.get("transcript", ""),
            "assemblyai_mt": aa.get("translation", ""),
            "assemblyai_speech": aa.get("speech", []),
            "first_speech_ms": aa.get("first_speech_ms"),
            "error": aa.get("error"),
            "wer_vs_label_pct": wer(ref, aa.get("transcript", "")) if ref and not cid.startswith("conv-ar") else None,
            "wer_vs_groq_stt_pct": wer(sc_ref, aa.get("transcript", "")) if sc_ref else None,
            "wer_soniox_vs_groq_pct": groq_ref.get(cid, {}).get("soniox_vs_groq_wer"),
        }
        out.append(result)
        print(f"  Soniox STT: {result['soniox_heard'][:120]}")
        print(f"  Soniox MT:  {result['soniox_translation'][:120]}")
        print(f"  AA STT:     {result['assemblyai_stt'][:120]}")
        print(f"  AA MT:      {result['assemblyai_mt'][:120]}")
        if result["wer_vs_groq_stt_pct"] is not None:
            print(f"  WER vs Groq ref (AA STT): {result['wer_vs_groq_stt_pct']:.1f}%  "
                  f"(Soniox was {result['wer_soniox_vs_groq_pct']}%)")
        if result.get("error"):
            print(f"  ERROR: {result['error']}")
        print(flush=True)
        await asyncio.sleep(0.5)
    dest = CORPUS.parent / "assemblyai-vs-soniox-problem-clips.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {dest}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-cloud", action="store_true")
    parser.add_argument("--port", type=int, default=8086)
    parser.add_argument("--ids", nargs="*", default=DEFAULT_IDS)
    load_repo_env()
    args = parser.parse_args()
    if not cloud_opt_in(args.allow_cloud):
        parser.error("VOXBRIDGE_ALLOW_CLOUD=1 or --allow-cloud")
    asyncio.run(main_async(args.port, args.ids))


if __name__ == "__main__":
    main()