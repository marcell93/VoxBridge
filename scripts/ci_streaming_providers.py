#!/usr/bin/env python3
"""Owner-triggered paired comparison on a fixed, public, checksum-verified corpus."""
from __future__ import annotations

import argparse
import asyncio
from functools import partial
import hashlib
import json
import os
from pathlib import Path
import random

import httpx
import bench_speech as bench
from ci_cloud_benchmark import service
from ci_streaming_benchmark import stream_clip
from ci_streaming_scale import download_models, empty_result, metrics
from assemblyai_streaming_gateway import handle_client as assembly_client
from streaming_gateway import soniox_session
from provider_cooldown import RateLimitCooldown
from streaming_guard import handle_guarded_client, pooled_groq_fallback, pooled_groq_translate

MODES = ("soniox-guarded", "assembly-agent-groq", "assembly-realtime-groq")
MODELS = {"assembly-agent-groq": "assemblyai-stt-3-7-realtime-agent",
          "assembly-realtime-groq": "assemblyai-stt-3-7-realtime"}
SHARDS = 4
N = 80
FLUID_MODES = ("soniox-guarded", "soniox-fluid")
FLUID_N = 200


def select(rows, *, fluid_pair=False):
    """20 human and 20 synthetic per direction; stratify synthetic conditions."""
    if len(rows) != 1000 or len({r["id"] for r in rows}) != 1000:
        raise ValueError("Expected the prepared 1000-recording corpus")
    rng = random.Random(20261222)
    groups = []
    size = 50 if fluid_pair else 20
    for language in ("es", "en"):
        subset = [r for r in rows if r["source"] == language]
        for origin, condition, count in (("FLEURS", "original", size),
                                          ("synthetic", "clean", 30 if fluid_pair else 10),
                                          ("synthetic", "quiet", 10 if fluid_pair else 5),
                                          ("synthetic", "noise-15db", 10 if fluid_pair else 5)):
            eligible = sorted((r for r in subset if r["origin"] == origin
                               and r["condition"] == condition), key=lambda r: r["id"])
            groups.extend(rng.sample(eligible, count))
    rng.shuffle(groups)
    # Distribute language and origin evenly across all four workers.
    ordered = []
    for language in ("es", "en"):
        for origin in ("FLEURS", "synthetic"):
            ordered.append([r for r in groups if r["source"] == language and r["origin"] == origin])
    selected = []
    for shard in range(SHARDS):
        shard_rows = [r for group_index, group in enumerate(ordered)
                      for i, r in enumerate(group) if (i + group_index) % SHARDS == shard]
        if not fluid_pair:
            shard_rows = [r for group in ordered for r in group[shard*5:(shard+1)*5]]
        rng.shuffle(shard_rows)
        selected.extend(dict(r, provider_shard=shard) for r in shard_rows)
    count = FLUID_N if fluid_pair else N
    if len(selected) != count or len({r["sha256"] for r in selected}) != count:
        raise ValueError(f"Expected {count} distinct waveforms")
    if any(not 0 < r["duration_ms"] <= 25000 for r in selected):
        raise ValueError("Invalid audio duration")
    return selected


async def compare(folder, rows, shard, output, keys, *, fluid_pair=False):
    """Interleave providers per clip and rotate their order to reduce timing bias."""
    selected = [r for r in rows if r["provider_shard"] == shard]
    modes = FLUID_MODES if fluid_pair else MODES
    results, consecutive = [], dict.fromkeys(modes, 0)
    factory = partial(soniox_session, profile="tuned", context="software", endpoint_ms=800)
    async with httpx.AsyncClient(timeout=4, trust_env=False) as backup, \
            httpx.AsyncClient(timeout=20, trust_env=False) as tts, \
            httpx.AsyncClient(timeout=12, trust_env=False, follow_redirects=False,
                              headers={"Authorization": "Bearer " + keys["groq"]}) as mt:
        # Warm both local voices without sending extra paid requests.
        for language, phrase in (("en", "Ready."), ("es", "Listo.")):
            (await tts.post(bench.TTS, json={"text": phrase, "language": language})).raise_for_status()

        async def soniox(reader, writer, *, fluid=False):
            await handle_guarded_client(reader, writer, keys["soniox"], factory,
                                        partial(pooled_groq_fallback, backup),
                                        speculate_ms=0, quiet_input=True, fluid_turns=fluid,
                                        translate_only=partial(pooled_groq_translate, backup))

        cooldown = RateLimitCooldown()

        def handler(mode):
            async def assembly(reader, writer):
                await assembly_client(reader, writer, keys["assembly"],
                                      speech_model=MODELS[mode], llm_model="gemini-2.5-flash-lite",
                                      context="software", mt_mode="groq", groq_client=mt, cooldown=cooldown)
            if mode in FLUID_MODES:
                return partial(soniox, fluid=mode == "soniox-fluid")
            return assembly

        servers = {mode: await asyncio.start_server(handler(mode), "127.0.0.1", 0)
                   for mode in modes}
        try:
            for i, row in enumerate(selected):
                data = (folder / "audio" / (row["id"] + ".wav")).read_bytes()
                if hashlib.sha256(data).hexdigest() != row["sha256"]:
                    raise ValueError("Corpus checksum mismatch")
                if abs(bench.duration_ms(data) - row["duration_ms"]) > 1:
                    raise ValueError("Manifest duration mismatch")
                clip = bench.Clip(data, row["duration_ms"], bench.words(row["text"]))
                offset = (i + shard) % len(modes)
                for mode in modes[offset:] + modes[:offset]:
                    if consecutive[mode] >= 3:
                        result = empty_result(RuntimeError())
                        result["error"] = "circuit-open"
                    else:
                        try:
                            port = servers[mode].sockets[0].getsockname()[1]
                            result = await stream_clip(port, clip, tts, source=row["source"],
                                                       target=row["target"], frame_bytes=640)
                            consecutive[mode] = 0 if not result["missing"] else consecutive[mode] + 1
                        except Exception as exc:
                            result = empty_result(exc)
                            consecutive[mode] += 1
                    results.append({"sample": row, "mode": mode, "result": result})
                    output.write_text(json.dumps(results, ensure_ascii=False, indent=2))
                    print(f"{row['id']} {mode} first_wav={result['audio_after_clip_ms']} "
                          f"missing={result['missing']} error={result.get('error', '')}", flush=True)
        finally:
            for server in servers.values():
                server.close()
            await asyncio.gather(*(s.wait_closed() for s in servers.values()))


def run(folder, shard, *, fluid_pair=False):
    keys = {name: os.environ.get(env, "").strip() for name, env in (
        ("soniox", "SONIOX_API_KEY"), ("assembly", "ASSEMBLYAI_API_KEY"), ("groq", "GROQ_API_KEY"))}
    required = ("soniox", "groq") if fluid_pair else tuple(keys)
    if not all(keys[name] for name in required):
        raise ValueError("Required repository secrets are missing for this comparison")
    rows = select(json.loads((folder / "manifest.json").read_text()), fluid_pair=fluid_pair)
    models = download_models()
    env = {k: v for k, v in os.environ.items() if k not in
           ("SONIOX_API_KEY", "ASSEMBLYAI_API_KEY", "GROQ_API_KEY", "GH_TOKEN", "GITHUB_TOKEN")}
    env |= {"VOXBRIDGE_PIPER_MODEL": models["en"], "VOXBRIDGE_PIPER_MODEL_ES": models["es"]}
    with httpx.Client(timeout=60, trust_env=False) as client, \
            service(client, folder, "piper_http_server.py", 8081, env), \
            service(client, folder, "cloud_http_server.py", 8084,
                    env | {"GROQ_API_KEY": keys["groq"]}, "--allow-cloud", "--stt", "groq"):
        asyncio.run(compare(folder, rows, shard, folder / f"providers-{shard}.json", keys, fluid_pair=fluid_pair))


def aggregate(folder, corpus, *, fluid_pair=False):
    modes = FLUID_MODES if fluid_pair else MODES
    rows = select(json.loads((corpus / "manifest.json").read_text()), fluid_pair=fluid_pair)
    expected = {(r["id"], mode): r["sha256"] for r in rows for mode in modes}
    records = [r for p in sorted(folder.rglob("providers-*.json")) for r in json.loads(p.read_text())]
    actual = {(r["sample"]["id"], r["mode"]): r["sample"]["sha256"] for r in records}
    if actual != expected or len(records) != len(expected):
        raise ValueError("Incomplete or non-identical paired comparison")
    summary = {}
    for mode in modes:
        group = [r for r in records if r["mode"] == mode]
        groups = {"all": group}
        for source in ("es", "en"):
            groups[source] = [r for r in group if r["sample"]["source"] == source]
        for origin in ("FLEURS", "synthetic"):
            groups[origin] = [r for r in group if r["sample"]["origin"] == origin]
        summary[mode] = {}
        for name, subset in groups.items():
            result = metrics(subset)
            result["mt_only_recoveries"] = sum(r["result"].get("recovery_modes", []).count("translation") for r in subset)
            result["provider_errors"] = sum("error" in r["result"] for r in subset)
            cold = [r["result"]["connection_ms"] for r in subset if "connection_ms" in r["result"]]
            result["connection_ms"] = bench.stats(cold) if cold else None
            clean = [r["result"]["audio_after_clip_ms"] for r in subset
                     if not r["result"]["missing"] and r["result"]["audio_after_clip_ms"] is not None]
            result["complete_first_audio_ms"] = bench.stats(clean) if clean else None
            result["complete_within_700ms"] = sum(v <= 700 for v in clean)
            summary[mode][name] = result
    dest = folder / "provider-summary.json"
    dest.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run", "aggregate", "models"])
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--allow-cloud", action="store_true")
    parser.add_argument("--fluid-pair", action="store_true", help="Compare guarded vs fluid on 200 matched clips")
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), default=0)
    args = parser.parse_args()
    if args.mode == "run":
        if not args.allow_cloud:
            parser.error("Explicit --allow-cloud required")
        run(args.folder.resolve(), args.shard, fluid_pair=args.fluid_pair)
    elif args.mode == "models":
        download_models()
    else:
        aggregate(args.folder, args.corpus, fluid_pair=args.fluid_pair)
