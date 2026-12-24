# AssemblyAI streaming POC

> **Historical research record.** Paid live profiles and legacy paid workflows have been retired. Commands and provider recommendations below describe the historical experiments, not current setup instructions. The current live runtime is local-only; use [LOCAL_CPU.md](LOCAL_CPU.md) and [LOCAL_REFERENCE.md](LOCAL_REFERENCE.md).

Experimental loopback gateway with the **same TCP protocol** as
[STREAMING.md](STREAMING.md) (Soniox), but backed by
[AssemblyAI real-time translation](https://www.assemblyai.com/docs/streaming/real-time-translation):
`assemblyai-stt-3-7-realtime-agent` + **LLM Gateway** (`gemini-2.5-flash-lite` by default).

This is a **proof of concept** only: no guarded Groq fallback, no Rust profile switch.
Use it to compare quality and latency against Soniox on your own clips.

## Setup

```powershell
python -m pip install "websockets==16.0"

# .env
# VOXBRIDGE_ALLOW_CLOUD=1
# ASSEMBLYAI_API_KEY=...
```

Get a key: [AssemblyAI dashboard](https://www.assemblyai.com/dashboard/).

## Run the gateway (port 8086)

Soniox stays on **8085**; AssemblyAI POC defaults to **8086**.

```powershell
python scripts/assemblyai_streaming_gateway.py --allow-cloud --context software
```

Optional env:

| Variable | Default |
| --- | --- |
| `ASSEMBLYAI_SPEECH_MODEL` | `assemblyai-stt-3-7-realtime-agent` |
| `ASSEMBLYAI_LLM_MODEL` | `gemini-2.5-flash-lite` |
| `VOXBRIDGE_ASSEMBLYAI_MT` | `auto` if `GROQ_API_KEY` is set, else `gateway` |

**MT modes** (`--mt`):

- `auto` — try AssemblyAI LLM Gateway; if the account has no model access, fall back to **Groq** translation per turn (recommended with your existing `GROQ_API_KEY`).
- `groq` — AssemblyAI STT only + Groq MT (no LLM Gateway).
- `gateway` — AssemblyAI LLM Gateway only (needs LLM Gateway enabled on your AssemblyAI project).

Cheaper STT (no agent extras): `--speech-model assemblyai-stt-3-7-realtime`.

## Scripted eval (3 Spanish clips, paced)

In one terminal, start the gateway. In another:

```powershell
python scripts/assemblyai_poc_eval.py --allow-cloud
```

Results: `bench-local/assemblyai-poc-results.json` (gitignored under `bench-local/`).

## Try with VoxBridge + Piper

Keep `configs/streaming-cpu.toml` (`stt = "soniox"` is only a label for the streaming
worker). Point the Rust client at the POC port:

```powershell
$env:VOXBRIDGE_STREAMING_GATEWAY_PORT = "8086"
python scripts/assemblyai_streaming_gateway.py --allow-cloud --context software
cargo run --release -- run --mode outbound-only --config voxbridge-streaming.toml
```

## Cost note

AssemblyAI bills **open WebSocket time** on the speech model plus **LLM Gateway tokens**
per finalized turn. See [COSTS.md](COSTS.md) and
[AssemblyAI pricing](https://www.assemblyai.com/pricing). This path is usually **more
expensive per wall-clock hour** than Soniox continuous streaming, but may reduce ASR errors
on noisy or accented speech (vendor benchmarks; not a guarantee for rioplatense calls).

## Limitations

- Translation arrives **per turn**, after end-of-turn detection (not Soniox-style mid-sentence MT tokens).
- No `VOXBRIDGE_SONIOX_GUARD` equivalent in this POC.
- EU residency: confirm AssemblyAI region docs before production use; this POC uses `streaming.assemblyai.com`.