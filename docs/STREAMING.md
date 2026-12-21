# Experimental streaming speech translation

The measured Groq Turbo hybrid remains the default for new configurations.
Soniox is an experimental alternative: capture 20 ms PCM frames continuously,
stream them through a local TCP gateway to Soniox's real-time WebSocket,
and receive STT + translation concurrently. This replaces the batch STT and
MT stages; Piper remains the local TTS engine. Stable translated sentences or
endpoint-completed fragments go to TTS in order, not provisional text. No
promise of mid-sentence audio: Soniox decides when tokens become final; an
unfinished phrase may require the endpoint. Provisional **source** captions
may update as the person speaks. Final transcript and MT are emitted at
endpoint/EOF. Synthesis does not hold up capture.

## Run from the repo root

Install the optional dependency and set the API key **in your shell** (never
commit a key or put it in TOML; use a repository Actions secret for CI).
The regular Piper setup from [CLOUD.md](CLOUD.md) is still required.

```powershell
python -m pip install websockets==16.0
# Set SONIOX_API_KEY securely in this terminal/environment before running:
python scripts/streaming_gateway.py --allow-cloud
# In a separate terminal with the Piper server running:
cargo run -- init-config --profile streaming --path voxbridge-streaming.toml
# Edit device names in voxbridge-streaming.toml before running:
cargo run --release -- run --mode outbound-only --config voxbridge-streaming.toml
```

Set the real microphone/virtual cable in the config. Wait for STREAM READY
before speaking. The provider accepts es/en in both directions, but the
example and live benchmark are outbound es→en only; a bilingual TTS endpoint
or target-language voice is necessary for inbound Spanish. Do not use the
English Piper voice for Spanish. GUI session may be configured with the
streaming profile as well. Local batch and Groq configs still work.

## Privacy / latency limits

* Gateway binds only 127.0.0.1:8085, requires explicit --allow-cloud, and uses
  SONIOX_API_KEY only in the authenticated WebSocket upgrade to Soniox.
  Trusted local machine only: other processes on the machine can access the
  loopback gateway while it is running. Close it when done.
* Continuous active audio (including silence) is sent to Soniox and can be
  billable for the full connection duration. No cloud stream when processing
  is disabled. Echo-blocked samples are replaced with zeroed PCM. Turning off
  master cancels pending stream and synthesis; PCM already delivered to the
  existing playback device may still play out. No blind reconnect/fallback;
  toggle master off/on to re-arm on failure.
* Bounded capture and speech queues surface overload instead of indefinitely
  delaying a conversation. TTS remains sentence-based, not streaming PCM.
  There is no guarantee of natural turn-taking, interruption or simultaneous
  speaker handling. Real call and regional network measurements remain needed.
* Endpoint delay is configured for 500 ms; the actual delay depends on
  the provider. Regional selection and routing are not yet implemented.
* Cloud documentation: [WebSocket protocol](https://docs.soniox.com/api-reference/stt/websocket-api),
  [streaming translation](https://docs.soniox.com/translation/stt-translation/rt-translation).

## Reproducible paid benchmark

Owner adds `run-streaming-benchmark` to this same-repository PR (or manually
dispatches workflow once available). Ordinary CI never sends paid audio.
Requires Actions secrets SONIOX_API_KEY and GROQ_API_KEY. The fixed synthetic
12-clip Spanish corpus from the prior benchmark plus two longer multi-sentence
clips is replayed with warmed Piper. One pass each, one independent warm-up;
bounded input, no automatic retries. CI uses the same loopback gateway
protocol as the Rust worker. No recordings of actual users. Groq gets the
same complete clips plus a modeled 300 ms VAD delay. Soniox receives 100 ms
real-time chunks and 1.5 seconds of silence before explicit EOF.

Metrics: first stable spoken translation, first complete synthesized WAV
relative to clip start/end, before-source-end count, before-EOF count, STT
WER/critical numeric/negation mismatch, and whether spoken text matches final
translation. Connection establishment separately reported. These are
first-audio-ready measurements, not actual Slack/Teams audio delivery.
Review synthetic translations for meaning; WER measures STT, not MT quality.
Use short/long subset comparisons and inspect tails, not only averages.

## Real funded A/B result — 2026-12-21

[Successful GitHub Actions run 50919835384](https://github.com/marcell93/VoxBridge/actions/runs/50919835384)
on commit `dc1c6ba`. The earlier funded run
[50919235935](https://github.com/marcell93/VoxBridge/actions/runs/50919235935)
completed nine clip timings (35–362 ms, median 140 ms) before an empty output
stopped the harness. The corrected harness records missing results as failures,
checkpoints every public synthetic sample, and does not retry them or count
them as zero-latency successes.

| Corpus | Provider | First audio after source clip p50/p95 | Completed | Audio ready before clip ended | STT WER | Critical STT mismatches |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 12 short | Groq Turbo | 772 / 963 ms (n=12) | 12/12 | 0/12 | 3.85% | 0 |
| 12 short | Soniox | 155 / 341 ms (n=10) | 10/12 | 0/12 | 25.00% | 1 |
| 2 long | Groq Turbo | 889 / 1106 ms (n=2) | 2/2 | 0/2 | 2.33% | 1 |
| 2 long | Soniox | -8500 / -7678 ms (n=2) | 2/2 | 2/2 | 4.65% | 1 |
| All 14 | Groq Turbo | 773 / 1106 ms (n=14) | 14/14 | 0/14 | 3.16% | 1 |
| All 14 | Soniox | 152 / 341 ms (n=12) | 12/14 | 2/14 | 15.79% | 2 |

Negative first-audio delay means **the first translated WAV was synthesized
before the source recording ended**, not that the entire translation was
available before then. Soniox reduced short-clip median first-audio delay
by 79.9% versus Groq with modeled local 300 ms VAD; missing outputs are
excluded from latency percentiles but included in completeness and WER.
For all successful outputs, normalized spoken chunks matched the final
MT text (12/14 Soniox and 14/14 Groq, counting failures).

Review of the public synthetic transcripts found two empty Soniox turns
(“¿Podés compartir tu pantalla?” and “Ya revisé el pull request.”), incorrect
recognition of “servidor” as “ritmo” or “cerebro”, including one invented
negation (“El cerebro no funciona” instead of “El servidor funciona”).
Groq completed all turns and preserved those meanings. The numeric
mismatch in the long corpus arises from the literal scorer comparing
“cincuenta” with “50”; both providers correctly conveyed the number.
Both providers also translated the regional phrase “jueves de mañana”
as “tomorrow, Thursday” rather than “Thursday morning”; real regional
speech and translation semantics remain requirements.

**Decision:** keep Groq Turbo hybrid as the default; streaming remains
opt-in. Soniox proves the latency architecture but fails the completeness
and recognition quality gate. No claim of true call latency or WER on
real human speech. Next investigate missing output, domain-language context,
confidence/quality checks and a carefully deduplicated fallback, then
re-test real voice, regional networks, playback/last-audio lag and
bidirectional TTS. Automatic fallback must not replay overlapping audio or
pretend it can detect every mistranslation.
