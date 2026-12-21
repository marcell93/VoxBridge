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
