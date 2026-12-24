# Experimental streaming speech translation

> **Historical research record.** Paid live profiles and legacy paid workflows have been retired. Commands and provider recommendations below describe the historical experiments, not current setup instructions. The current live runtime is local-only; use [LOCAL_CPU.md](LOCAL_CPU.md) and [LOCAL_REFERENCE.md](LOCAL_REFERENCE.md).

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

Install the optional dependency. Copy `.env.example` to `.env`, fill in
`SONIOX_API_KEY` (and `GROQ_API_KEY` if guarded recovery is on), then set
`VOXBRIDGE_ALLOW_CLOUD=1`. Never commit `.env` or put keys in TOML.
The regular Piper setup from [CLOUD.md](CLOUD.md) is still required.
Hourly spend estimates: [COSTS.md](COSTS.md).

```powershell
python -m pip install websockets==16.0
# .env: SONIOX_API_KEY, VOXBRIDGE_ALLOW_CLOUD=1, VOXBRIDGE_SPEECH=soniox
# Guarded recovery also needs GROQ_API_KEY and the Groq gateway on :8084.
python scripts/cloud_http_server.py --stt groq
python scripts/streaming_gateway.py
# Equivalent explicit flags:
# python scripts/streaming_gateway.py --allow-cloud --fallback-groq --context software --quiet-input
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
  billable for the full connection duration. Public real-time translation
  pricing is about USD 0.18 per stream hour; see [COSTS.md](COSTS.md).
  Guarded mode (`VOXBRIDGE_SONIOX_GUARD=1`) bills per turn instead.
  No cloud stream when processing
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

## Quality optimization and guarded Groq recovery (experimental)

Two independently selectable options:

* `--profile tuned` biases the known source language more strongly, uses
  a more conservative 800 ms maximum endpoint delay (override with
  `--endpoint-ms 500..3000`), waits through fillers with
  `endpoint_sensitivity=-0.3`, and generic workplace/Rioplatense context,
  including a short spoken-language `text` hint. Select `--context software`
  (or `VOXBRIDGE_SONIOX_CONTEXT=software`) for a broad IT glossary and
  translation pairs such as `jueves de mañana` → `Thursday morning` and
  Rioplatense imperatives such as `compartí la pantalla` → `share the screen`.
  Everyday words such as `screen`/`pantalla` are left out of `terms` so they
  do not bias unrelated speech. Do not force a software glossary on unrelated
  conversations. This is a provider hint, not rewriting or replacing words
  in transcripts. `--profile baseline` retains the previous Soniox settings
  for comparisons.
* `--fallback-groq` explicitly opts into bounded local turn detection
  (200 ms preroll, 100 ms voice in that window, 600 ms pause, configurable
  RMS threshold default .012), a Soniox connection per local turn, and
  a confidence gate for final endpoints. Source-token confidence is
  weighted by alphanumeric character count. The default .70 threshold
  is experimental and configurable (`--min-confidence`). The gate also
  rejects a longer translation that mostly copies the source words, and
  rejects a Rioplatense imperative such as `compartí` that was translated
  as English past tense (`I shared`).
  Provisional tokens remain captions. Accepted endpoints can play before the local
  turn ends; no speech is emitted on an uncertain endpoint. With
  `--quiet-input`, turn continuation is judged on the boosted signal, gain
  can rise up to 128x, and the local pause is at least 1400 ms, so
  low-volume conversation is not split into fragments.

Start the existing Groq gateway **separately** with GROQ_API_KEY and explicit
cloud opt-in, as well as Piper. Then start the Soniox gateway with its key:

```powershell
python scripts/cloud_http_server.py --allow-cloud --stt groq
# separate terminal:
python scripts/streaming_gateway.py --allow-cloud --profile tuned --context software --fallback-groq
```

The guard retains at most 25 seconds of PCM in RAM per turn (no disk writes).
If there is no valid translation or the gate rejects the first endpoint,
it may transcribe and translate the complete local turn using the local
Groq gateway on 127.0.0.1:8084. If Whisper is rate-limited or empty, the
guard translates the rejected Soniox transcript instead of dropping the turn. There is at most one fallback per local turn,
a ten-second deadline, and no automatic retry. If ANY translated speech
was already emitted, the guard never replays the whole turn; it warns and
omits the uncertain tail instead. This makes deduplication conservative:
high-confidence semantic errors are still possible and warnings are
incomplete outputs, not successes. A provider/network error stops the
stream; recovery is not automatic failover for infrastructure failures.
Client disconnect (mute/stop) cancels both active turns and pending recovery.
The local energy gate can miss very quiet speech/noise, and live backlogs
are bounded; test on actual microphones before promotion.

`STREAM FALLBACK` / `STREAM WARNING` appear in the Rust live event feed.
The regular streaming profile and measured default Groq hybrid remain
separate. Guarded mode makes an additional cloud provider receive the
captured turn when fallback is triggered; this is explicit, never hidden.
Scope: ES→EN sample config and live experiments, both language directions
implemented, bilingual TTS and human speech validation still pending.

### Quality experiment

Owner-only label `run-streaming-quality` launches a bounded paid comparison
between continuous tuned Soniox and the turn-aware guarded mode using the
same tuned context. Same 14 synthetic clips, plus four held-out phrases
generated at varied rates with eSpeak es/es-419 (not human recordings).
Each mode has one separate warm-up and one measured pass. A clean local
Piper model is shared. Metrics include p50/p95 first WAV ready, completeness,
critical STT errors, fallback attempts, omitted-tail warnings,
before-source-end audio, and an **ideal** sequential playback-end estimate
from synthesized WAV durations. No paid test on normal pushes.
Thresholds are hypotheses to measure, not accuracy guarantees.

### Measured quality experiment — 2026-12-21

[Successful owner-triggered workflow 50923190448](https://github.com/marcell93/VoxBridge/actions/runs/50923190448)
on `ae90c5b`. Ordinary headless CI also passed. One measured pass per mode,
same local Piper voice and fixed generated audio: the 14 original clips
plus four held-out prompts at varied eSpeak speeds/voices.

| Corpus / mode | First audio after clip p50 / p95 (ms) | Complete | Early audio | WER | Critical STT | Fallback turns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 12 short / tuned | 107 / 338 (n=10) | 10/12 | 0/12 | 19.23% | 0 | 0 |
| 12 short / guarded | 186 / 2146 (n=12) | 12/12 | 1/12 | 3.85% | 0 | 2 |
| 2 long / tuned | -8426 / -7671 (n=2) | 2/2 | 2/2 | 2.33% | 1 | 0 |
| 2 long / guarded | -8417 / -7655 (n=2) | 2/2 | 2/2 | 2.33% | 1 | 0 |
| 4 holdout / tuned | 142 / 296 (n=4) | 4/4 | 0/4 | 6.90% | 0 | 0 |
| 4 holdout / guarded | 148 / 345 (n=4) | 4/4 | 0/4 | 6.90% | 0 | 0 |
| All 18 / tuned | 116 / 338 (n=16) | 16/18 | 2/18 | 10.48% | 1 | 0 |
| All 18 / guarded | 148 / 2146 (n=18) | 18/18 | 3/18 | 4.03% | 1 | 2 |

Historical identical 12-clip corpus: Groq Turbo batch 772/963 ms, 12/12,
3.85% WER; original Soniox 155/341 ms (n=10), 10/12, 25% WER. These
historical rows were measured on a different runner invocation. The tuned
context corrected “servidor” in both short examples, including the previous
invented negation, but still missed the same two prompts. The Groq guard
recovered both: “¿Podés compartir tu pantalla?” at 2146 ms and “Ya revisé
el pull request.” at 1907 ms. Only two of 18 clips invoked Groq recovery;
zero warnings, spoken text matched final MT for 18/18 guarded clips.
Thus the same 12-clip WER improved from 25% to 3.85%, with 100% completion
and a 186 ms median first-audio-ready delay (75.9% below historical Groq).
The p95 of 2146 ms is worse than historical Groq, because of the recovery
tail. Long clips still produced first audio about 7.7–8.4 seconds early.

Quality limitations: the long-corpus numeric mismatch is the reference
spelling “cincuenta” vs transcription “50”, not a changed quantity.
However the fourth holdout question (“¿Me mandás el enlace cuando termine
la llamada?”) was interpreted as a past statement despite high estimated
confidence (about .94 guarded). “Jueves de mañana” is still translated
incorrectly. Confidence and WER cannot guarantee semantic correctness.
The benchmark publishes ideal sequential playout-end estimates in JSON
artifacts, not actual device/remote-call measurements.

**Decision:** guarded streaming is now the recommended *experimental*
streaming route for a hands-on trial. Keep Groq Turbo as the application
default: recovery p95 misses the proposed 700 ms target, corpus is small
and synthetic, and semantic/real-voice validation is still required.
Next experiment: begin recovery earlier on speech with no provisional
output, use a small calibrated local-VAD deadline, without double
publishing competing audio or incurring Groq on all normal turns.
Investigate semantic/context improvements separately and test real
consented ES/EN audio, including Rioplatense speech and noisy calls.

## Larger bilingual experiment (200+ distinct utterances)

The checked-in `benchmarks/bilingual-dialogues.tsv` contains 100 authored
Spanish/English reference pairs (200 distinct audio utterances), including
Rioplatense expressions, questions, numbers, negations, support, IT, dates,
long turns and corrections. Preparation varies eSpeak NG voices and rates,
adds deterministic 15 dB additive noise or lower gain to a subset, and attempts
20 Spanish + 20 English public human read-speech samples from the validation
split of [Google FLEURS](https://huggingface.co/datasets/google/fleurs)
(CC BY 4.0; dataset authors: Google; pinned per-language revisions and source
IDs in the manifest). Human audio is optional and never replaced with fake
human recordings. No private microphone audio is used.

The new owner-only workflow label `run-streaming-scale` explicitly spends
credits. It runs the early recovery route on every unique clip and the previous
late recovery on 40 paired examples, using real-time 20 ms PCM capture frames
and warmed bilingual Piper voices. It reports raw WER separately by direction,
origin and conditions, completeness, p50/p95 first WAV-ready latency, ideal
serialized playback completion, speculative requests and actual recoveries.
Number formatting can inflate raw WER/lexical mismatches; neither those
metrics nor spoken-text equality proves semantic translation accuracy.
Missing samples remain in the denominator; failed/incomplete runs retain
partial results. The aggregate requires each expected sample/mode exactly once.

Opt-in experimental gateway flags:

```bash
python scripts/streaming_gateway.py --allow-cloud --fallback-groq --context software --speculate-ms 300 --hangover-ms 600
```

This starts **at most one speculative Groq request per local turn** after
300 ms of silence if there is no provisional STT or Soniox has rejected a
segment. It overlaps recovery with Soniox finalization and reuses a loopback HTTP
client. If voice resumes, the candidate is discarded; one ordinary full-turn
recovery may still be necessary. If Soniox commits speech, backup is discarded.
Speculation can incur charges even if discarded. It remains disabled by
default, and Groq Turbo remains the stable default profile pending the results.
A configurable 300–1200 ms local hangover allows tuning; lower settings can
split natural pauses, so validate before reducing them.

Piper's optional `VOXBRIDGE_PIPER_MODEL_ES` sets a Spanish voice in addition to
the existing `VOXBRIDGE_PIPER_MODEL`. Both are preloaded and cached.
Without the optional model the legacy single-voice behavior is unchanged.

For latency/data residency, `--region us|eu|jp|in` selects the documented
[Soniox regional endpoint](https://docs.soniox.com/data-residency). Use a key
created for that region; no automatic cross-region credential or audio
 forwarding. The existing key and CI test retain the US region. A regional
 comparison requires authorized separate project keys. Actual device playback,
 interruptible translations and live two-person calls still require local tests.

### Opt-in incremental Piper PCM playback

For modern Piper (the tested package is `piper-tts==1.9.2`), the local
`/v1/tts-stream` endpoint returns framed native mono PCM16, one synthesized
sentence at a time (a length header, audio bytes, and a zero-length terminal
frame). Set in the streaming profile TOML:

```toml
[providers]
# Keep the existing STT / translator settings.
tts = "http-stream"
tts_endpoint = "http://127.0.0.1:8081/v1/tts-stream"
```

The Rust streaming pipeline validates framing and sample rate, converts each
chunk to pipeline PCM, and forwards it without waiting for the rest of the
utterance. It estimates the serial playback horizon for echo suppression rather
than shortening echo hold on a later short fragment. Existing WAV, clone TTS
and dummy providers still work unchanged; the experimental mode requires
modern Piper and is not enabled automatically. It is sentence-chunk streaming,
not incremental acoustic generation inside a sentence. Device buffers,
overlapping speakers and interruptions still need local audio tests. An
independent, no-secret, CPU-only label `run-piper-streaming` compares 20
identical short/multi-sentence prompts in both modes.

## Measured scale and Piper results (2026-12-21)

[Scale run 50926139717](https://github.com/marcell93/VoxBridge/actions/runs/50926139717)
completed **240 unique clips + 40 paired late-recovery runs = 280 measured runs**.
There were 200 synthetic prompts and 40 actual FLEURS read-speech recordings.
First full Piper WAV ready relative to source clip end (missing audio excluded
from percentiles, but not completion or WER):

| Route/subset | Complete | WER | p50/p95 ms |
|---|---:|---:|---:|
| Early all | 225/240 | 25.22% | 246/1500 |
| Early Spanish→English | 120/120 | 14.57% | 247/1500 |
| Early English→Spanish | 105/120 | 34.51% | 239/596 |
| Early synthetic | 200/200 | 16.39% | 266/1517 |
| Early human | 25/40 | 41.86% | -292/347 |
| Paired early (old clean-only subset) | 40/40 | 10.38% | 204/437 |
| Paired late (same clips) | 40/40 | 10.38% | 114/525 |

Failed human clips were exclusively 15 low-volume English recordings; inspecting
their original PCM confirmed every 20 ms frame had RMS below the fixed .012
local VAD cutoff. **No inference was even attempted for those clips**. The
old fixed detector found only 5/20 human English utterances; an offline replay
of the exact input WAVs with the new `--quiet-input` mode found 20/20 and
retained onset detection on all other 220 clips. This is local onset detection
only, not proof of cloud transcription. The new opt-in preroll noise-floor
heuristic freezes the threshold per turn and applies capped gain (up to 64×,
with fast reduction on louder frames and peak limits). It is not a neural VAD
or a general noise canceller. Ordinary guard behavior unchanged.

`run-quiet-retest` repeats the same 40 FLEURS clips and 40 stratified synthetic
controls from the exact prior artifact, not regenerated samples, to measure
the quiet-input change and assess regressions. The run is owner-only and uses
a seven-day retained corpus; a subsequent fresh scale run may be supplied.

The first paid experiment's two paired fallback turns went from 2020→1517 ms
and 1933→1500 ms with early recovery, but the clean-only paired median was
slower (114→204 ms) and p95 improved (525→437 ms); 23 speculative starts and
13 recoveries over 240 clips. This does not justify switching defaults.
Future paired selection is stratified across clean, quiet and noisy controls.
Offline rescoring adds conservative integer normalization (all early WER
23.76%, vs raw 25.22%) and target reference character overlap / numeric
warnings; neither is a semantic accuracy measure.

[Local Piper benchmark 50926887593](https://github.com/marcell93/VoxBridge/actions/runs/50926887593)
on 20 utterances, same warmed bilingual voices, no paid API:

| Text length | Full WAV first p50/p95 ms | First PCM frame p50/p95 ms |
|---|---:|---:|
| Short (10) | 39/49 | 39/48 |
| Long (10) | 204/233 | 62/199 |
| All (20) | 49/225 | 47/134 |

The long-utterance median improved by 69.6%; measurement stops at first
complete audio frame, not actual output hardware. Streaming total synthesis
time was 211/290 ms (long p50/p95). Keep experimental settings opt-in until
real call testing and translation semantic review.

### Quiet-input retest result

[Run 50928260311](https://github.com/marcell93/VoxBridge/actions/runs/50928260311)
completed all four paid shards and aggregate scoring: **80/80 exact matched
clips measured**, using the original checksum-verified waveform artifacts.
No additional synthetic voices were passed off as human recordings.

| Group | Old completion → quiet input | Old WER → quiet input WER | Quiet input integer-normalized WER | Quiet input p50/p95 ms |
|---|---:|---:|---:|---:|
| All matched clips | 65/80 → 80/80 | 36.17% → 7.30% | 5.77% | 194/754 |
| Human read speech | 25/40 → 40/40 | 41.86% → 4.57% | 3.86% | -266/629 |
| Human English | 5/20 → 20/20 | 77.53% → 6.85% | 6.30% | -195/302 |
| Human Spanish | 20/20 → 20/20 | 2.99% → 2.09% | 1.19% | -285/754 |
| Synthetic controls | 40/40 → 40/40 | 16.67% → 16.67% | 12.44% | 321/1552 |

The 80 matched samples use the early recovery route in both versions;
the quiet route made 11 speculative starts and 4 Groq recoveries, versus
10 starts and 4 recoveries before. First-WAV p50 improved from 272 to 194 ms,
but p95 rose from 562 to 754 ms because previously missing audio is now timed.
Latency remains measured from end of source WAV, not physical end of speech
or device playback. Negative values indicate audio was available before the
recording ended. Integer-normalized WER is a limited lexical diagnostic;
character overlap is not translation accuracy. Some synthetic high-confidence
transcriptions still invert meaning, misrecognize technical terms, or miss
names/numbers. Do not equate low WER to faithful speech translation.

**Recommended experimental streaming launch** for a local machine with both
paid gateways enabled:

```bash
python scripts/streaming_gateway.py --allow-cloud --fallback-groq --context software --quiet-input
```

Optionally add `--speculate-ms 300` for the earlier recovery experiment, and
configure the separate Piper `http-stream` endpoint if the modern Piper model
is installed. Keep the Groq Turbo default and ordinary guarded parameters
unchanged unless running the explicit streaming profile. The exact matched
retest supports using quiet input for low-volume signals; it does not establish
how it behaves with a real room noise floor or two overlapping speakers. Verify
with live microphones, both directions, physical headphone/virtual-cable
playback, and a larger set of spontaneous human conversations before promotion.

## Local human/TTS retest (December 2026)

A 38-clip local replay (3.61 min) used FLEURS read speech, public
LATAM Argentina conversation turns, and Windows TTS. Conversation labels in
that dataset did not match the sliced audio, so those turns were scored
against a Groq transcript of the same WAV.

What VoxBridge could change: quiet conversation frames sat near the adapted
VAD floor, so a 600 ms hangover split one utterance into several Groq
recoveries; a software glossary that included everyday words could pull
unrelated English toward IT vocabulary; Rioplatense `compartí la pantalla`
was translated as a past statement. Guarded quiet-input now continues a turn
on the amplified signal, waits longer before closing a quiet turn, rejects
that voseo/past mismatch, and can recover by translating the Soniox
transcript when Whisper is unavailable.

What still depends on Soniox (or Groq recovery): high-confidence ASR
hallucinations, names, disfluencies, and meaning errors that arrive with
confidence above the gate. Context and glossary are hints, not a guarantee.

| Group | Baseline | After VoxBridge tuning |
|---|---:|---:|
| Complete clips | 38/38 | 38/38 |
| FLEURS ES WER | 3.97% | 3.97% |
| FLEURS EN WER | 14.52% | 11.29% |
| TTS WER | 4.92% | 4.92% |
| Conversation vs Groq mean clip WER | 18.97% | 18.69% |
| p50 first audio after clip | -65 ms | 265 ms |

Useful local fixes: `compartí la pantalla` recovered to “Share the screen,
please.”; `invertiste` recovered to “invest”; quiet `conv-ar-01` went from
fragmented recovery to a single turn. Remaining model errors include
`Lakkha Singh` → “lock a sync…”, `operaste` → “operate”, and clipped
Rioplatense conversation openings.


## Experimental fluid playback and interruption handling

The separate `streaming-fluid` init-config profile enables the framed Piper
PCM endpoint, independent device playback and a bounded predicted playout age.
It does not enable barge-in by default. For the precise setup, gateway
capabilities, safety constraints for isolated audio routes and the new
device-callback timing metrics, see [Conversation fluency](CONVERSATION_FLUENCY.md#follow-up-interruption-aware-playback-and-long-sessions).
