# Conversation fluency: provider selection and next steps

> **Historical research record.** Paid live profiles and legacy paid workflows have been retired. Commands and provider recommendations below describe the historical experiments, not current setup instructions. The current live runtime is local-only; use [LOCAL_CPU.md](LOCAL_CPU.md) and [LOCAL_REFERENCE.md](LOCAL_REFERENCE.md).

## Architecture audit (2026-12-22)

The merged PR #2 established a reliable Groq Turbo batch default and a much
faster experimental Soniox path. The latest main adds quiet-turn handling,
Rioplatense imperative corrections, a narrower software glossary, explicit
environment opt-in, and an AssemblyAI proof of concept. No current configuration
is overwritten by this follow-up.

- Soniox performs streaming STT and MT in one session; guarded mode uses local
  turn detection, confidence checks, and Groq recovery when no audio has been
  committed. After emitting speech it cannot safely replay the whole turn.
- AssemblyAI streams STT; its POC translates on final turns using an LLM Gateway
  or Groq. The agent and regular models have different endpoint behavior.
  Agent is designed for interactive voice turn-taking; regular is designed
  for meetings/captions. Both cover Spanish and English. The POC's Groq
  network request currently blocks the receive loop, needs bounded ordered
  translation tasks, turn deduplication, reliable cancellation and session
  recovery before it is a production alternative.
- Piper can synthesize locally with no per-use API fee. The existing opt-in
  HTTP PCM endpoint improves time to first audio for multi-sentence text.
- The Rust echo gate defaults to half-duplex. Playback in one direction
  blocks capture in the other for the predicted synthesis duration plus
  250 ms; a genuine interruption can therefore be discarded. A full-duplex
  trial requires physically isolated headphones and separate virtual routes
  or effective echo cancellation. Never disable the gate globally without
  feedback testing.
- The streaming worker has bounded capture/speech/PCM queues, but no
  cancellation of already committed audio in the device ring. Long playout
  queues can obscure otherwise fast STT/MT; measure actual queue age and
  preserve correct turn order. Do not drop or replay arbitrary words.
- Existing latency reports stop at synthesized WAV readiness relative to clip
  end. They exclude microphone/device capture, virtual cable, conferencing
  software, network to the other participant, and playback. Clip-end can be
  later than physical end-of-speech. Negative delay is not end-to-end latency.
- FLEURS is genuinely human **read speech**, not spontaneous conversation.
  A Groq transcript of a mismatched conversation label is a proxy, not ground
  truth. WER and target lexical overlap are not translation meaning scores.

## Matched provider comparison

Run 80 distinct public recordings (40 per direction, 40 human and 40 synthetic),
selected from the verified 1000-recording build. Every clip is sent to each mode
with identical real-time paced PCM and the same warmed bilingual Piper voices.
Rotate mode order, score omissions, report connection overhead separately, and
compare latency on both the full population and jointly completed clips. Start
with this bounded screen rather than spending on three complete 1000-clip runs.

The explicit CI label `run-provider-comparison` requires same-repo PR to main
and the repository owner. No ordinary CI sends paid requests. It uses
`ASSEMBLYAI_API_KEY`, `SONIOX_API_KEY` and `GROQ_API_KEY` only for the paid step.
AssemblyAI routes explicitly use Groq MT rather than silently depending on
LLM Gateway access. Soniox guarded uses the latest quiet-input path, with
speculation disabled. This comparison is of whole configured pipelines, not
an isolated STT model leaderboard.

Approximate public list rates per open audio-stream hour: Soniox STT+MT
$0.18 (token-based, approximate), AssemblyAI 3.7 Realtime $0.30 and Realtime
Agent $0.45 before MT; two always-open directions double these figures.
Actual Soniox output/context token use, AssemblyAI connection duration, Groq
MT usage/retries, and any recovery requests affect the bill. This is not an
invoice. Sources: https://soniox.com/pricing and
https://www.assemblyai.com/pricing.

## Proposed gates and priorities

1. Keep Groq Turbo as stable default until the experimental alternative
   completes at least 99% of a larger human/bilingual set, materially improves
   latency, and preserves meaning (especially names, numbers, negation,
   times and questions). Inspect failures and blinded human translation review
   on identical audio. These are proposed engineering gates, not universal
   conversational thresholds.
2. If AssemblyAI is competitive, measure Agent `balanced` vs `min_latency`
   under actual turn pauses; change one parameter at a time. Use explicit MT
   routes and test LLM Gateway separately if entitled. Agent can suppress
   background speakers; test multi-speaker inbound calls before using it there.
3. Prefer committed clauses with enough semantic context over translating
   every partial. Keep revisions in captions only. Bound recovery and prevent
   duplicate speech; do not broadcast each call to multiple providers merely
   to race them unless explicitly configured and justified.
4. Measure per-direction capture/endpoint/STT/MT/TTS/first PCM/playback clocks.
   Target p50 <=350 ms and p95 <=800 ms from true speech end to first translated
   audio on short turns as a starting product gate; also report time from
   speech onset, p95 playback lag, missed turns and duplicate audio.
5. Benchmark full-duplex playback and barge-in using isolated headset/virtual
   routes; implement turn IDs, cancellation of stale queued audio,
   echo cancellation (or a tested isolated headset mode), and bounded
   playout age. Measure 10-minute simulated calls with pauses, overlapping
   speech, quick acknowledgments and reconnects, then a real Windows
   Slack/Teams call on the target PC.
6. Provide regional measurements on the user's actual network. AssemblyAI's
   default host has automatic edge routing, with explicit US/EU pinned hosts
   for residence policy; Soniox has separate regional endpoints/project keys.
   Never automatically send credentials or call audio to an unapproved region.
7. Retain the local pipeline for offline/privacy use. Compare more than one
   paid route before choosing a default, keep all costs visible, and test voice
   cloning separately from the shared Piper baseline.

References:
- https://www.assemblyai.com/docs/voice-agents/best-practices
- https://www.assemblyai.com/docs/streaming/guides/real_time_translation
- https://www.assemblyai.com/docs/coding-agent-prompts
- https://docs.soniox.com/stt/rt/endpoint-detection
- [Historical baseline and limitations](STREAMING.md)

## Initial provider test and rate-limit diagnosis

[Paired CI run 51090060403](https://github.com/marcell93/VoxBridge/actions/runs/51090060403)
started on commit `2630363`. At the time of this note, the first three completed
shards covered 60 distinct clips:

| Mode | Completed | First full WAV p50/p95 after clip end | ASR WER |
|---|---:|---:|---:|
| Soniox guarded quiet | 60/60 | 96 / 1376 ms | 8.98% |
| Soniox human subset | 30/30 | -457 / 1376 ms | 5.63% |
| Soniox synthetic subset | 30/30 | 235 / 2681 ms | 19.32% |
| AssemblyAI Agent + Groq | 4/60 | 377 / 577 ms (n=4) | Not comparable |
| AssemblyAI regular + Groq | 2/60 | 710 / 791 ms (n=2) | Not comparable |

After early successful AssemblyAI connections, the provider rejected subsequent
session starts. The circuit breaker kept the skipped samples in the denominator;
those are **not transcription mistakes** and cannot determine provider quality.
[Diagnostic 51091820630](https://github.com/marcell93/VoxBridge/actions/runs/51091820630)
confirmed `session-rate-limit` using a sanitized message classifier. AssemblyAI
documents 5 new sessions per minute on the free plan; account-specific limits
must be checked in its dashboard. The diagnostic stopped on the first rejection,
while another shard of the original comparison was still active. Do not run
both concurrently; wait for active requests and the rate-limit window to clear.
The new `run-assembly-retest` label launches one paced worker (16 s gap between
starts; eight matched samples / 16 starts total), with no Soniox charges, and
stops on account/rate errors. Longer-term, reuse one streaming session per
direction/model rather than reconnecting for every short clip. This also better
simulates live calls. No paid plan is required merely to test that design.

Soniox's three slowest cases in the completed subset were Groq recoveries
(2681, 2868, 3762 ms). Two were low-confidence source transcripts; one was a
high-confidence source with untranslated output. The latter is a candidate for
a **translation-only** recovery, avoiding another acoustic decode if validated.
The current quiet-input branch also raises the local hangover to 1400 ms even
for normal-level input; the guarded reader awaits previous-turn recovery before
processing the next buffered turn. These are priority targets for an adaptive
hangover and bounded/ordered concurrent recovery test. Do not assume that
shorter silence or skipping ASR improves accuracy without an exact paired test.

**Decision for now:** Soniox guarded + Piper remains the leading *experimental*
conversation path, Groq hybrid remains stable default. AssemblyAI remains an
unranked candidate until a complete, properly paced comparison succeeds.

### Completed 80-clip screen

All four shards of the original run finished with 240 result rows (including
rate-limit failures and circuit-open rows). Soniox completed 80/80, WER 8.96%
(number-normalized 7.80%), first WAV p50/p95 100/1192 ms, 34 clips with initial
audio before clip end, and three Groq recoveries. The human subset was 40/40,
WER 6.06%; synthetic 40/40, WER 18.60%. Ideal serialized playback completion
relative to clip end was p50/p95 3270/9790 ms; this includes speaking the
remaining translation, not just waiting for inference.

AssemblyAI Agent completed 22/80 (47 unattempted after circuit break; 11 actual
errors). Regular completed 21/80 (49 unattempted; 10 actual errors). The
provider's session-opening rate limit invalidates corpus-wide ASR comparisons.
On clips successfully completed by **both** routes, measured as identical
paired audio:

| Matched route | N | WER | First WAV p50/p95 ms | First WAV within 700ms |
|---|---:|---:|---:|---:|
| Soniox (Agent-matched subset) | 22 | 8.70% | 109 / 578 | 22/22 |
| AssemblyAI Agent + Groq | 22 | 5.80% | 521 / 1665 | 14/22 |
| Soniox (regular-matched subset) | 21 | 9.34% | 109 / 578 | 21/21 |
| AssemblyAI Realtime + Groq | 21 | 8.95% | 820 / 1979 | 7/21 |

Successful AssemblyAI sample selection is biased by the rate-limit failure
pattern, so these are exploratory paired comparisons, not a final leaderboard.
Agent shows a useful recognition-quality signal but its median was about 4.8x
the Soniox matched latency; regular shows little recognition benefit here.
Preserve Soniox on the fast path, investigate Agent for quality-sensitive/noisy
speech with persistent connections, and keep the stable default unchanged.

### Direction-specific signal and MT follow-up

In the 22 Agent-matched samples, the ES source subset (n=10) had 7.30% WER
for **both** providers (Soniox p50/p95 -25/486 ms; Agent 437/1893 ms). On EN
source (n=12), Soniox WER was 10.07% vs Agent 4.32%, with p50/p95 109/581 vs
577/1665 ms. On the 10 human read-speech samples within that subset, WER was
7.51% vs 3.76%; synthetic WER was 12.70% for both. These small,
rate-limit-selected groups are hypotheses, not generalizable estimates.
An asymmetric mode (prioritize Soniox outbound ES→EN, test Agent inbound
EN→ES on accurate English) is worth evaluating rather than substituting
the whole pipeline by default.

Manual inspection also showed some Groq translations from the AssemblyAI
POC adding labels or changing a statement of need into a command. The POC
had not used the stable gateway's deterministic, low-reasoning MT options.
The follow-up tightens the system prompt (only translated speech, preserve
speaker intent, numbers and names), sets temperature 0, low reasoning and
a bounded output, and rejects non-final/incomplete replies. Unit tests check
the exact outbound payload and rejection behavior using a mock transport.
The prior paid measurements were taken **before** this change and do not
prove its latency or semantic effect. A separate paired MT test is needed
before claiming a speedup.

### Paced AssemblyAI diagnostic completed

[Run 51092671032](https://github.com/marcell93/VoxBridge/actions/runs/51092671032)
completed the eight matched clips with both models (16 starts) after the
initial comparison finished. Pacing removed the AssemblyAI connection
rejections: both models delivered source transcripts for all eight clips.
A new bottleneck appeared: Groq MT returned HTTP 429 on 13 of the 16 tested
pipelines (some clips had multiple final turns). These are translation
quota/rate failures, not AssemblyAI STT failures. No further paid runs
were triggered.

| Route (same eight clips) | STT present | Full audio | Raw ASR WER |
|---|---:|---:|---:|
| Soniox (prior matched results) | 8/8 | 8/8 | 6.31% |
| AssemblyAI Agent | 8/8 | 1/8 | 7.21% |
| AssemblyAI Realtime | 8/8 | 2/8 | 10.81% |

The small diagnostic does not reproduce the Agent quality advantage from
the earlier successful subset. It does verify that paced starts avoid the
observed AssemblyAI session limit, and reveals the separate Groq MT quota.
Do not rank speech-to-speech latency from only one or two successful
translations. A production pipeline needs explicit distinction between ASR
success, MT throttling, TTS success and end-to-end completion. Prefer persistent
streams and fewer API calls, and stop retries when a provider returns a quota
error; evaluate native AssemblyAI LLM Gateway separately if the account allows
it, rather than silently switching paid providers.

The targeted MT prompt follow-up passed GitHub Actions
[51093010280](https://github.com/marcell93/VoxBridge/actions/runs/51093010280):
86 Python tests and 64 Rust tests passed. Its real API benefit remains
unmeasured because both paid experiments ran against the earlier MT prompt.
No profile/default changed, no API key was retrieved, and both paid labels
were removed.

## Fluid-turn experiment (follow-up after provider comparison)

The existing stable profile remains unchanged. The guarded Soniox gateway now
has a separate `--fluid-turns` / `VOXBRIDGE_SONIOX_FLUID=1` experiment:

- With quiet-input enabled, normal speech closes locally after the configured
  600 ms of silence instead of the unconditional 1,400 ms. Turns that remain
  genuinely quiet retain the 1,400 ms hangover. A two-second idle period allows
  quiet-speech calibration again after louder speech. This is an energy
  heuristic, not a neural VAD; it may split a speaker's mid-sentence pause.
- A new turn can upload while the preceding turn is recovering. Events remain
  ordered by turn ID and no whole-turn fallback replays committed speech.
  At most two turns per direction are in flight; excess backlog stops visibly
  rather than accumulating delayed speech. Ordered publication can still wait
  for a slow earlier turn; this is not parallel playback.
- A rejected translation with complete final source endpoints, each at least
  0.85 confidence (or higher configured threshold), first uses MT-only
  recovery, avoiding a second paid transcription. Otherwise it retranscribes
  audio and never treats an uncertain rejected transcript as a fallback hint.
  Confidence is not correctness; real recordings must verify this decision.
  Recovery type is exposed in gateway events and benchmark results. Fluid
  turns cannot be combined with speculative recovery.
- AssemblyAI's explicit Groq mode queues up to four waiting translations in
  FIFO order while continuing to receive transcripts. Duplicate finals do not
  speak twice; overload or failed translation warns rather than hiding lost
  speech. A 429 opens a shared 30–300-second cooldown (numeric Retry-After,
  bounded), without three serial retry attempts. Already-in-flight requests
  cannot be recalled; the native LLM Gateway/auto path is not redesigned.
  The local cloud HTTP gateway applies the same cooldown per STT/MT route
  independently, so throttled retranscription does not prevent available
  translation-only recovery and vice versa.
- Rust uploads the activation frame instead of discarding it. Separate
  loopback ports can be selected per speaking direction, allowing a future
  asymmetric provider experiment without changing the common default port.
  The echo gate uses monotonic time and cannot shorten an existing hold.
- Optional `pipeline.streaming_max_playout_ms` (0 = disabled; 800–10000 ms
  otherwise) warns and skips unstarted speech items that cannot begin
  playback before the age budget, or when the speech queue is full. Captions
  remain available if enabled. It predicts playout from synthesized PCM,
  not device feedback; it does **not** cancel PCM already buffered at the
  audio device or implement acoustic echo cancellation. Leave half-duplex
  echo protection enabled unless the audio routes are independently isolated.

### Local launch

With the existing cloud opt-in, Groq key, Piper service and loopback cloud
gateway running, start Soniox with:

```sh
python scripts/streaming_gateway.py --allow-cloud --context software --fallback-groq --quiet-input --fluid-turns
```

Use the existing `configs/streaming-cpu.toml`. To opt into stale-speech
protection, add `streaming_max_playout_ms = 2000` in its existing
`[pipeline]` table. Direction-specific ports are
`VOXBRIDGE_STREAMING_GATEWAY_PORT_OUTBOUND` and
`VOXBRIDGE_STREAMING_GATEWAY_PORT_INBOUND`; unset values use the shared
`VOXBRIDGE_STREAMING_GATEWAY_PORT` (8085 by default). The provider/key region
is still explicit, not auto-routed between regions.

### Validation and next paid measurement

Offline tests: 96 Python and 67 Rust tests passed, including normal turn
closure at 600 ms, quiet closure at 1,400 ms, next-turn capture during a
blocked recovery, ordered output, translation-only recovery and its failure
path, no retry storm after a mocked 429, and the activation PCM frame.
These are simulated transport/logic tests, **not** live provider latency
or WER results. The 800 ms difference is the local silence window only.

The existing owner-triggered provider workflow additionally accepts the
`run-fluid-comparison` label. This selects 200 distinct checksum-verified
recordings from the fixed 1,000-clip corpus, 100 per direction (50 human and
50 synthetic per direction), and measures both the old guarded and new fluid
routes on every clip: 400 attempted clip/profile pairs, four sequential
shards with 50 clips each; each failed pair is retained. Shards run serially
to reduce quota collisions. It reports WER, missing/failed audio, first WAV
relative to clip end, p50/p95, 700 ms coverage, and MT-only recoveries.
No paid run is automatically initiated by a code push. Given the previous
quota errors, the new paid experiment has not been run. It should precede
promotion to the default. The 200-clip A/B tests isolated recordings, not
full-duplex human conversations: a real two-person headset call, interruption
handling, device latency and long-duration testing remain essential.

## Follow-up: interruption-aware playback and long sessions

The latest experimental profile separates original call audio from translated
PCM all the way to the output callback. Previously the inbound mixer drained
all waiting TTS ahead of the next original capture chunk, which could delay the
original and make the buffering unsuitable for interruptions. The new path has
independent short device-rate rings (160 ms translated, 100 ms original);
translation resampling and original resampling run on separate feeders. It
mixes/ducks frame-by-frame, never holds an original frame behind the speech
queue, and drops excess original backlog rather than playing increasingly old
call audio. The callback remains allocation-free and lock-free.

- New `pipeline.streaming_live_playback` makes the separate path opt-in.
  `pipeline.streaming_barge_in` independently enables an energy detector
  on opposite-direction capture (120 ms sustained voice, 300 ms quiet release).
  It requires live playback and explicitly disabled half-duplex echo protection.
  When confirmed, it invalidates old speech jobs/PCM at every stage, cancels
  the local synthesis future, and leaves original audio available according
  to the ducking/pass-through settings. Audio generations also protect against
  quick master/audio off-on toggles. The server may finish a canceled request;
  audio already handed to the OS or remote call cannot be retracted.
- Soniox fluid and AssemblyAI advertise turn tracking and attach a turn ID to
  speech. Turn onset metadata is published immediately, independently of the
  ordered speech output. Delayed results from an interrupted turn cannot be
  rebound to a newer playback generation. Barge-in refuses an older gateway
  not advertising this capability; AssemblyAI onset is its first nonempty
  transcript, not a raw microphone timestamp. Both sides speaking concurrently
  may suppress translated speech; captions remain, if enabled.
- New `STREAM DEVICE FIRST PCM` measures from the local gateway speech event
  to a device callback consuming the first PCM frame (latest observed value).
  `STREAM SEAL TO DEVICE` is reported when local turn-seal metadata was known
  before synthesis. This is **not** acoustic output or remote listener latency;
  hardware/OS/call transport buffers and earlier capture/endpoint delays remain.
- Fluid gateway receives and recovers the next turn without waiting for an
  earlier recovery; a bounded event buffer releases completed results in
  conversation order, discarding only provisional captions under pressure.
  A transport interruption can recover the complete captured turn (maximum
  two such recoveries per connection), unless speech was already committed.
  Explicit provider errors/handshake rejection still stop visibly. A long
  uninterrupted turn rolls over near 25 s, or at a short pause after 22 s,
  rather than terminating the entire call; this can split a sentence.
- Conservative ES/EN quality check detects mismatched **explicit standalone
  integer digits** when both sides use the same number of such tokens; it does
  not infer spelled-out numbers, dates, decimal units or semantic conversions.
  Fluid recovery rechecks obvious untranslated, voseo and digit errors before
  speaking. If the recovered translation fails, preserve the available source
  transcript and warn, rather than speak a known suspicious translation.
  These heuristics can still falsely reject valid translations; paid evaluation
  is required before changing the default.

### Try the new profile

```powershell
# With cloud gateway :8084 and modern bilingual Piper :8081 running:
python scripts/streaming_gateway.py --allow-cloud --fallback-groq --context software --quiet-input --fluid-turns
cargo run --release -- init-config --profile streaming-fluid --path voxbridge-fluid.toml
# Edit device names, then:
cargo run --release -- run --config voxbridge-fluid.toml
```

The new profile uses the framed Piper PCM endpoint (`http-stream`), separate
live playback and a 2,000 ms predicted speech-event age budget. **Barge-in
remains disabled and echo protection enabled by default.** Once a two-person
test verifies independent physical headset and virtual routes with no acoustic
feedback, set `streaming_barge_in = true` under `[pipeline]` and
`enabled = false` under `[echo_gate]`. Do not do this on speakers or
unverified routes. The energy gate is not acoustic echo cancellation and
noise can trigger interruptions. The existing stable config is unchanged.

### Validation scope

The headless tests cover separate mixed samples, cancellation and generation
invalidation, a simulated late old-turn gateway event, 200 repeated interruption
hysteresis cases, 200 consecutive ordered mock-provider turns on one connection,
parallel recovery, provider network failure, long-turn rollover, and numeric
translation checking. No real audio device or human acoustic feedback test
is available in headless CI. The previously prepared owner-triggered 200-clip
paid A/B remains the first measurement of real Soniox quality/latency;
it deliberately retains the same WAV TTS protocol across profiles to isolate
STT/MT. Evaluate the separate Piper streaming benchmark and the device
callback metrics independently. Do not interpret simulated scenarios as real
WER or measured live conversation latency.

## Extended verification — 2026-12-22

### Completed and reproducible

| Validation | Result | Scope |
|---|---|---|
| [Previous CI, revision 947c648](https://github.com/marcell93/VoxBridge/actions/runs/51104070721) | Passed (101 Python + 74 Rust tests) | Headless Linux regression suite and audio performance workflow |
| Extended local suite in this revision | 112 Python + 78 Rust tests passed (190 total) | Real loopback protocol with fake upstreams, audio render and PCM parser; no paid API requests |
| [Piper native PCM comparison, revision 947c648](https://github.com/marcell93/VoxBridge/actions/runs/51144725656) | Passed (20 paired utterances) | Same warmed bilingual voices, CPU-only GitHub runner, no network TTS |

The eleven new Python tests cover simultaneous ES→EN and EN→ES independent
connections, explicit 401/403/429 provider rejection without paid retry,
malformed PCM frames, bounded transport recovery and recovery circuit,
no duplicate speech after committed-audio disconnect, cancellation of two
pending recoveries on client disconnect, and stopping a third backlogged turn.
The remaining four Python cases exercise the persistent replay benchmark itself:
deterministic balanced corpus selection and checksum rejection, one handshake
for ten complete turns, preserved partial results on failure without upstream
error details, and correct scoring without assuming one clip equals one turn.

Four new Rust tests cover 200 sequences of invalidated speech generations and
stereo ring wrapping, bounded stale-sample discard while original audio remains
available, nonfinite input and clipping, 200 deterministic HTTP PCM fragmentation
patterns, bad rates, oversized frames and post-EOF data. These are deterministic
stress cases, not 200 measured conversations.

**Real Piper CPU timings (milliseconds, p50 / p95):**

| Group | n | First full WAV | First complete PCM frame | Full streaming response |
|---|---:|---:|---:|---:|
| Short | 10 | 39 / 47 | 37 / 52 | 38 / 53 |
| Long | 10 | 206 / 233 | 63 / 130 | 211 / 231 |
| All | 20 | 47 / 231 | 48 / 127 | 53 / 230 |

For long utterances native PCM availability improved by 143 ms (69.4%) at
p50 and 103 ms (44.2%) at p95; short-utterance p95 actually increased by 5 ms.
The source artifact is
[piper-streaming-results](https://github.com/marcell93/VoxBridge/actions/runs/51144725656/artifacts/17583107355).
This establishes a synthesis advantage for longer speech, but does not measure
the sound at either participant's headset, nor include provider or call latency.

### Real paid validation and Windows CI

- [200-recording guarded vs fluid A/B](https://github.com/marcell93/VoxBridge/actions/runs/51144725680):
  started on revision 947c648; first shard reached the paid comparison step on
  2026-12-22, other shards were queued when this record was written. 200
  checksum-verified recordings and 400 matched profile/recording combinations,
  four sequential shards (50 clips each). Real-time replay with 20 ms frames,
  identical warmed full-WAV TTS to isolate STT/MT. Uses a circuit breaker and
  retains failures as rows. **No final metrics yet.** Read the aggregate
  `provider-summary` artifact; compare completion, WER, critical lexical
  mismatches, recoveries, and complete-within-700-ms counts, not only p50.
- The extra owner-only `run-conversation-replay` label starts the
  `conversation` job in the same paid workflow and concurrency group (no
  cancellation of the active paid A/B). It selects 20 distinct recordings
  (10 per direction, five public human recordings and five synthetic, including
  quiet and noisy speech per direction) from the checksum-verified 1,000-clip
  artifact, and replays the identical sequences through Soniox fluid and
  AssemblyAI Agent + Groq. Four sequential gateway sessions, 40 clip-route
  combinations, 20 ms PCM frames and 1.6 seconds between clips, no
  per-clip reconnections at the local gateway. Soniox may still open a new
  upstream connection per local turn; AssemblyAI maintains one upstream
  session per direction. The new run has not been measured at documentation
  time. Session WER is alignment over concatenated source text, not
  an assumed mapping from provider turns to clips. The artifact also includes
  planned/sent IDs, event counts, warnings, TTS-completion status, first
  native PCM latency from speech event, and seal-to-PCM when associated turn
  metadata exists. Failed sessions retain their partial results; incomplete
  sessions fail the workflow after publishing the artifact. Latency includes
  local TTS queue wait but not actual device rendering or remote call transport;
  only fully validated TTS streams enter latency statistics.
- The normal PR performance workflow now also runs a headless Rust test on
  Windows and checks the default GUI/all targets. Its first run on this
  revision must be inspected before treating Windows compatibility as verified.
  CI cannot confirm the user's actual audio devices and routing.

Reproduce the no-secret tests:

```sh
python -m unittest discover -s tests -v
cargo test --locked --release --no-default-features
cargo check --locked --all-targets  # on Windows with default GUI dependencies
```

The paid workflows require an explicit owner label; secrets are scoped to the
provider step and not given to Piper. Do not rerun a paid comparison merely
because its jobs are queued. This revision changes tests and documentation,
not the stable provider defaults. A real two-person headset/virtual-device
trial remains necessary: back-and-forth dialogue, overlap and interruption,
mute/off-on, noisy room, real network from Uruguay, and capture-to-remote-ear
latency. The corpus is read/synthetic speech, not spontaneous live dialogue;
WER measures transcription rather than translation accuracy. The owner should
choose a default only after assessing both completion and the long latency tail.
