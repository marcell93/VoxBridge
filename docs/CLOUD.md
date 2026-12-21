# Experimental hybrid mode (cloud STT / MT, local TTS)

The default remains offline. The hybrid profile is opt-in until it beats the
local profile on the same held-out voice recordings and passes human translation
and remote-call checks. No API account is required to use local mode.

The gateway exposes the same OpenAI-style HTTP contracts that VoxBridge already
uses; the audio path and TTS engine are unchanged. Groq Whisper Large V3 Turbo
(default **within the hybrid profile**), Groq Whisper Large V3 and Deepgram Nova-3
are selectable STT providers. Groq GPT-OSS 20B is the optional MT provider.
The initial gateway submits a WAV after VAD closes a turn; Deepgram here uses
its prerecorded HTTP endpoint, not its WebSocket streaming endpoint. Neither
can eliminate the wait for the speaker's pause. The benchmark measures a
complete synthesized WAV, not time to the listener's first audible word.

## Setup on Windows

1. Obtain your own key from [Groq](https://console.groq.com/keys) and optionally
   [Deepgram](https://console.deepgram.com/). Configure a spending limit in your
   provider account when available. Keep the key in your local environment,
   never in TOML, repository files, command-line arguments, screenshots or chats.
2. Install the lightweight gateway dependencies from the repo root:

   ```powershell
   python -m pip install fastapi uvicorn python-multipart httpx
   ```

3. In a separate PowerShell 7 terminal, enter the key without displaying it and
   explicitly opt in to external audio/text processing:

   ```powershell
   $env:GROQ_API_KEY = Read-Host "Groq API key" -MaskInput
   python scripts/cloud_http_server.py --allow-cloud --stt groq
   ```

   To try the larger Whisper or Deepgram (stop the previous gateway first):

   ```powershell
   python scripts/cloud_http_server.py --allow-cloud --stt groq-large
   $env:DEEPGRAM_API_KEY = Read-Host "Deepgram API key" -MaskInput
   python scripts/cloud_http_server.py --allow-cloud --stt deepgram
   ```

   Deepgram STT with Groq MT requires both keys. To run cloud STT only, pass
   `--mt disabled` and start the local OPUS-MT server if translation is needed.
   The gateway listens on 127.0.0.1:8084, not a LAN address. `/health` reports
   configuration, not verification or credit balance. Missing credentials fail
   at startup; auth errors, rate limits, timeouts and invalid responses fail
   visibly rather than silently retrying and spending credits or changing engines.
4. Start Piper as described in [LOCAL_CPU.md](LOCAL_CPU.md) (port 8081).
   Use the same local voice for all comparisons. This initial profile is
   outbound es → en; the adapters accept both es and en, but Piper needs the
   appropriate voice for the reverse direction. Existing Coqui TTS setups can
   keep their own local TTS URL; verify latency separately.
5. Copy `configs/hybrid-cpu.toml` to the ignored `voxbridge.toml` (back up
   any existing local config first). Set the exact microphone and VB-Cable
   device names. If using local MT, change translator_endpoint to
   `http://127.0.0.1:8082/v1/chat/completions` and translator_model to
   `opus-mt`. Keep `partial_transcripts = false` to avoid repeated paid
   decodes. Run `voxbridge gui --config voxbridge.toml`.

The gateway sends speech clips to the selected STT provider, and only
recognized text to Groq for MT. The cloud gateway does not retain voice clips
or log transcription text or keys. The existing desktop app can still write
subtitles and traces, and the providers have their own processing/retention
policies. Obtain permission before sending call participants' audio outside
your machine and check your organization’s privacy rules. Shut the gateway down
when finished; remove its environment variables from your shell.

## Real A/B test (explicitly authorized use of APIs)

Record the [12 Spanish prompts](../benchmarks/es.csv) once using
[PERFORMANCE.md](PERFORMANCE.md), and add held-out technical, accented and noisy
speech with human labels. Do not commit any voice recordings. Given the same
corpus and CPU, run the local Whisper (short beam 2), OPUS-MT and Piper servers
with clip saving/context disabled:

```powershell
python scripts/bench_speech.py --full --repeats 3 --out bench-local/local.json
```

Keep Piper unchanged. Start the hybrid gateway with the chosen STT and MT.
For an isolated STT experiment, start local MT and run the gateway with
`--mt disabled`; all services other than STT stay identical. Test each provider
separately (groq, groq-large, deepgram). The example compares the full hybrid
setup against the local report:

```powershell
python scripts/bench_speech.py --cloud --full --repeats 3 --baseline bench-local/local.json --min-speedup-pct 30 --max-cost-per-hour 0.25 --out bench-local/groq-turbo.json --show-text
```

Use a different output filename when switching providers. The flag
`--cloud` is required to send benchmark recordings through port 8084. It will
not fall back to another provider. The report includes STT/MT/TTS and total
p50/p95, WER, numeric and negation mismatches, empty results, warm-up and
measured estimated spend, and estimated USD per hour of **input audio**.
The report itself contains no words or paths to recordings; `--show-text`
prints private per-turn text for human review. Check English meaning manually
for names, actions, numbers, polarity, hallucinations and instruction-like
speech. The automatic 30% p50 improvement gate also requires no increase in
word errors, empty results or critical mismatches, all turns completed and
no stage p50/p95 regression greater than the tolerance (10% by default).
The optional cost gate fails above USD 0.25 per hour of input audio in this
example; it is evaluated after the benchmark, not a real-time spending cap.
A pass does not prove live-call performance. Repeat on your own Windows
computer, record the listener-side delay in Slack/Teams, and review voice quality.

Estimated rates, not invoices:
- Groq Turbo USD 0.04/hour, Large V3 USD 0.111/hour, minimum billed clip 10 s.
- Deepgram uses a conservative USD 0.35/hour estimate (multilingual streaming
  promo rate; prerecorded can be cheaper; confirm account pricing).
- GPT-OSS 20B USD 0.17/million input tokens + 0.36/million output tokens,
  using returned token counts (no cache discounts assumed).
These are estimates from completed successful requests; failed requests,
credits, taxes, different contracts, and price changes are not accounted for.
The estimate is not a spending cap. Real conversation cost depends heavily
on utterance length and number of directions; short Groq clips incur the 10 s
minimum. Official references: [Groq STT](https://console.groq.com/docs/speech-to-text),
[Groq MT](https://console.groq.com/docs/model/openai/gpt-oss-20b),
[Deepgram pricing](https://deepgram.com/pricing).

## Tests and status

```powershell
python -m unittest discover -s tests -v
```

Offline tests use fake upstream HTTP responses to verify multipart WAVs,
provider selection and auth, translation direction, cost accounting, failure
handling, and benchmark integration. They never call paid APIs. The real
cloud latency and quality remain unmeasured until credentials and network
access are available. Do not make cloud the default solely on mock timings.

Local reference rerun (six synthetic Spanish clips from the previous sweep,
three passes, warm-up excluded, Linux CPU, faster-whisper small INT8 beam 2,
OPUS-MT and Piper Lessac): STT p50 1,525 ms / p95 1,892 ms; full service
p50 1,911 ms / p95 2,444 ms; WER 7.41%, 0 empty results and 0 critical
mismatches out of 18 turns. Manual review still found meaning errors
in some English translations. This was an in-process local HTTP-contract
test with networking disabled, not a Windows headset or live-call measurement.
Do not directly compare these local timings against cloud runs on a different
machine or claim a speedup until the paired A/B test is complete.

## Explicit GitHub Actions benchmark

Add a repository **Actions secret** named `GROQ_API_KEY` (never a repository
variable or a committed file). The repository owner can add the
`run-cloud-benchmark` label to a same-repository pull request targeting
`main`, or manually dispatch **Explicit Groq A/B benchmark** once the
workflow is available on the default branch. The owner must explicitly
label again to rerun; ordinary pushes/updates do not trigger paid requests.
The key is available only to the live benchmark step, and not to the model
download or local speech engine subprocesses.

The workflow synthesizes the 12 public Spanish prompts using eSpeak NG,
resamples to 16 kHz PCM16, caches small Whisper, OPUS-MT and Piper Lessac,
and runs two repetitions on the same CPU runner for local, Groq Turbo and
Groq Large V3 (same local TTS). It paces cloud turns by seven seconds
**outside** measured timings to fit the published free-tier 10 RPM limit
for these Groq models. No automatic retries are performed. It uploads
aggregate reports plus local synthetic diagnostics. A quantitative gate
is reported even if a candidate fails; review the synthetic translations
in the run log before adopting the cloud profile. Synthetic speech and a
shared CI runner cannot establish actual Windows/live-call latency or
quality on a human voice.
