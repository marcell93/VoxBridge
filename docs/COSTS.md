# Estimated cloud API cost

> **Historical research record.** Paid live profiles and legacy paid workflows have been retired. Commands and provider recommendations below describe the historical experiments, not current setup instructions. The current live runtime is local-only; use [LOCAL_CPU.md](LOCAL_CPU.md) and [LOCAL_REFERENCE.md](LOCAL_REFERENCE.md).

These figures are **estimates from published list prices and the project's
own measurements**, not invoices. Failed requests, free-tier credits, taxes,
contract discounts and later price changes are excluded. Confirm the live
rates in the provider consoles before a long call.

Piper TTS is local, so speech synthesis adds **USD 0** in API keys.

Opt in to paid transfer with `VOXBRIDGE_ALLOW_CLOUD=1` in `.env` or
`--allow-cloud` on the gateway. Keys stay in the environment, never in TOML.

## List prices used by VoxBridge

| Provider / stage | Rate | Billing notes |
| --- | --- | --- |
| Groq Whisper Large V3 Turbo STT | USD 0.04 / hour | Minimum **10 s** per clip |
| Groq Whisper Large V3 STT | USD 0.111 / hour | Same 10 s minimum |
| Deepgram Nova-3 STT | USD 0.35 / hour | Conservative multilingual estimate used by the gateway |
| Groq GPT-OSS 20B translation | USD 0.17 / million input tokens + 0.36 / million output tokens | Returned token counts; no cache discount assumed |
| Soniox real-time STT + translation (`stt-rt-v6`, one-way) | **≈ USD 0.18 / hour of stream** | Public Soniox translation price; billed for stream duration, including silence |
| Soniox real-time STT only | ≈ USD 0.12 / hour | Not used by the streaming profile; translation is included in the 0.18 rate |
| Soniox context / glossary text | USD 4.00 / million input text tokens | Sent once per Soniox session; typically well under USD 0.01 for a continuous call |

Official references: [Groq STT](https://console.groq.com/docs/speech-to-text),
[Groq GPT-OSS 20B](https://console.groq.com/docs/model/openai/gpt-oss-20b),
[Deepgram](https://deepgram.com/pricing), [Soniox](https://soniox.com/pricing).

The Groq hybrid gateway records the same STT/MT rates in
`scripts/cloud_http_server.py`. Soniox rates are **not** hard-coded in the
gateway; they come from Soniox public pricing as of this note.

## Measured Groq hybrid cost — 21 December 2026

GitHub Actions run
[50913237399](https://github.com/marcell93/VoxBridge/actions/runs/50913237399):
12 synthetic Spanish clips × 2 repeats, Groq STT + Groq MT, local Piper.

| Mode | Estimated USD / hour of **input audio** |
| --- | ---: |
| Local CPU | 0 |
| Groq Turbo + GPT-OSS 20B | **0.2205** |
| Groq Large V3 + GPT-OSS 20B | 0.5280 |

That Turbo figure is higher than the USD 0.04 STT list price because every
short clip was billed at the 10 s minimum. In that run, measured STT was
USD 0.00267 and MT USD 0.00073 for 24 successful turns. The two cloud trials
including warm-up spent about **USD 0.012**. The example benchmark gate is
USD 0.25 per input-audio hour.

`configs/hybrid-cpu.toml` closes turns at 8 s, so live Groq STT also hits
the 10 s minimum on ordinary short phrases.

## What one hour of conversation costs

A wall-clock hour is not one hour of speech. Groq hybrid bills **per
utterance**. Soniox continuous streaming bills **the open connection**.

| Path | One direction, 1 hour call | Both directions, 1 hour call |
| --- | --- | --- |
| Local CPU | USD 0 | USD 0 |
| Groq Turbo hybrid, pauses between turns | ≈ USD 0.02–0.04 | ≈ USD 0.04–0.08 |
| Groq Turbo hybrid, almost continuous speech | ≈ USD 0.06–0.07 | ≈ USD 0.12–0.14 |
| Soniox continuous streaming | **≈ USD 0.18** (silence included) | **≈ USD 0.36** |
| Soniox guarded (`VOXBRIDGE_SONIOX_GUARD=1`) | Stream time ≈ speech + 0.8 s per turn, plus Groq on recovered turns | Same, per direction |

Guarded mode opens one Soniox session per local turn (200 ms preroll + speech
+ hangover) and closes it afterwards, so long silences between phrases are
not held open. Each Groq recovery is one extra hybrid turn (about
USD 0.00014 for a short clip). Speculative Groq (`--speculate-ms`) can bill
even when the candidate is discarded.

Software context on Soniox is about 1,000 characters per session. At the
public input-text rate that is on the order of **USD 0.001 per session**:
negligible on a continuous stream, a few cents if guarded mode opens
hundreds of turns.

## Speed vs spend

Soniox is the low-latency path: measured first translated audio on short
synthetic clips was hundreds of milliseconds sooner than Groq batch turns.
That speed keeps a more natural conversation, and the remaining work is
recognition / translation error, not raw delay. Continuous Soniox costs more
per wall-clock hour than pause-heavy Groq hybrid because the socket stays
billable while nobody is talking. Prefer guarded Soniox when both speed and
cost during pauses matter.

See [STREAMING.md](STREAMING.md) for the live Soniox setup and
[CLOUD.md](CLOUD.md) for the Groq hybrid gateway.
