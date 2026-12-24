# Local-only runtime and optional paid reference benchmarks

VoxBridge is an open-source local speech translation bridge. New
`voxbridge init-config` configurations use the local CPU stack (STT 8080,
translation 8082, TTS 8081). The former hybrid, streaming and streaming-fluid
CLI presets are retired. Existing files are not rewritten; starting a live
bridge with a legacy paid configuration gives a migration error. Generate a
separate `voxbridge-local.toml`, copy your audio-device choices and use the
local services described in [LOCAL_CPU.md](LOCAL_CPU.md).

The production config/bridge rejects the old paid streaming provider,
configured speech API keys, non-loopback speech URLs, and the legacy cloud
gateway ports 8084–8086. Speech HTTP clients neither follow redirects nor use
system proxies. This is a boundary for the shipped application, not an
OS-level network sandbox: an arbitrary user-supplied local server must itself
be trusted to run offline. Model downloads and training-data preparation are
separate from live inference.

Groq, Soniox and AssemblyAI are retained **only as optional quality references**,
not fallback routes, teaching labels or a runtime dependency. Historic
gateway implementation, test fixtures, results and detailed research notes
remain available for reproducibility; the seven redundant paid workflow
entry points are retired. Ordinary pushes, PR updates, training and local
checks require no paid keys and trigger no billed requests.

## Reference measurements

The owner may explicitly apply the label `run-local-reference-benchmark` to
a same-repository PR or manually dispatch the workflow after it is available
on the default branch. API keys stay in GitHub Actions secrets
(`GROQ_API_KEY`, `SONIOX_API_KEY`, `ASSEMBLYAI_API_KEY`); each missing
key is skipped independently, not replaced by another paid service. No
credentials are exposed to the local model generation step. The reference step
has a fixed maximum of 100 Spanish recordings per available provider,
no retries after a provider failure, and no paid translation or TTS requests.
Only the SHA-256-pinned historical public corpus (original 1,000 recording
artifact, deterministic 100 ES selection and individually checked WAV hashes)
can be sent to a provider. No meeting audio, private Common Voice data,
authorized conversation dev/test transcripts or model weights are uploaded.

The CI reference uses **unadapted** Tiny and Small because adapted artifacts
are private in Drive. It reports matched WER, coverage, word edits and
critical number/negation checks. Soniox and AssemblyAI receive capture-paced
frames (ASR only). Groq receives a complete WAV (batch). Cloud timing includes
network/protocol differences; do not compare batch or actual paced times
directly to virtual capture timing, and do not claim speech-to-speech latency.
A missing provider or failed run is not a winning score.

After freezing a locally trained candidate on dev and completing the one-time
release benchmark, use its `release-evaluation/session-*/matched-es-candidate.json`
score and the **same** original corpus to join with the downloaded
`local-reference-summary/comparison.json` from GitHub Actions without any new
paid request or Colab API key:

```bash
python scripts/reference_benchmark.py \
  --corpus bench-local/corpus \
  --local-report adapted=matched-es-candidate.json \
  --reuse-reference comparison.json \
  --output combined-reference.json
```

The script refuses unmatched local sample IDs, WAV hashes, language and
reference text. With multiple frozen local reports, repeat `--local-report`
with distinct names. Do not tune against a repeatedly observed reserved
benchmark; use development data for selection.

An explicitly opted-in local reference run instead uses `--allow-cloud`
and exported environment variables. Without either flag it records all
references as skipped. No API keys are loaded automatically from the
environment file. Reference scores are descriptive, not release gates; the
local-only quality, critical words, real-time factor and actual Windows
speech-to-speech tests still determine whether a model is useful.
