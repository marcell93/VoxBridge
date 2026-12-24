# Spanish to English on a CPU

Use [local-cpu.toml](../configs/local-cpu.toml) to try one direction with
faster-whisper, OPUS-MT and an English Piper voice. The app waits for a pause
or the maximum utterance length and then runs STT, translation and TTS in
sequence. The profile skips speculative STT requests and keeps final subtitles.
An eight-second utterance can still take more than eight seconds to reach the
listener. Treat this as a baseline for measurement.

## Run with the existing services on Windows

From the project root, leave your working `voxbridge.toml` in place. Make a
separate local copy once and select the exact names from the device listing.

```powershell
cargo run --locked --no-default-features -- devices
Copy-Item configs/local-cpu.toml voxbridge-cpu.toml -Confirm
```

Set `audio.input_device` to your physical mic and `audio.virtual_mic_output`
to the playback side of the cable (usually CABLE Input). Choose CABLE Output
as the microphone in Slack or Teams. Test with headphones before joining a call.

Restart the STT server to load the changes. The PowerShell launcher looks for
`VOXBRIDGE_PYTHON`, then the local Python environment in `.venv`, then Python on
PATH. It honors an existing `HF_HOME`. For a new STT environment, install
`faster-whisper numpy fastapi uvicorn python-multipart` with its Python interpreter.
The first model download needs network access.

```powershell
$env:VOXBRIDGE_WHISPER_THREADS = "3"
$env:VOXBRIDGE_STT_LEXICON = "hints"
$env:VOXBRIDGE_SAVE_CLIPS = "0"
.\scripts\start_stt.ps1
```

Leave OPUS-MT on port 8082 and Piper on 8081 running. If necessary, start
`python scripts/mt_http_server.py` and `python scripts/piper_http_server.py`
in their respective environments, each in a separate terminal. Set
`VOXBRIDGE_PIPER_MODEL` to the full path to the English ONNX voice before
starting Piper. The voice's matching JSON file belongs next to the model.
Then run the bridge in another terminal.

```powershell
Invoke-RestMethod http://127.0.0.1:8080/health
cargo run --release --locked --no-default-features -- run --mode outbound-only --config voxbridge-cpu.toml
```

To compare your existing voice clone on port 8083, change only
`providers.tts_endpoint` to `http://127.0.0.1:8083/v1/tts` and restart the
bridge. For an existing config with your devices already set, the key change
is `partial_transcripts = false` under `[pipeline]`. The profile is optional.

## What changes in the speech recognizer

The old postprocessor could change “El servidor no funciona” to “El servidor
funciona” after Whisper recognized the original phrase. A high character
similarity is insufficient to establish that two statements mean the same thing.

Set `VOXBRIDGE_STT_LEXICON` before launching the Python server.

| Mode | Spanish recognition behavior |
| --- | --- |
| `hints` (default) | Offer the existing prompt and personal vocabulary to Whisper. Keep its accepted text. |
| `off` | Skip the Spanish prompt, personal vocabulary and replacements. |
| `exact` | Use the Spanish prompt and apply an unambiguous, case-insensitive correction to a complete matching transcript. Preserve punctuation and accents in the lookup key. |
| `legacy` | Allow fuzzy replacement for comparison. This can change negations, amounts and dates. |

Spanish vocabulary and substitutions stay out of English requests. Optional
history is separate per language. Its default size is zero. The server
discards segments that fail the confidence checks even if all segments fail,
so a very quiet voice may yield an empty result. Check the mic level and
inspect `rms`, `avg_logprob`, and `no_speech_prob` before changing thresholds.

**Data on disk.** The STT server otherwise saves clips by default. The command
above disables new WAV clips. Console output and the existing
`voxbridge-trace.jsonl` still contain text. Use consented test speech, keep
traces private, and use the calibration workflow with clip saving enabled
only when you intend to label recordings.

## Check accuracy and delay

Follow the [performance guide](PERFORMANCE.md) to record a private test set
once, compare median and p95 latency and catch recognition regressions.
Set `VOXBRIDGE_MT_PRELOAD=es-en` before starting OPUS-MT to load only the
outbound model at startup. Reverse translation still loads on demand.

Try “El servidor no funciona”, “La reunión es el jueves” and “Tenemos cincuenta
usuarios”. Compare the original words, the console STT line and the translated
line separately. For repeatable comparisons, send the same saved WAV in each
mode. This command uses the local server.

```powershell
curl.exe -sS -F "file=@test.wav" -F "language=es" http://127.0.0.1:8080/v1/audio/transcriptions
```

Use the same model, input, calibration data and CPU thread count across runs.
Compare the stage timings after warm-up. The CLI's `total` starts at final
transcription and ends after processing. It excludes the speech and pause,
playback queue, audio device and network. Measure the actual call separately.

```powershell
cargo test --locked --no-default-features
python -m pip install httpx
python -m unittest discover -s tests -v
```

The HTTP tests exercise real WAV decoding and simulated Whisper segments.
They can run without model weights. The Rust tests use dummy providers and
inject queued audio directly into the orchestrator.

## Experimental native Moonshine adapter (Tiny / Small)

The supported live profile remains local. To try a verified experimental
Spanish native ORT export without a paid provider, stop the existing Whisper
service on port 8080, then use a dedicated Python environment:

```powershell
python -m pip install "moonshine-voice==0.1.6" numpy httpx fastapi uvicorn python-multipart
python scripts/moonshine_http_server.py --size tiny --es-dir "C:\path\to\verified\exports\1h\ort" --threads 2
```

Use `--size small` with a matching Small export instead. For an unadapted
baseline, omit `--es-dir`. The English model uses the pretrained English model
of the selected size unless `--en-dir` explicitly supplies a matching native
export. Initial model downloads need networking; runtime inference is local.
Keep local OPUS-MT (8082) and Piper (8081) running with the existing local
configuration. Use both language voices to test bidirectional calls.

The adapter accepts completed mono PCM16 WAV utterances through the existing
OpenAI-compatible HTTP contract. Internally it processes Moonshine frames and
does not persist audio. It **does not stream the live microphone into the ASR
engine** yet; the Rust local profile still waits for VAD/maximum segment length.
Do not interpret the offline native ASR benchmark as real speech-to-speech
latency. Verify on the actual Windows hardware before choosing a model.
