# VoxBridge

**Real-time bidirectional speech-to-speech translation bridge** for live calls.

VoxBridge sits between your physical microphone / headphones and virtual audio devices so you can speak one language while Slack, Microsoft Teams, Discord, or Zoom hear another — with live subtitles, call notes, and a desktop control panel.

License: **MIT OR Apache-2.0**

## Features

- Desktop **Start / Stop** panel with independent toggles:
  - Audio translation (voice dubbing)
  - Notes + notes translation
  - Translated subtitles (JSONL / SRT)
- Bidirectional pipelines (outbound + inbound) running concurrently on Tokio
- Lock-free audio bridging (`cpal` ↔ `ringbuf`) — no HTTP, locks, or heavy allocs inside audio callbacks
- Modular traits: VAD, STT, Translator, TTS (swap local engines or HTTP APIs)
- Out-of-the-box **dummy** backends for routing / latency tests without models
- Optional local Whisper behind `--features whisper-local`
- Cross-platform: Linux (PipeWire/ALSA), macOS (CoreAudio + BlackHole), Windows (WASAPI + VB-Cable)

For Spanish-to-English calls on a CPU, see the [local CPU profile](docs/LOCAL_CPU.md).
It uses the existing Whisper, OPUS-MT and Piper servers and emits final subtitles
without repeatedly decoding the same audio.

[Recommended hybrid mode](docs/CLOUD.md): Groq Turbo STT + Groq translation + local
Piper, using your own API key (explicit cloud opt-in required to run the gateway).
In the measured synthetic A/B test, this reduced median services latency by 45%
and WER by 75% compared with the local CPU stack. New configs use the hybrid
profile; existing configs are untouched. Use `init-config --profile local` for
the free/offline stack, or `--profile dummy` for routing tests.

For the lowest conversational latency, use the [Soniox streaming profile](docs/STREAMING.md)
(`init-config --profile streaming`) with `VOXBRIDGE_ALLOW_CLOUD=1` in `.env`.
Guarded Groq recovery is the quality path while Soniox error rate is still
being reduced. Estimated API spend for one hour of talk: [docs/COSTS.md](docs/COSTS.md).
[Experimental local model lab](docs/LOCAL_MODEL_LAB.md): matched CPU-only streaming ASR benchmarks, small bilingual model training, distillation and pretrained adaptation. No paid keys required; not a replacement profile yet.

An [AssemblyAI streaming POC](docs/ASSEMBLYAI_POC.md) (port 8086) reuses the same
loopback protocol for A/B tests.

[Measure latency and speech accuracy](docs/PERFORMANCE.md) on the same Spanish
recordings across model changes, or run the hardware-free audio benchmark
with `cargo run --locked --release --no-default-features --example bench_audio`.

## Install (Windows / macOS / Linux)

```bash
# From source (recommended while the project is early)
git clone https://github.com/marcell93/VoxBridge.git
cd VoxBridge
cargo install --path .          # installs `voxbridge` with the GUI (default features)

# First-time setup
voxbridge devices
voxbridge init-config           # recommended hybrid profile (Groq + local Piper)
# edit voxbridge.toml (device names + languages)
# start cloud gateway and Piper as described in docs/CLOUD.md
# For offline mode instead: voxbridge init-config --profile local
# For routing tests: voxbridge init-config --profile dummy
voxbridge doctor
voxbridge gui                   # control panel: Start/Stop + feature switches
```

See **[docs/MODELS.md](docs/MODELS.md)** for the recommended free/local stack (TranslateGemma 4B ≈ 3.3 GB, Piper, Whisper) and an honest note on Qwen **A3B** models (~22 GB download, not 3.5 GB).


CLI-only install (no GUI deps):

```bash
cargo install --path . --no-default-features
```

> Packaged installers (MSI / DMG / Flatpak) are on the roadmap. Until then, `cargo install` is the supported path on all three OSes.

## Control panel

```bash
voxbridge gui --config voxbridge.toml
```

| Control | Effect |
|---------|--------|
| **START / STOP** | Master power for the whole bridge |
| **Audio translation** | TTS into virtual mic / headphones |
| **Notes** | Append transcripts to `notes_path` Markdown |
| **Notes translation** | Also store the translated line in notes |
| **Translated subtitles** | Write JSONL + SRT captions while running |

Toggles can be flipped live while the engine is running. Defaults live under `[features]` in `voxbridge.toml`.

## Architecture

```
OUTBOUND (your voice → call)
  Physical Mic (cpal)
       │  lock-free ringbuf
       ▼
  Resample → 16 kHz mono
       ▼
  VAD → STT → Translator → TTS
       ▼
  Virtual Mic Output (cpal)  ← select this as mic in Slack/Teams

INBOUND (call → your headphones)
  Virtual Cable / Loopback (cpal)
       │  lock-free ringbuf
       ▼
  Resample → 16 kHz mono
       ▼
  VAD → STT → Translator → TTS
       ▼
  Physical Headphones (cpal)  (+ optional ducking/mute of original audio)
```

Pipelines are isolated to reduce echo / feedback in Huddles and Teams meetings.

## Quick start

```bash
# Build (fast — no whisper-rs by default)
cargo build --release

# List audio devices (copy exact names into the config)
cargo run -- devices

# Generate example config
cargo run -- init-config --path voxbridge.toml # default hybrid; see docs/CLOUD.md

# Edit voxbridge.toml, then open the control panel
# Start your chosen profile's speech services first (docs/CLOUD.md or LOCAL_CPU.md).
cargo run --release -- gui --config voxbridge.toml

# Or headless CLI
cargo run --release -- run --mode outbound-only --config voxbridge.toml
```

Environment logging: `RUST_LOG=info,voxbridge=debug`

## Configuration (`voxbridge.toml`)

Key fields:

| Section | Fields |
|---------|--------|
| `audio` | `input_device`, `virtual_mic_output`, `virtual_cable_input`, `output_device`, `ring_capacity` |
| `languages` | `source`, `target` (default **es→en**: you speak Spanish, call hears English; inbound is reversed) |
| `providers` | `stt` (`dummy`/`http`/`whisper-local`), `translator` (`dummy`/`http`/`ollama`), `tts` (`dummy`/`piper`/`http`) |
| `vad` | `energy_threshold`, `hangover_ms`, `frame_ms`, `preroll_ms`, `adaptive`, `adaptive_ratio`, `noise_alpha` |
| `ducking` | `factor`, `mute_original`, `pass_through_original` |
| `pipeline` | `min_utterance_ms`, `max_utterance_ms`, `partial_transcripts`, `partial_interval_ms` |
| `echo_gate` | `enabled`, `hold_ms` — half-duplex block so TTS is not re-translated |
| `audio` | also `output_gain`, `soft_limiter` |
| `subtitle_log` / `subtitle_srt` | JSONL + SRT paths for translated captions |
| `notes_path` | Markdown call notes |
| `features` | default toggles: `audio_translation`, `notes`, `notes_translation`, `subtitles` |

Example provider wiring:

- **STT HTTP**: OpenAI-compatible Whisper endpoint (`providers.stt = "http"`)
- **Translator**: Ollama (`providers.translator = "ollama"`) or OpenAI-compatible chat
- **TTS**: Piper CLI (`providers.tts = "piper"`) returning raw PCM

## Virtual cable setup

### Linux (PipeWire / PulseAudio)

1. Install PipeWire (or PulseAudio) and ensure a null/virtual sink exists, e.g.:
   ```bash
   pactl load-module module-null-sink sink_name=VoxBridgeMic sink_properties=device.description=VoxBridgeMic
   pactl load-module module-null-sink sink_name=VoxBridgeLoop sink_properties=device.description=VoxBridgeLoop
   ```
2. Use **VoxBridgeMic** monitor / sink as the virtual microphone output from VoxBridge.
3. Route meeting playback into **VoxBridgeLoop** (or use a loopback module) and set that as `virtual_cable_input`.
4. In Slack/Teams, pick the virtual mic as the input device; listen on your real headphones via VoxBridge.

### macOS (BlackHole)

1. Install [BlackHole](https://existential.audio/blackhole/) (16ch or 2ch).
2. Create a Multi-Output Device in **Audio MIDI Setup** if you need to hear the call while capturing it.
3. Set VoxBridge `virtual_mic_output` / `virtual_cable_input` to the BlackHole device names from `voxbridge devices`.
4. In Slack/Teams, select BlackHole (or the multi-output) as microphone / speaker as appropriate.

### Windows (VB-Cable) — automated

```bash
voxbridge setup-audio --config voxbridge.toml --override-mic
```

This will:

1. Detect VB-Cable, or download/launch the official [VB-Audio Cable](https://vb-audio.com/Cable/) installer (accept UAC).
2. Patch `voxbridge.toml` with your **physical headset/mic** as input/output and `CABLE Input` / `CABLE Output` as the virtual bridge.
3. With `--override-mic` (or the GUI toggle), set the Windows **default recording** device to `CABLE Output` so Slack/Teams/Discord use translated audio when set to “Default”. Playback (headset speakers) is left alone.

In the GUI: **Install VB-Cable + configure** and **Route Slack/Teams through VoxBridge**.

**Headset:** yes — speak/listen on the headset; only the *call app microphone* is overridden to the cable.

Manual fallback: install from [vb-audio.com/Cable](https://vb-audio.com/Cable/), then `voxbridge devices` and edit names by hand.

### Slack / Microsoft Teams tips

- Prefer **outbound-only** first to validate that the call hears translated TTS.
- After enabling call override, set Slack/Teams mic to **Default device** (or explicitly `CABLE Output`).
- Disable platform noise suppression / “enhanced” audio processing if it eats the virtual mic.
- Keep outbound and inbound virtual devices **different** to avoid feedback loops.

## CLI

```
voxbridge devices
voxbridge init-config [--path voxbridge.toml] [--profile hybrid|local|dummy]
voxbridge doctor [--config voxbridge.toml]
voxbridge setup-local [--config voxbridge.toml]
voxbridge setup-audio [--config voxbridge.toml] [--override-mic]
voxbridge call-override [--action toggle|on|off]
voxbridge gui [--config voxbridge.toml]
voxbridge run --config voxbridge.toml [--mode bidirectional|outbound-only|inbound-only] [--subtitle-log subs.jsonl]
```

## Development

```bash
cargo check
cargo test
cargo build --features whisper-local   # optional heavy STT
```

### Real-time audio rules

- Never allocate heavily, take locks, or do I/O inside `cpal` callbacks.
- Always bridge audio threads ↔ Tokio via lock-free `ringbuf` queues.
- Log stage latencies; target end-to-end &lt; 2.0 s.

## Ducking (inbound)

While translated TTS plays on your headphones, the original call audio can be:

- **Ducked** (`ducking.factor = 0.2`) — hear both, original quieter
- **Muted** (`ducking.mute_original = true`) — only the translation
- **Full dub** (`ducking.pass_through_original = false`) — never play original; only TTS

Outbound and inbound stay on separate devices/channels to reduce feedback loops.

## Roadmap

- [ ] Silero VAD (ONNX) behind a feature flag
- [ ] Full `whisper-rs` local STT integration
- [x] Partial STT transcripts while speaking (`pipeline.partial_transcripts`)
- [x] Adaptive energy VAD (noise-floor tracking)
- [x] Half-duplex echo gate between outbound/inbound
- [x] TTS gain + soft limiter
- [x] JSONL / SRT subtitle log + `voxbridge doctor`
- [x] Desktop control panel (`voxbridge gui`) with live feature toggles
- [x] Call notes Markdown + notes translation toggle
- [ ] Native Piper / Kokoro bindings (avoid CLI spawn)
- [ ] System tray / auto-start on login
- [ ] Device picker inside the GUI
- [ ] Full AEC (adaptive filter) beyond half-duplex gate
- [x] Ducking mixer for inbound original + TTS
- [ ] Packaging: Homebrew, Scoop, Flatpak / MSI / DMG

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.

Experimental live Soniox streaming profile and A/B test: [docs/STREAMING.md](docs/STREAMING.md).
Cloud API cost estimates: [docs/COSTS.md](docs/COSTS.md).

