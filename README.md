# VoxBridge

**Real-time bidirectional speech-to-speech translation bridge** for live calls.

VoxBridge sits between your physical microphone / headphones and virtual audio devices so you can speak one language while Slack, Microsoft Teams, Discord, or Zoom hear another — with live subtitles in the console.

License: **MIT OR Apache-2.0**

## Features

- Bidirectional pipelines (outbound + inbound) running concurrently on Tokio
- Lock-free audio bridging (`cpal` ↔ `ringbuf`) — no HTTP, locks, or heavy allocs inside audio callbacks
- Modular traits: VAD, STT, Translator, TTS (swap local engines or HTTP APIs)
- Out-of-the-box **dummy** backends for routing / latency tests without models
- Optional local Whisper behind `--features whisper-local`
- Cross-platform: Linux (PipeWire/ALSA), macOS (CoreAudio + BlackHole), Windows (WASAPI + VB-Cable)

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
cargo run -- init-config --path voxbridge.toml

# Edit voxbridge.toml, then run (dummy STT/MT/TTS by default)
cargo run -- run --config voxbridge.toml

# Outbound only
cargo run -- run --config voxbridge.toml --mode outbound-only
```

Environment logging: `RUST_LOG=info,voxbridge=debug`

## Configuration (`voxbridge.toml`)

Key fields:

| Section | Fields |
|---------|--------|
| `audio` | `input_device`, `virtual_mic_output`, `virtual_cable_input`, `output_device`, `ring_capacity` |
| `languages` | `source`, `target` |
| `providers` | `stt` (`dummy`/`http`/`whisper-local`), `translator` (`dummy`/`http`/`ollama`), `tts` (`dummy`/`piper`/`http`) |
| `vad` | `energy_threshold`, `hangover_ms`, `frame_ms`, `preroll_ms`, `adaptive`, `adaptive_ratio`, `noise_alpha` |
| `ducking` | `factor`, `mute_original`, `pass_through_original` |
| `pipeline` | `min_utterance_ms`, `max_utterance_ms`, `partial_transcripts`, `partial_interval_ms` |
| `echo_gate` | `enabled`, `hold_ms` — half-duplex block so TTS is not re-translated |
| `audio` | also `output_gain`, `soft_limiter` |
| `subtitle_log` | optional JSONL path for transcripts / translations / latency |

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

### Windows (VB-Cable)

1. Install [VB-Audio Virtual Cable](https://vb-audio.com/Cable/).
2. Optionally install a second cable (VB-Cable A/B or VoiceMeeter) so outbound and inbound stay isolated.
3. Set VoxBridge outputs/inputs to `CABLE Input` / `CABLE Output` names shown by `voxbridge devices`.
4. In Slack or Microsoft Teams → Settings → Devices, choose the virtual cable as microphone; keep headphones as the physical output driven by VoxBridge inbound.

### Slack / Microsoft Teams tips

- Prefer **outbound-only** first to validate that the call hears translated TTS.
- Disable platform noise suppression / “enhanced” audio processing if it eats the virtual mic.
- Keep outbound and inbound virtual devices **different** to avoid feedback loops.

## CLI

```
voxbridge devices
voxbridge init-config [--path voxbridge.toml]
voxbridge doctor [--config voxbridge.toml]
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
- [x] JSONL subtitle log + `voxbridge doctor`
- [ ] Native Piper / Kokoro bindings (avoid CLI spawn)
- [ ] GUI device picker and live subtitle window
- [ ] Full AEC (adaptive filter) beyond half-duplex gate
- [x] Ducking mixer for inbound original + TTS
- [ ] Packaging: Homebrew, Scoop, Flatpak

## License

Licensed under either of:

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- MIT license ([LICENSE-MIT](LICENSE-MIT))

at your option.
