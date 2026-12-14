# Recommended free / local models for VoxBridge

Target audience: **developer laptops/desktops** (typically 16–32 GB RAM, optional NVIDIA GPU 6–12 GB). Goal: stay offline-capable, low cost, and fast enough for live calls (target &lt; 2 s end-to-end).

## Important: Qwen “A3B” ≠ 3.5 GB on disk

Models named like **`qwen3:30b-a3b`** or **`qwen3.5:35b-a3b`** are **Mixture-of-Experts**:

| What people hear | What it actually means |
|------------------|------------------------|
| “Only 3B / 3.5B” | **Active** parameters per token → **speed** like a small model |
| Download / RAM | **All experts** still load → about **18–22 GB** (Q4) for 30B/35B-A3B |

So A3B is excellent if you have **~20 GB+ unified RAM or VRAM**. It is **not** a 3.5 GB download.

The model that *does* sit near **3.3 GB** and is translation-specialized is **TranslateGemma 4B**.

## Recommended stack (default for most developers)

| Stage | Model | Size (approx.) | Why |
|-------|--------|----------------|-----|
| **STT** | Whisper `base` or `small` (faster-whisper / whisper.cpp / OpenAI-compatible HTTP) | 150–500 MB | Good accuracy/latency on CPU; `small` if you have a GPU |
| **Translation** | **`translategemma:4b`** via Ollama | **~3.3 GB** | Built for translation, 55 languages, fits 8–16 GB machines |
| **TTS** | **Piper** ONNX voice | ~15–60 MB per voice | Faster than real-time on CPU, MIT-friendly voices |

Upgrade path when you have more memory:

| Hardware | Translation model | Command |
|----------|-------------------|---------|
| 8 GB RAM (tight) | `translategemma:4b` | `ollama pull translategemma:4b` |
| **16 GB RAM (typical dev)** | `translategemma:4b` (safe) or `translategemma:12b` (better) | `ollama pull translategemma:12b` |
| 24 GB+ VRAM / 32 GB unified | `qwen3.5:35b-a3b` or `qwen3:30b-a3b` | Fast MoE, ~22 GB download |
| CJK-heavy work | `qwen3:8b` (~5 GB) as alternative | Strong multilingual generalist |

Sources: [TranslateGemma on Ollama](https://ollama.com/library/translategemma), [Qwen3.5 35B-A3B](https://ollama.com/library/qwen3.5:35b-a3b) (~22 GB), community VRAM guides for Qwen3 30B-A3B (~19 GB Q4).

## Why not only a giant general chat model?

For **live speech**, dedicated translation models usually beat larger chat models at the same memory budget (lower latency, less “chatty” output). TranslateGemma is tuned for MT; Qwen A3B is a strong generalist MoE when you can afford the full weight file.

## STT notes

- Prefer **local** Whisper (faster-whisper HTTP sidecar, or `--features whisper-local` when wired) so call audio never leaves the machine.
- For live calls: `base` on CPU, `small` / `large-v3-turbo` on GPU.
- Cloud Whisper APIs work with `providers.stt = "http"` but are not free/private.

## TTS notes

- **Piper** is the default local choice for VoxBridge (`providers.tts = "piper"`).
- Pick one voice per language (e.g. `en_US-lessac-medium`, `es_ES-sharvard-medium`).
- Keep TTS on CPU so GPU/RAM stays available for STT + MT.

## One-shot local setup

```bash
# 1) Ollama + translation model (~3.3 GB)
ollama pull translategemma:4b

# 2) Install Piper + a voice model (see https://github.com/rhasspy/piper)
# 3) Run a local Whisper HTTP server OR set stt=dummy while testing audio routing

voxbridge setup-local          # prints checks + suggested pulls
cp configs/local-dev.toml voxbridge.toml
# edit device names from: voxbridge devices
voxbridge doctor --config voxbridge.toml
voxbridge gui --config voxbridge.toml
```

## Licence caution

- **TranslateGemma**: Gemma Terms of Use (check before commercial redistribution).
- **Qwen3 / Qwen3.5**: often Apache-2.0 (verify the specific tag).
- **NLLB-200**: CC-BY-NC — fine for personal use; not ideal if you sell the product.
- **Whisper / Piper**: generally permissive (check each voice/model card).
