# Translation models ≈ 3.5 GB RAM (runtime)

Budget for VoxBridge: keep the **translator resident near ~3.5 GB RAM/VRAM** so Whisper + Piper + OS still fit on a typical 16 GB developer machine.

## Critical detail: short context for live speech

Live utterances are tiny (one sentence). Force a small context (`num_ctx` 512–2048) so the KV cache stays small. Otherwise Ollama may reserve 8K–32K and a “3 GB” model balloons past 5–8 GB.

VoxBridge’s Ollama client sets a low temperature and short-context options during bench / translation.

## Candidate shortlist (free / open weights)

| # | Ollama / pull tag | Est. RAM @ short ctx | Download | Tuned for MT? | Licence (check tag) | Notes |
|---|-------------------|----------------------|----------|---------------|---------------------|-------|
| A | `translategemma:4b` | **~3.5–4.2 GB** | 3.3 GB | **Yes** (55 langs) | Gemma ToU | Best specialized pick near budget; pin `num_ctx≤2048` |
| B | `qwen3:4b` | **~3.0–3.5 GB** | 2.5 GB | Generalist | Apache-2.0 | Strong multilingual; strip `<think>` if thinking tag |
| C | `llama3.2:3b` | **~2.5–3.3 GB** | 2.0 GB | Generalist | Llama | Safest under 3.5 GB; weaker on some languages |
| D | `qwen3:1.7b` | **~2.0–2.5 GB** | 1.4 GB | Generalist | Apache-2.0 | Fastest / lightest; quality drops |
| E | `gemma3:4b` | **~3.5–4.1 GB** | 3.3 GB | Generalist | Gemma ToU | Good phrasing; not MT-specialized |
| F | Index-Translate-2B Q4 | **~2.2 GB** | ~1.3 GB | **Yes** (150 langs) | Apache-2.0 | Via HF GGUF → Ollama; excellent if pull works |
| G | PLaMo-3-Translate-2B | **~2.7 GB** | ~1.8 GB | **Yes** (JP-strong) | check card | Prefer if Japanese is primary |

### Not in the 3.5 GB RAM club

| Model | Why excluded |
|-------|----------------|
| `qwen3.5:35b-a3b` / `qwen3:30b-a3b` | ~3B **active**, but **~19–22 GB resident** |
| `translategemma:12b` | ~8–10 GB resident |
| `qwen3:8b` | ~5–6 GB resident |

## Recommendation (before your own bench)

1. **Default to try first:** `translategemma:4b` with `num_ctx=1024` — MT-tuned, closest to the 3.5 GB goal for speech.
2. **If you must stay strictly under 3.5 GB measured:** `qwen3:4b` or `llama3.2:3b`, or Index-Translate-2B.
3. **If Spanish/English meetings:** run A vs B vs C with `voxbridge bench-translate` (below).
4. **If CJK-heavy:** prioritize `qwen3:4b` (and Index-Translate-2B if available).

We do **not** declare a permanent winner without your hardware numbers: RAM depends on CPU vs GPU, Ollama version, and context.

## How to test all of them

```bash
# Pull the shortlist you want
ollama pull translategemma:4b
ollama pull qwen3:4b
ollama pull llama3.2:3b
ollama pull qwen3:1.7b
ollama pull gemma3:4b

# Run the VoxBridge harness (latency + ollama ps size + sample translations)
voxbridge bench-translate --models translategemma:4b,qwen3:4b,llama3.2:3b,qwen3:1.7b,gemma3:4b
```

The harness prints a table: model, reported SIZE from `ollama ps`, median latency, and sample outputs for en↔es (and optional pairs).

## Aspects we score

| Aspect | Why it matters for VoxBridge |
|--------|------------------------------|
| Resident RAM (`ollama ps`) | Must leave room for STT + TTS |
| Latency / sentence | Live calls need &lt; ~500–800 ms MT if possible |
| Literal vs natural | Meeting speech ≠ literary translation |
| Language pair | en↔es vs en↔zh can reverse rankings |
| Licence | Gemma ToU vs Apache-2.0 for productization |
| Stability | Empty / chatty / thinking-tag leakage |
