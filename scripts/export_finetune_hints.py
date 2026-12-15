#!/usr/bin/env python3
"""Summarize parallel-learning data collected during calls.

During each call VoxBridge saves:
  voxbridge-clips/*.wav + *.json   — raw utterances (grows automatically)
  voxbridge-corrections.jsonl      — ✓/✗ labels from the GUI

Weights are NOT updated live. When you have enough labeled clips, fine-tune
Whisper (LoRA/Colab) offline and swap the model.
"""

from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIPS = os.environ.get("VOXBRIDGE_CLIPS_DIR", os.path.join(ROOT, "voxbridge-clips"))
CORR = os.environ.get("VOXBRIDGE_CORRECTIONS", os.path.join(ROOT, "voxbridge-corrections.jsonl"))


def main() -> int:
    wavs = []
    labeled = []
    if os.path.isdir(CLIPS):
        for name in os.listdir(CLIPS):
            if name.endswith(".wav"):
                wavs.append(name)
            if name.endswith(".json"):
                try:
                    with open(os.path.join(CLIPS, name), encoding="utf-8") as f:
                        row = json.load(f)
                    if row.get("labeled"):
                        labeled.append(row)
                except Exception:
                    pass

    fixes = []
    if os.path.isfile(CORR):
        with open(CORR, encoding="utf-8") as f:
            for line in f:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not row.get("ok", False):
                    fixes.append(row)

    print(f"clips dir: {CLIPS}")
    print(f"  wav utterances saved: {len(wavs)}")
    print(f"  labeled (✓/✗ linked): {len(labeled)}")
    print(f"  text corrections:     {len(fixes)}")
    print()
    if labeled:
        print("Recent labeled pairs:")
        for row in labeled[-8:]:
            print(f"  {row.get('heard')!r} → {row.get('correct')!r}")
    print()
    print("Parallel learning loop:")
    print("  1. Talk in Slack → each phrase auto-saves WAV (no extra data needed)")
    print("  2. Press Corregir ✗ when STT is wrong → labels that WAV")
    print("  3. Prompt improves immediately; weights need a later fine-tune job")
    print("  4. Target ~50–200 labeled clips before LoRA training is worthwhile")
    return 0


if __name__ == "__main__":
    sys.exit(main())
