#!/usr/bin/env python3
"""Background voice trainer — separate process, does not touch the live call path.

Two very different jobs (do not confuse them):

A) LIGHT pack update (seconds)
   - Rebuilds personal prompt phrases from corrections/clips.
   - Safe anytime VoxBridge is on, even mid-call.
   - This is NOT neural-network training.

B) HEAVY fine-tune of Whisper weights (tens of minutes → hours)
   - Only if VOXBRIDGE_ENABLE_FINETUNE=1.
   - Only after IDLE_SEC without new speech clips (default 5 min), so it
     does not fight the CPU while you are talking.
   - On this PC (CPU): often 1–4+ hours for a small LoRA; with GPU/Colab
     often ~20–90 minutes. We currently QUEUE the job (manifest), we do
     not burn the CPU by default.

"No reentrena en vivo" = never updates Whisper *weights* while you speak.
The app can still learn phrases/prompt in the background.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLIPS = Path(os.environ.get("VOXBRIDGE_CLIPS_DIR", ROOT / "voxbridge-clips"))
CORR = Path(os.environ.get("VOXBRIDGE_CORRECTIONS", ROOT / "voxbridge-corrections.jsonl"))
PACK = Path(os.environ.get("VOXBRIDGE_VOICE_PACK", ROOT / "voxbridge-voice-pack.json"))
STATE = Path(os.environ.get("VOXBRIDGE_TRAINER_STATE", ROOT / "voxbridge-trainer-state.json"))
STT_RELOAD = os.environ.get("VOXBRIDGE_STT_RELOAD", "http://127.0.0.1:8080/v1/reload")
POLL_SEC = float(os.environ.get("VOXBRIDGE_TRAINER_POLL", "20"))
MIN_LABELED = int(os.environ.get("VOXBRIDGE_TRAINER_MIN_LABELED", "8"))
ENABLE_FINETUNE = os.environ.get("VOXBRIDGE_ENABLE_FINETUNE", "0") == "1"
# Wait this long after last new clip before queuing heavy fine-tune.
IDLE_SEC = float(os.environ.get("VOXBRIDGE_IDLE_TRAIN_SEC", "300"))  # 5 minutes


def load_state() -> dict:
    if STATE.is_file():
        try:
            return json.loads(STATE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"last_labeled": 0, "last_pack_phrases": 0, "finetune_runs": 0}


def save_state(state: dict) -> None:
    STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def collect_labeled() -> list[dict]:
    rows: list[dict] = []
    if CLIPS.is_dir():
        for path in sorted(CLIPS.glob("*.json")):
            if path.name in ("index.jsonl",):
                continue
            try:
                row = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if row.get("labeled") and (row.get("correct") or "").strip():
                row["_path"] = str(path)
                rows.append(row)
    # Also fold GUI corrections (may not have wav yet).
    if CORR.is_file():
        for line in CORR.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            correct = (row.get("correct") or "").strip()
            if correct:
                rows.append(
                    {
                        "heard": row.get("heard", ""),
                        "correct": correct,
                        "ok": row.get("ok", False),
                        "labeled": True,
                        "wav": None,
                    }
                )
    return rows


def _looks_like_loop(text: str) -> bool:
    """Skip Whisper stutter junk that must never enter the prompt pack."""
    import re

    tokens = re.findall(r"\w+", text, flags=re.UNICODE)
    if len(tokens) < 4:
        return False
    low = [t.lower() for t in tokens]
    run = max_run = 1
    for i in range(1, len(low)):
        if low[i] == low[i - 1]:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 1
    if max_run >= 4:
        return True
    from collections import Counter

    _, cnt = Counter(low).most_common(1)[0]
    return cnt >= 4 and cnt / float(len(low)) >= 0.45


def build_pack(labeled: list[dict]) -> dict:
    phrases: list[str] = []
    seen: set[str] = set()
    for row in labeled:
        t = (row.get("correct") or "").strip()
        key = t.lower()
        if t and key not in seen and not _looks_like_loop(t):
            seen.add(key)
            phrases.append(t)
    # Prefer most recent phrases for the prompt.
    phrases = phrases[-40:]
    return {
        "updated_unix_ms": int(time.time() * 1000),
        "labeled_count": len(labeled),
        "phrases": phrases,
        "prompt_es": ", ".join(phrases[-16:]) if phrases else "",
    }


def write_pack(pack: dict) -> None:
    PACK.write_text(json.dumps(pack, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[trainer] wrote pack phrases={len(pack.get('phrases', []))} → {PACK}")


def notify_stt_reload() -> bool:
    try:
        req = urllib.request.Request(
            STT_RELOAD,
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            print(f"[trainer] STT reload → {resp.status} {body}")
            return True
    except urllib.error.URLError as exc:
        print(f"[trainer] STT reload skipped (server down?): {exc}")
        return False


def last_speech_unix() -> float:
    """Approx. last time the user spoke (newest clip / last_clip.txt)."""
    newest = 0.0
    last = CLIPS / "last_clip.txt"
    if last.is_file():
        newest = max(newest, last.stat().st_mtime)
    if CLIPS.is_dir():
        for wav in CLIPS.glob("*.wav"):
            newest = max(newest, wav.stat().st_mtime)
    return newest


def idle_seconds() -> float:
    last = last_speech_unix()
    if last <= 0:
        return 1e9  # no speech yet → treat as idle
    return max(0.0, time.time() - last)


def maybe_queue_finetune(labeled: list[dict], state: dict) -> None:
    """Heavy job — only when enabled AND user has been idle IDLE_SEC."""
    if not ENABLE_FINETUNE:
        return
    idle = idle_seconds()
    if idle < IDLE_SEC:
        print(f"[trainer] fine-tune waiting for idle ({idle:.0f}/{IDLE_SEC:.0f}s silence)")
        return
    with_wav = [r for r in labeled if r.get("wav") and Path(r["wav"]).is_file()]
    if len(with_wav) < MIN_LABELED:
        return
    if state.get("finetune_runs", 0) > 0 and len(with_wav) < state.get("last_finetune_n", 0) + MIN_LABELED:
        return
    manifest = CLIPS / "finetune_manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as f:
        for row in with_wav:
            f.write(
                json.dumps(
                    {
                        "audio": row["wav"],
                        "text": row.get("correct") or row.get("heard") or "",
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    flag = CLIPS / "FINETUNE_REQUESTED"
    flag.write_text(
        f"manifest={manifest}\nn={len(with_wav)}\nidle_sec={idle:.0f}\n"
        "Heavy Whisper LoRA is NOT auto-run here (protects call CPU).\n"
        "Typical duration: CPU 1–4h+, GPU/Colab ~20–90min for small LoRA.\n"
        "After training, point VOXBRIDGE_WHISPER_MODEL / model path at the new weights.\n",
        encoding="utf-8",
    )
    state["finetune_runs"] = int(state.get("finetune_runs", 0)) + 1
    state["last_finetune_n"] = len(with_wav)
    print(f"[trainer] fine-tune QUEUED after {idle:.0f}s idle ({len(with_wav)} wavs) → {flag}")


def loop() -> None:
    print(
        f"[trainer] watching {CLIPS} every {POLL_SEC}s "
        f"(min_labeled={MIN_LABELED}, idle_finetune={IDLE_SEC}s, heavy={ENABLE_FINETUNE})"
    )
    print("[trainer] light pack = seconds anytime; heavy weights = only after silence")
    state = load_state()
    while True:
        try:
            labeled = collect_labeled()
            n = len(labeled)
            # Light path: safe while talking (prompt pack only).
            if n >= MIN_LABELED and n != state.get("last_labeled"):
                pack = build_pack(labeled)
                if len(pack["phrases"]) != state.get("last_pack_phrases") or n > state.get(
                    "last_labeled", 0
                ):
                    write_pack(pack)
                    notify_stt_reload()
                    # Keep speaker reference WAV fresh for clone TTS.
                    try:
                        import subprocess

                        script = ROOT / "scripts" / "build_voice_reference.py"
                        subprocess.run(
                            [sys.executable, str(script)],
                            cwd=str(ROOT),
                            check=False,
                            timeout=120,
                        )
                    except Exception as exc:
                        print(f"[trainer] voice-ref rebuild skipped: {exc}")
                    state["last_labeled"] = n
                    state["last_pack_phrases"] = len(pack["phrases"])
                    save_state(state)
            elif n < MIN_LABELED:
                print(f"[trainer] waiting for labels ({n}/{MIN_LABELED})")

            # Heavy path: only after IDLE_SEC without new speech.
            maybe_queue_finetune(labeled, state)
            save_state(state)
        except Exception as exc:
            print(f"[trainer] error: {exc}")
        time.sleep(POLL_SEC)


if __name__ == "__main__":
    try:
        loop()
    except KeyboardInterrupt:
        print("[trainer] stop")
        sys.exit(0)
