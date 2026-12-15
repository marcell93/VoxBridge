#!/usr/bin/env python3
"""Minimal OpenAI-compatible Whisper HTTP server for VoxBridge (faster-whisper).

POST /v1/audio/transcriptions  (multipart form: file=..., optional language=)

Short utterances (<~2s) often get poisoned by previous-transcript context
(e.g. "no funciona" → "No puse nada", "uno dos tres" → "Un otro"). For those
we decode without rolling context and with a slightly larger beam.
"""

from __future__ import annotations

import io
import json
import os
import re
import time
import unicodedata
from collections import deque
from difflib import SequenceMatcher
from typing import Optional

import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from pydantic import BaseModel
import uvicorn

# `base` was too weak for this mic/accent and kept echoing prior garbage via context.
# `small` is the practical CPU upgrade; set VOXBRIDGE_WHISPER_MODEL=distil-large-v3 for more accuracy.
MODEL_SIZE = os.environ.get("VOXBRIDGE_WHISPER_MODEL", "small")
DEVICE = os.environ.get("VOXBRIDGE_WHISPER_DEVICE", "cpu")
COMPUTE = os.environ.get("VOXBRIDGE_WHISPER_COMPUTE", "int8")
# Beam 1 for short clips (latency); slightly higher for longer phrases.
BEAM_SIZE = int(os.environ.get("VOXBRIDGE_WHISPER_BEAM", "2"))
BEAM_SHORT = int(os.environ.get("VOXBRIDGE_WHISPER_BEAM_SHORT", "1"))

# Short vocab only — never dump full prior transcripts (they get echoed).
INITIAL_PROMPT_ES = os.environ.get(
    "VOXBRIDGE_WHISPER_PROMPT_ES",
    "Español rioplatense. deploy, pull request, Slack, producción, "
    "funcionar, más rápido, velocidad, reunión, código, servicio.",
)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORRECTIONS_PATH = os.environ.get(
    "VOXBRIDGE_CORRECTIONS",
    os.path.join(_ROOT, "voxbridge-corrections.jsonl"),
)
# Parallel learning: every call utterance is saved here for later fine-tune.
CLIPS_DIR = os.environ.get("VOXBRIDGE_CLIPS_DIR", os.path.join(_ROOT, "voxbridge-clips"))
SAVE_CLIPS = os.environ.get("VOXBRIDGE_SAVE_CLIPS", "1") != "0"

# Default 0: prior transcripts poisoned live Spanish ("voy un, velocidad" stuck forever).
CONTEXT_MAX = int(os.environ.get("VOXBRIDGE_WHISPER_CONTEXT", "0"))
CONTEXT_MIN_AUDIO_MS = int(os.environ.get("VOXBRIDGE_WHISPER_CONTEXT_MIN_MS", "4000"))
_recent_transcripts: deque[str] = deque(maxlen=max(1, CONTEXT_MAX or 1))
_corrections_mtime: float = 0.0
_pack_mtime: float = 0.0
_user_phrases: list[str] = []
# heard_norm → preferred correct text (from GUI thumbs-down / edits)
_correction_pairs: list[tuple[str, str]] = []
# (norm, original) for snapping near-miss transcripts to calibration phrases
_phrase_norms: list[tuple[str, str]] = []
_hotwords: str = ""
VOICE_PACK_PATH = os.environ.get(
    "VOXBRIDGE_VOICE_PACK",
    os.path.join(_ROOT, "voxbridge-voice-pack.json"),
)
# Post-STT snap thresholds (calibration actually corrects output, not just prompt bias)
PAIR_EXACT_OR_FUZZY = float(os.environ.get("VOXBRIDGE_STT_PAIR_RATIO", "0.78"))
PHRASE_SNAP_LONG = float(os.environ.get("VOXBRIDGE_STT_SNAP_LONG", "0.72"))
PHRASE_SNAP_SHORT = float(os.environ.get("VOXBRIDGE_STT_SNAP_SHORT", "0.82"))


def reload_user_corrections(force: bool = False) -> None:
    """Load phrases + heard→correct pairs from GUI corrections + voice pack."""
    global _corrections_mtime, _pack_mtime, _user_phrases
    global _correction_pairs, _phrase_norms, _hotwords
    phrases: list[str] = []
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    pair_seen: set[str] = set()

    def add(text: str) -> None:
        t = (text or "").strip()
        key = t.lower()
        # Never learn Whisper stutter loops into the personal lexicon.
        if not t or key in seen or is_repetition_loop(t):
            return
        seen.add(key)
        phrases.append(t)

    def add_pair(heard: str, correct: str) -> None:
        h = (heard or "").strip()
        c = (correct or "").strip()
        if not h or not c:
            return
        if is_repetition_loop(c):
            return
        hn = normalize_text(h)
        cn = normalize_text(c)
        if not hn or hn == cn:
            return
        key = f"{hn}=>{cn}"
        if key in pair_seen:
            return
        pair_seen.add(key)
        pairs.append((hn, c))
        add(c)

    corr_mtime = 0.0
    try:
        corr_mtime = os.path.getmtime(CORRECTIONS_PATH)
    except OSError:
        pass
    pack_mtime = 0.0
    try:
        pack_mtime = os.path.getmtime(VOICE_PACK_PATH)
    except OSError:
        pass

    if (
        not force
        and corr_mtime == _corrections_mtime
        and pack_mtime == _pack_mtime
        and _user_phrases
    ):
        return

    _corrections_mtime = corr_mtime
    _pack_mtime = pack_mtime

    try:
        with open(CORRECTIONS_PATH, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                correct = row.get("correct") or ""
                heard = row.get("heard") or ""
                add(correct)
                add_pair(heard, correct)
    except OSError:
        pass

    try:
        with open(VOICE_PACK_PATH, "r", encoding="utf-8") as f:
            pack = json.load(f)
        for p in pack.get("phrases") or []:
            add(p)
        # Do not add the giant prompt_es blob as a single "phrase" — it poisons snap.
    except OSError:
        pass

    # Labeled clips (gold text from calibration) reinforce the phrase list.
    try:
        for name in os.listdir(CLIPS_DIR):
            if not name.endswith(".json") or name.startswith("_"):
                continue
            path = os.path.join(CLIPS_DIR, name)
            try:
                with open(path, encoding="utf-8") as f:
                    row = json.load(f)
            except Exception:
                continue
            if not row.get("labeled"):
                continue
            correct = (row.get("correct") or "").strip()
            heard = (row.get("heard") or "").strip()
            add(correct)
            add_pair(heard, correct)
    except OSError:
        pass

    _user_phrases = phrases[-60:]
    _correction_pairs = pairs[-120:]
    _phrase_norms = [(normalize_text(p), p) for p in _user_phrases if normalize_text(p)]
    words: set[str] = set()
    for p in _user_phrases:
        for w in normalize_text(p).split():
            if len(w) >= 3:
                words.add(w)
    _hotwords = ", ".join(sorted(words)[:80])
    print(
        f"[stt] loaded {len(_user_phrases)} phrases, {len(_correction_pairs)} pairs, "
        f"{len(words)} hotwords (corrections+pack+clips)"
    )

# Only reject known YouTube/noise hallucinations — NOT real greetings.
HALLUCINATION_EXACT = {
    "thanks for watching",
    "subtitles by",
    "subtitulos",
    "subtitulos por la comunidad",
    "amen",
    "mm",
    "mmm",
    "uh",
    "um",
    "un otro",
    "no puse nada",
}

NO_SPEECH_PROB_MAX = float(os.environ.get("VOXBRIDGE_WHISPER_NO_SPEECH_MAX", "0.72"))
# Quiet Spanish mic clips often land around -1.5…-2.2; -1.05 dropped almost everything.
AVG_LOGPROB_MIN = float(os.environ.get("VOXBRIDGE_WHISPER_AVG_LOGPROB_MIN", "-1.75"))
MIN_AUDIO_RMS = float(os.environ.get("VOXBRIDGE_WHISPER_MIN_RMS", "0.0035"))
# Boost quiet utterances toward this RMS so Whisper hears them (cap gain).
TARGET_RMS = float(os.environ.get("VOXBRIDGE_WHISPER_TARGET_RMS", "0.035"))
# Cap hard: 10× AGC turned quiet noise into confident garbage transcripts.
MAX_AGC_GAIN = float(os.environ.get("VOXBRIDGE_WHISPER_MAX_AGC", "4.0"))

app = FastAPI(title="VoxBridge Whisper STT")
_model = None


def get_model():
    global _model
    if _model is None:
        from faster_whisper import WhisperModel

        print(f"Loading faster-whisper model={MODEL_SIZE} device={DEVICE} compute={COMPUTE}")
        _model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE)
    return _model


def pcm16_mono_f32(raw: bytes, sample_rate_hint: int = 16000) -> tuple[np.ndarray, int]:
    import wave

    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        with wave.open(io.BytesIO(raw), "rb") as wf:
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if width != 2:
            raise ValueError(f"unsupported sample width {width}")
        samples = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
        return samples, rate
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, sample_rate_hint


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = "".join(
        c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn"
    )
    text = re.sub(r"[¡!¿?.,;:\"'`]+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def is_repetition_loop(text: str, audio_ms: int = 0) -> Optional[str]:
    """Detect Whisper stutter loops (e.g. 'fantasía,' ×50 for 1s of audio)."""
    tokens = re.findall(r"\w+", text, flags=re.UNICODE)
    if len(tokens) < 4:
        return None
    norms = [normalize_text(t) for t in tokens if normalize_text(t)]
    if len(norms) < 4:
        return None
    # Speaking rate ceiling: ~5 words/s; above 2× that is almost always a loop.
    if audio_ms > 0:
        max_words = max(6, int(audio_ms / 180) + 3)
        if len(norms) > max_words * 2:
            return f"too_many_words:{len(norms)}>{max_words * 2}"
    run = 1
    max_run = 1
    for i in range(1, len(norms)):
        if norms[i] == norms[i - 1]:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 1
    if max_run >= 4:
        return f"repeat_run:{norms[0]}x{max_run}"
    from collections import Counter

    top, cnt = Counter(norms).most_common(1)[0]
    if cnt >= 4 and cnt / float(len(norms)) >= 0.45:
        return f"repeat_dom:{top}x{cnt}"
    return None


def is_hallucination(text: str, audio_ms: int = 0) -> bool:
    n = normalize_text(text)
    if not n:
        return True
    if n in HALLUCINATION_EXACT:
        return True
    # Single letter only (keep "ah", "no", "si", "ok", greetings).
    if len(n) <= 1:
        return True
    if is_repetition_loop(text, audio_ms):
        return True
    return False


def _token_jaccard(a: str, b: str) -> float:
    ta = set(a.split())
    tb = set(b.split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / float(len(ta | tb))


def apply_personal_lexicon(text: str) -> tuple[str, Optional[str]]:
    """Map Whisper output onto calibration corrections / phrases.

    initial_prompt alone barely moves the needle; this post-pass is what makes
    calibration useful for live calls (heard→correct + nearest-phrase snap).
    """
    raw = (text or "").strip()
    if not raw:
        return raw, None
    n = normalize_text(raw)
    if not n:
        return raw, None

    # 1) Exact / fuzzy match against past heard→correct labels.
    # Only remap when the transcript looks like the *mistake*, not the gold text.
    best_pair: Optional[str] = None
    best_pair_r = 0.0
    for hn, correct in _correction_pairs:
        if n == hn:
            return correct, "pair_exact"
        cn = normalize_text(correct)
        if n == cn:
            continue
        r_heard = SequenceMatcher(None, n, hn).ratio()
        r_gold = SequenceMatcher(None, n, cn).ratio() if cn else 0.0
        if r_heard < PAIR_EXACT_OR_FUZZY or r_heard < r_gold:
            continue
        if r_heard > best_pair_r:
            best_pair_r = r_heard
            best_pair = correct
    if best_pair is not None:
        return best_pair, f"pair_{best_pair_r:.2f}"

    # 2) Snap to nearest personal / calibration phrase
    best_phrase: Optional[str] = None
    best_phrase_r = 0.0
    for pn, original in _phrase_norms:
        if not pn:
            continue
        if n == pn:
            return original, "phrase_exact"
        seq = SequenceMatcher(None, n, pn).ratio()
        jac = _token_jaccard(n, pn)
        r = max(seq, 0.55 * seq + 0.45 * jac)
        if r > best_phrase_r:
            best_phrase_r = r
            best_phrase = original
    thresh = PHRASE_SNAP_LONG if len(n) >= 18 else PHRASE_SNAP_SHORT
    if best_phrase is not None and best_phrase_r >= thresh:
        return best_phrase, f"snap_{best_phrase_r:.2f}"

    return raw, None


def save_utterance_clip(
    audio_f32: np.ndarray,
    sample_rate: int,
    heard: str,
    rejected: Optional[str],
    meta: dict,
) -> Optional[str]:
    """Save WAV + JSON for this utterance (dataset grows during every call)."""
    if not SAVE_CLIPS or len(audio_f32) < 1600:
        return None
    try:
        os.makedirs(CLIPS_DIR, exist_ok=True)
        clip_id = str(int(time.time() * 1000))
        wav_path = os.path.join(CLIPS_DIR, f"{clip_id}.wav")
        json_path = os.path.join(CLIPS_DIR, f"{clip_id}.json")
        import wave

        pcm = np.clip(audio_f32 * 32767.0, -32768, 32767).astype(np.int16)
        with wave.open(wav_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate) or 16000)
            wf.writeframes(pcm.tobytes())
        row = {
            "id": clip_id,
            "wav": wav_path,
            "heard": heard,
            "correct": heard if heard else "",
            "labeled": False,
            "rejected": rejected,
            **meta,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(row, f, ensure_ascii=False, indent=0)
        with open(os.path.join(CLIPS_DIR, "last_clip.txt"), "w", encoding="utf-8") as f:
            f.write(clip_id)
        # Append index line for fine-tune export later.
        with open(os.path.join(CLIPS_DIR, "index.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": clip_id, "wav": wav_path, "heard": heard}, ensure_ascii=False) + "\n")
        return clip_id
    except Exception as exc:
        print(f"[stt] clip save failed: {exc}")
        return None


def label_clip(clip_id: str, correct: str, ok: bool) -> bool:
    json_path = os.path.join(CLIPS_DIR, f"{clip_id}.json")
    if not os.path.isfile(json_path):
        return False
    try:
        with open(json_path, encoding="utf-8") as f:
            row = json.load(f)
        row["correct"] = correct.strip()
        row["labeled"] = True
        row["ok"] = ok
        row["labeled_ts"] = int(time.time() * 1000)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(row, f, ensure_ascii=False, indent=0)
        return True
    except Exception as exc:
        print(f"[stt] label failed: {exc}")
        return False


@app.get("/health")
def health():
    n_clips = 0
    try:
        n_clips = len([n for n in os.listdir(CLIPS_DIR) if n.endswith(".wav")])
    except OSError:
        pass
    return {
        "ok": True,
        "model": MODEL_SIZE,
        "context_size": len(_recent_transcripts),
        "clips_saved": n_clips,
        "clips_dir": CLIPS_DIR,
    }


class LabelBody(BaseModel):
    correct: str
    ok: bool = False
    clip_id: Optional[str] = None
    heard: Optional[str] = None


@app.post("/v1/label")
def label_last(body: LabelBody):
    """Attach a human correction to the latest (or given) clip — parallel learning."""
    clip_id = body.clip_id
    if not clip_id:
        last = os.path.join(CLIPS_DIR, "last_clip.txt")
        try:
            with open(last, encoding="utf-8") as f:
                clip_id = f.read().strip()
        except OSError:
            clip_id = None
    if not clip_id:
        return JSONResponse({"ok": False, "error": "no clip"}, status_code=404)
    ok = label_clip(clip_id, body.correct, body.ok)
    if ok:
        reload_user_corrections(force=True)
        print(f"[stt] labeled clip={clip_id} ok={body.ok} correct={body.correct!r}")
    return {"ok": ok, "clip_id": clip_id}


@app.post("/v1/reload")
def reload_personal_pack():
    """Called by voice_trainer_worker — hot-reload phrases without restarting STT."""
    reload_user_corrections(force=True)
    return {
        "ok": True,
        "phrases": len(_user_phrases),
        "pairs": len(_correction_pairs),
        "hotwords": len(_hotwords.split(", ")) if _hotwords else 0,
        "model": MODEL_SIZE,
        "note": "lexicon+prompt reloaded; model weights unchanged",
    }


@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    language: Optional[str] = Form(None),
    model: Optional[str] = Form(None),
    response_format: Optional[str] = Form("json"),
):
    t0 = time.perf_counter()
    raw = await file.read()
    try:
        audio, rate = pcm16_mono_f32(raw)
    except Exception as exc:
        return JSONResponse({"error": f"decode failed: {exc}"}, status_code=400)

    audio_ms = int(round(1000.0 * len(audio) / float(rate or 16000))) if len(audio) else 0
    rms = float(np.sqrt(np.mean(np.square(audio)))) if len(audio) else 0.0

    if len(audio) < 1600 or rms < MIN_AUDIO_RMS:
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
        print(f"[stt] skip quiet audio_ms={audio_ms} rms={rms:.4f}")
        if response_format == "text":
            return PlainTextResponse("")
        return JSONResponse(
            {
                "text": "",
                "language": language,
                "duration_ms": audio_ms,
                "inference_ms": elapsed_ms,
                "model": MODEL_SIZE,
                "skipped": "low_rms",
                "rms": rms,
            }
        )

    # Quiet mic → whisper returns empty / very low logprob. Soft AGC before decode.
    agc_gain = 1.0
    if rms > 0.0 and rms < TARGET_RMS:
        agc_gain = min(TARGET_RMS / rms, MAX_AGC_GAIN)
        audio = np.clip(audio * agc_gain, -1.0, 1.0).astype(np.float32)

    if rate != 16000 and len(audio) > 0:
        duration = len(audio) / float(rate)
        target_len = max(1, int(duration * 16000))
        x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        audio = np.interp(x_new, x_old, audio).astype(np.float32)

    lang = (language or "").strip().lower() or None
    short = audio_ms < CONTEXT_MIN_AUDIO_MS
    beam = BEAM_SHORT if short else BEAM_SIZE
    # Short quiet clips need a looser floor or we return empty constantly.
    lp_floor = AVG_LOGPROB_MIN - (0.25 if short else 0.0)

    reload_user_corrections()

    # Vocab bias only — full calibration sentences go through post-lexicon, not prompt
    # (dumping sentences into initial_prompt makes Whisper echo them).
    prompt_parts: list[str] = []
    if lang in (None, "es", "spanish"):
        prompt_parts.append(INITIAL_PROMPT_ES)
    # Hotwords go to the dedicated API arg only — stuffing them into the prompt
    # made Whisper echo random vocabulary as the transcript.
    used_ctx = 0
    if CONTEXT_MAX > 0 and (not short) and _recent_transcripts:
        # Only reuse prior text that does not look like a stuck fragment.
        safe = [
            t
            for t in _recent_transcripts
            if t and len(t.split()) >= 3 and not is_repetition_loop(t)
        ]
        if safe:
            prompt_parts.append(" ".join(list(safe)[-CONTEXT_MAX:]))
            used_ctx = len(safe[-CONTEXT_MAX:])
    initial_prompt = " ".join(prompt_parts) if prompt_parts else None

    whisper = get_model()
    tx_kwargs = dict(
        language=lang,
        beam_size=beam,
        best_of=beam,
        temperature=0.0,
        vad_filter=False,
        condition_on_previous_text=False,
        initial_prompt=initial_prompt,
        without_timestamps=True,
        no_speech_threshold=0.6,
        # Loops are caught by is_repetition_loop; keep compression mild for recall.
        compression_ratio_threshold=2.4,
        log_prob_threshold=lp_floor,
    )
    if _hotwords:
        tx_kwargs["hotwords"] = _hotwords
    try:
        segments, info = whisper.transcribe(audio, **tx_kwargs)
    except TypeError:
        # Older faster-whisper without hotwords=
        tx_kwargs.pop("hotwords", None)
        segments, info = whisper.transcribe(audio, **tx_kwargs)

    kept = []
    max_no_speech = 0.0
    min_logprob: Optional[float] = None
    best_fallback = ""
    best_fallback_lp = -999.0
    for seg in segments:
        no_speech = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        avg_lp = float(getattr(seg, "avg_logprob", 0.0) or 0.0)
        max_no_speech = max(max_no_speech, no_speech)
        min_logprob = avg_lp if min_logprob is None else min(min_logprob, avg_lp)
        piece = (seg.text or "").strip()
        if piece and avg_lp > best_fallback_lp and no_speech <= 0.85:
            best_fallback = piece
            best_fallback_lp = avg_lp
        if no_speech > NO_SPEECH_PROB_MAX:
            continue
        if avg_lp < lp_floor:
            continue
        if piece:
            kept.append(piece)
    logprob_val = 0.0 if min_logprob is None else min_logprob

    raw_text = " ".join(kept).strip()
    # If strict filters wiped everything but Whisper did propose text, keep best.
    if not raw_text and best_fallback and best_fallback_lp >= (lp_floor - 0.35):
        raw_text = best_fallback
        logprob_val = best_fallback_lp
    text = raw_text
    lexicon_hit: Optional[str] = None
    rejected = None
    loop_reason = is_repetition_loop(text, audio_ms) if text else None
    if text and loop_reason:
        # Try lexicon remap first (user may have labeled loop → real phrase).
        remapped, lexicon_hit = apply_personal_lexicon(text)
        if lexicon_hit and remapped and not is_repetition_loop(remapped, audio_ms):
            text = remapped
        else:
            rejected = f"loop:{loop_reason}:{text[:80]}"
            text = ""
            lexicon_hit = None
            _recent_transcripts.clear()
    elif text and is_hallucination(text, audio_ms):
        rejected = text
        text = ""
        _recent_transcripts.clear()
    elif text:
        text, lexicon_hit = apply_personal_lexicon(text)
        if text and is_repetition_loop(text, audio_ms):
            rejected = f"loop_after_lexicon:{text[:80]}"
            text = ""
            lexicon_hit = None
            _recent_transcripts.clear()
        else:
            _recent_transcripts.append(text)

    elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    detected = getattr(info, "language", lang)
    clip_id = save_utterance_clip(
        audio,
        16000,
        text or (rejected or ""),
        rejected,
        {
            "language": detected,
            "audio_ms": audio_ms,
            "rms": rms,
            "stt_ms": elapsed_ms,
            "logprob": logprob_val,
            "raw_text": raw_text,
            "lexicon": lexicon_hit,
        },
    )
    print(
        f"[stt] model={MODEL_SIZE} lang={detected} audio_ms={audio_ms} rms={rms:.4f} "
        f"agc={agc_gain:.1f}x stt_ms={elapsed_ms} beam={beam} short={short} used_ctx={used_ctx} "
        f"no_speech={max_no_speech:.2f} logprob={logprob_val:.2f} clip={clip_id} "
        f"text={text!r}"
        + (f" raw={raw_text!r}" if lexicon_hit and raw_text != text else "")
        + (f" lexicon={lexicon_hit}" if lexicon_hit else "")
        + (f" rejected={rejected!r}" if rejected else "")
    )

    if response_format == "text":
        return PlainTextResponse(text)
    return JSONResponse(
        {
            "text": text,
            "language": detected,
            "duration_ms": audio_ms,
            "inference_ms": elapsed_ms,
            "model": MODEL_SIZE,
            "rms": rms,
            "lexicon": lexicon_hit,
            "raw_text": raw_text if lexicon_hit else None,
            "no_speech_prob": max_no_speech,
            "avg_logprob": logprob_val,
            "rejected": rejected,
            "beam": beam,
            "used_context": used_ctx,
            "clip_id": clip_id,
        }
    )


if __name__ == "__main__":
    get_model()
    host = os.environ.get("VOXBRIDGE_WHISPER_HOST", "127.0.0.1")
    port = int(os.environ.get("VOXBRIDGE_WHISPER_PORT", "8080"))
    uvicorn.run(app, host=host, port=port, log_level="info")
