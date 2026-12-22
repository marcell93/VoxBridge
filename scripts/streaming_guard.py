"""Opt-in turn-aware fallback for live Soniox; all captured audio stays in RAM.

The guard opens one streaming provider session per local speech turn and
releases provider-confirmed endpoints only if their STT confidence is adequate.
A whole-turn Groq fallback is allowed only before ANY speech has been emitted.
This intentionally trades some endpoint latency for reliability. No retries.
"""
from __future__ import annotations

import asyncio
from collections import Counter, deque
import io
import json
import math
import re
import struct
import wave

import httpx
from websockets.exceptions import ConnectionClosed, InvalidStatus

from streaming_gateway import MAX_FRAME, ProviderError, receive_events

FRAME_BYTES = 640  # 20 ms PCM16 mono
PREROLL_FRAMES = 10  # 200 ms
HANGOVER_BYTES = 600 * 32
MIN_VOICE_BYTES = 100 * 32
MAX_TURN_BYTES = 25 * 32000
MAX_BACKLOG_FRAMES = 100
GROQ = "http://127.0.0.1:8084"
FALLBACK_TIMEOUT_S = 10
QUIET_CONTINUE = .0025
QUIET_HANGOVER_MS = 1400
QUIET_MAX_GAIN = 128.0
WORD = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ']+")


def rms(frame):
    samples = struct.iter_unpack("<h", frame)
    n = len(frame) // 2
    return math.sqrt(sum(x[0] ** 2 for x in samples) / n) / 32768 if n else 0.0


def voiced(frame, threshold):
    return rms(frame) >= threshold


class QuietInput:
    """Opt-in sensitivity plus bounded per-turn gain, calibrated on preroll.

    A low percentile of recent idle frames estimates background level. The
    threshold is frozen for the turn, so speech cannot train itself away.
    This energy heuristic is not a neural VAD or a noise remover.
    """
    def __init__(self, base, enabled=False):
        self.base = base
        self.enabled = enabled
        self.threshold = base
        self.gain = 1.0

    def calibrate(self, preroll):
        if not self.enabled or not preroll:
            return
        values = sorted(rms(frame) for frame in preroll)
        # Keep the normal VAD floor once the preroll already has ordinary
        # speech energy; otherwise quiet tails retrigger extra turns.
        if values[-1] >= self.base:
            self.threshold = self.base
            return
        ambient = values[(len(values) - 1) // 5]
        self.threshold = min(self.base, max(.0002, ambient * 3.0))

    def activate(self, preroll):
        if not self.enabled:
            return
        levels = sorted(rms(f) for f in preroll if voiced(f, self.threshold))
        if levels:
            level = levels[round(.7 * (len(levels) - 1))]
            self.gain = min(QUIET_MAX_GAIN, max(1.0, .06 / max(.0002, level)))

    def amplify(self, frame):
        if not self.enabled or self.gain <= 1:
            return frame
        energy = rms(frame)
        # Reduce gain quickly on louder speech; don't chase quiet gaps.
        if energy >= self.threshold * 2:
            desired = min(QUIET_MAX_GAIN, max(1.0, .06 / energy))
            if desired < self.gain:
                self.gain = max(desired, self.gain * .5)
        samples = [x[0] for x in struct.iter_unpack("<h", frame)]
        peak = max(map(abs, samples), default=0)
        # Avoid hard clipping when a quiet speaker suddenly gets louder.
        gain = min(self.gain, 30000 / max(1, peak))
        return b"".join(struct.pack("<h", round(v * gain)) for v in samples)

    def speech_threshold(self):
        # After gain, judge continuation on the boosted signal so quiet
        # consonants are not treated as the end of the local turn.
        return QUIET_CONTINUE if self.enabled else self.base

    def reset(self):
        self.threshold = self.base
        self.gain = 1.0


def looks_untranslated(source, target):
    """True when a longer translation mostly copies the source words."""
    src = [w.lower() for w in WORD.findall(source) if len(w) > 2]
    tgt = {w.lower() for w in WORD.findall(target) if len(w) > 2}
    if len(src) < 3 or not tgt:
        return False
    overlap = sum(1 for word in src if word in tgt)
    return overlap / len(src) >= .6


VOSEO_COMMAND = re.compile(
    r"\b(compartí|mandá|mandale|pasame|pasá|fijate|avisame|revisá)\b", re.I)
PAST_MARK = re.compile(r"\b(ayer|anoche|recién|already|yesterday)\b", re.I)
EN_PAST = re.compile(r"\bI (shared|sent|passed|told|asked|checked)\b", re.I)


def voseo_as_past(source, target):
    """Rioplatense imperatives must not be spoken as English past tense."""
    if PAST_MARK.search(source):
        return False
    return bool(VOSEO_COMMAND.search(source) and EN_PAST.search(target))


# Only compare explicit standalone integers on both sides. Formatted numbers,
# amounts with decimal/group separators, dates, times, versions, or spelled-out
# numbers are deliberately left to semantic evaluation (avoid false alarms).
NUMERAL = re.compile(r"(?<!\w)\d+(?:[.,:/-]\d+)*(?!\w)")


def explicit_numeral_mismatch(source, target):
    src, dst = NUMERAL.findall(source), NUMERAL.findall(target)
    if not src or len(src) != len(dst) or not all(n.isdecimal() for n in src + dst):
        return False
    return Counter(n.lstrip("0") or "0" for n in src) != Counter(n.lstrip("0") or "0" for n in dst)


def translation_problem(source, target, *, fluid=False):
    if looks_untranslated(source, target):
        return "untranslated output"
    if voseo_as_past(source, target):
        return "voseo imperative translated as past"
    if fluid and explicit_numeral_mismatch(source, target):
        return "explicit numeral mismatch"
    return None


def wav_bytes(pcm):
    with io.BytesIO() as buf:
        with wave.open(buf, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(16000)
            f.writeframes(pcm)
        return buf.getvalue()


async def pooled_groq_fallback(client, pcm, source, target, hint=""):
    """Use the fixed loopback service with a reusable HTTP connection.

    If Whisper is unavailable, translate the rejected Soniox transcript
    instead of dropping the turn.
    """
    text = ""
    try:
        resp = await client.post(GROQ + "/v1/audio/transcriptions",
                                 files={"file": ("turn.wav", wav_bytes(pcm), "audio/wav")},
                                 data={"language": source, "response_format": "json"})
        text = resp.raise_for_status().json()["text"].strip()
    except Exception:
        text = ""
    if not text:
        text = (hint or "").strip()
    if not text:
        raise RuntimeError("Groq returned empty transcript")
    return text, await pooled_groq_translate(client, text, source, target)


async def pooled_groq_translate(client, text, source, target):
    resp = await client.post(GROQ + "/v1/chat/completions", json={"messages": [
        {"role": "system", "content": (
            f"Translate from {source} into {target}. "
            "Rioplatense voseo imperatives such as compartí, mandá or pasame "
            "are commands, not past tense.")},
        {"role": "user", "content": text}]})
    translated = resp.raise_for_status().json()["choices"][0]["message"]["content"].strip()
    if not translated:
        raise RuntimeError("Groq returned empty translation")
    return translated


async def groq_fallback(pcm, source, target, hint=""):
    async with httpx.AsyncClient(timeout=FALLBACK_TIMEOUT_S, trust_env=False, follow_redirects=False) as client:
        return await pooled_groq_fallback(client, pcm, source, target, hint)


class QualityGate:
    """Only forward complete, sufficiently confident endpoints. Once any
    speech event has been committed, whole-turn replay is permanently barred.
    Confidence is an estimate, not semantic verification.
    """

    def __init__(self, emit, threshold, translate_only=None, *, fluid=False):
        self.emit = emit
        self.threshold = threshold
        self.committed = False
        self.rejected = False
        self.reasons = []
        self.seen_partial = False
        self.speculated = False
        self.candidate = None
        self.rejected_source = ""
        self.translate_only = translate_only
        self.fluid = fluid
        self.source_parts = []
        self.source_reliable = True

    async def speculate(self, pcm, source, target, fallback):
        if self.speculated or self.committed or (self.seen_partial and not self.rejected):
            return
        self.speculated = True
        await self.emit({"kind": "speculation", "text": "Early Groq recovery started"})
        if not self.committed:
            async def recover():
                return await asyncio.wait_for(
                    fallback(pcm, source, target, self.rejected_source), FALLBACK_TIMEOUT_S)
            self.candidate = asyncio.create_task(recover())

    async def discard_candidate(self):
        if self.candidate is not None:
            task, self.candidate = self.candidate, None
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    async def event(self, event):
        kind = event["kind"]
        if kind == "partial":
            self.seen_partial = True
            await self.emit(event)
        if kind != "quality":
            return  # suppressed until final transcript + translation are paired
        source = event["source_text"]
        target = event["target_text"]
        confidence = event["confidence"]
        if source:
            self.source_parts.append(source)
        if not source or confidence is None or confidence < max(.85, self.threshold):
            self.source_reliable = False
        await self.emit({"kind": "quality", "confidence": confidence})
        reason = None
        if not source or not target:
            reason = "incomplete endpoint"
        elif confidence is None or confidence < self.threshold:
            reason = "low or missing confidence"
        else:
            reason = translation_problem(source, target, fluid=self.fluid)
        if reason:
            self.rejected = True
            self.reasons.append(reason)
            if source:
                self.rejected_source = (self.rejected_source + " " + source).strip()
        if self.rejected:
            # If earlier audio was committed, never replay the full turn.
            return
        await self.emit({"kind": "transcript", "text": source})
        await self.emit({"kind": "translation", "text": target})
        self.committed = True  # set before awaiting publication
        await self.discard_candidate()
        await self.emit({"kind": "speech", "text": target})

    async def finish(self, pcm, source, target, fallback):
        if self.committed:
            if self.rejected:
                await self.emit({"kind": "warning", "text": "Uncertain tail omitted; earlier audio already sent"})
            return
        if not self.reasons:
            self.reasons.append("no final translation")
        mt_only = (self.translate_only is not None and self.source_reliable
                   and self.source_parts and self.candidate is None)
        await self.emit({"kind": "fallback", "text": self.reasons[0],
                         **({"recovery": "translation" if mt_only else "audio"} if self.fluid else {})})
        try:
            if mt_only:
                text = " ".join(self.source_parts)
                translation = await asyncio.wait_for(
                    self.translate_only(text, source, target), FALLBACK_TIMEOUT_S)
            elif self.candidate is not None:
                candidate, self.candidate = self.candidate, None
                text, translation = await candidate
            else:
                text, translation = await asyncio.wait_for(
                    fallback(pcm, source, target, "" if self.fluid else self.rejected_source), FALLBACK_TIMEOUT_S)
            if not text.strip() or not translation.strip():
                raise RuntimeError("empty fallback")
            if self.fluid and translation_problem(text, translation, fluid=True):
                await self.emit({"kind": "transcript", "text": text})
                await self.emit({"kind": "warning", "text": "Recovered translation failed quality checks; speech omitted"})
                return
        except Exception:
            if mt_only:
                await self.emit({"kind": "transcript", "text": " ".join(self.source_parts)})
            await self.emit({"kind": "warning", "text": "Groq recovery failed; check local cloud gateway"})
            return
        await self.emit({"kind": "transcript", "text": text})
        await self.emit({"kind": "translation", "text": translation})
        self.committed = True
        await self.emit({"kind": "speech", "text": translation})


async def run_turn(key, source, target, factory, fallback, frames, audio, gate, disconnect_budget):
    sealed = False

    async def upload(socket):
        nonlocal sealed
        while True:
            frame = await frames.get()
            if frame is None:
                sealed = True
                await asyncio.wait_for(socket.send(""), 2)
                return
            await asyncio.wait_for(socket.send(frame), 2)

    try:
        async with factory(key, source, target) as socket:
            send = asyncio.create_task(upload(socket))
            receive = asyncio.create_task(receive_events(socket, gate.event, quality=True))
            try:
                done, _ = await asyncio.wait([send, receive], return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    task.result()
                if receive in done and send not in done:
                    raise RuntimeError("Soniox finished before local turn ended")
                await asyncio.wait_for(receive, 5)
            finally:
                for task in (send, receive):
                    task.cancel()
                await asyncio.gather(send, receive, return_exceptions=True)
    except (ProviderError, InvalidStatus):
        # Authentication, account quota and invalid provider configuration are
        # not transient audio errors. Never hide them behind paid failover.
        raise
    except (ConnectionClosed, OSError, TimeoutError, RuntimeError):
        if not gate.fluid:
            raise
        # Keep collecting the complete bounded turn after a provider disconnect.
        # If any speech was already released, never replay it; otherwise recovery
        # must transcribe the audio, not a possibly incomplete source transcript.
        if disconnect_budget[0] >= 2:
            raise RuntimeError("provider transport recovery budget exhausted") from None
        disconnect_budget[0] += 1
        gate.rejected = True
        gate.source_reliable = False
        gate.reasons.append("provider stream interrupted")
        while not sealed:
            sealed = await frames.get() is None
    # PCM is complete at this point. No audio is written to disk.
    await gate.finish(bytes(audio), source, target, fallback)


async def handle_guarded_client(reader, writer, key, factory, fallback,
                                *, min_confidence=.70, vad_threshold=.012, speculate_ms=0, hangover_ms=600, quiet_input=False, fluid_turns=False, translate_only=None):
    if fluid_turns and speculate_ms:
        raise ValueError("Fluid turns and speculative recovery are separate experiments")
    if not 300 <= hangover_ms <= 1200 or (speculate_ms and not 200 <= speculate_ms < hangover_ms):
        raise ValueError("Invalid local turn timing")
    if quiet_input and not fluid_turns:
        hangover_ms = max(hangover_ms, QUIET_HANGOVER_MS)
        if speculate_ms and speculate_ms >= hangover_ms:
            raise ValueError("Invalid local turn timing")
    async def emit(event):
        writer.write(json.dumps(event, ensure_ascii=False).encode() + b"\n")
        await asyncio.wait_for(writer.drain(), 2)

    incoming = asyncio.Queue(maxsize=MAX_BACKLOG_FRAMES)

    async def read_frames():
        while True:
            header = await asyncio.wait_for(reader.readexactly(4), 8)
            size, = struct.unpack("<I", header)
            if size > MAX_FRAME or size % 2:
                raise ValueError("invalid frame")
            if not size:
                await asyncio.wait_for(incoming.put(None), 2)
                return
            data = await asyncio.wait_for(reader.readexactly(size), 2)
            for i in range(0, size, FRAME_BYTES):
                await asyncio.wait_for(incoming.put(data[i:i + FRAME_BYTES]), 2)

    async def process(source, target):
        preroll = deque(maxlen=PREROLL_FRAMES)
        level = QuietInput(vad_threshold, quiet_input)
        task = turn_frames = audio = gate = None
        silence = voice = 0
        last_loud = turn_peak = 0.0
        idle_bytes = 0
        retired = deque()
        turn_id = 0
        disconnect_budget = [0]

        async def push(frame, *, amplify=True):
            if task.done():
                await task
                raise RuntimeError("turn ended unexpectedly")
            if amplify:
                frame = level.amplify(frame)
            audio.extend(frame)
            if len(audio) > MAX_TURN_BYTES:
                raise RuntimeError("guarded turn exceeded 25 seconds; use shorter pauses")
            await asyncio.wait_for(turn_frames.put(frame), 2)

        async def finish():
            if task is not None:
                if fluid_turns:
                    await emit({"kind": "turn_sealed", "turn_id": turn_id})
                await asyncio.wait_for(turn_frames.put(None), 2)
                if fluid_turns:
                    retired.append(task)
                else:
                    await task

        async def reap():
            while retired and retired[0].done():
                await retired.popleft()

        async def managed_turn(frames, captured, quality_gate, previous, output, current_id):
            async def produce():
                await run_turn(key, source, target, factory, fallback, frames, captured, quality_gate, disconnect_budget)
                if output is not None:
                    await output.put(None)

            async def publish():
                if previous is not None:
                    await asyncio.shield(previous)
                while (event := await output.get()) is not None:
                    await emit({**event, "turn_id": current_id})

            tasks = [asyncio.create_task(produce())]
            if output is not None:
                tasks.append(asyncio.create_task(publish()))
            try:
                await asyncio.gather(*tasks)
            finally:
                for pending in tasks:
                    pending.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                await quality_gate.discard_candidate()

        try:
            while True:
                frame = await incoming.get()
                if frame is None:
                    await finish()
                    if retired:
                        await asyncio.gather(*retired)
                    await emit({"kind": "finished"})
                    return
                if task is None:
                    await reap()
                    idle_bytes += len(frame)
                    if fluid_turns and idle_bytes >= 32000 * 2:
                        last_loud = 0.0
                    preroll.append(frame)
                    level.calibrate(preroll)
                    # Count speech across the preceding 200 ms, not only a
                    # contiguous vowel: brief consonants/pauses are expected.
                    voice = sum(len(f) for f in preroll if voiced(f, level.threshold))
                    if voice < MIN_VOICE_BYTES:
                        continue
                    # After ordinary-level speech, ignore room tone that would
                    # otherwise start a second quiet-adapted turn.
                    if last_loud >= .01 and max(rms(f) for f in preroll) < last_loud * .1:
                        continue
                    if fluid_turns and len(retired) >= 2:
                        await emit({"kind": "warning", "text": "Two turns still recovering; stream stopped to avoid stale audio"})
                        raise RuntimeError("turn backlog exceeded")
                    level.activate(preroll)
                    idle_bytes = 0
                    turn_peak = 0.0
                    turn_frames = asyncio.Queue(maxsize=MAX_BACKLOG_FRAMES)
                    audio = bytearray()
                    silence = 0
                    turn_id += 1
                    previous = retired[-1] if retired else None

                    output = asyncio.Queue(maxsize=96) if fluid_turns else None
                    if fluid_turns:
                        # Control events are intentionally not ordered behind a
                        # prior recovery: the client needs turn identity at onset.
                        await emit({"kind": "turn_start", "turn_id": turn_id})

                    async def buffer_emit(event, output=output):
                        if output is None:
                            await emit(event)
                            return
                        # Partial captions are disposable under backpressure;
                        # reserve space for transcript, translation and speech.
                        if event["kind"] == "partial" and output.qsize() >= 48:
                            return
                        await asyncio.wait_for(output.put(event), 20)

                    gate = QualityGate(buffer_emit, min_confidence,
                                       translate_only if fluid_turns else None, fluid=fluid_turns)
                    task = asyncio.create_task(managed_turn(turn_frames, audio, gate, previous, output, turn_id))
                    for first in preroll:
                        turn_peak = max(turn_peak, rms(first))
                        await push(first)
                    preroll.clear()
                    continue
                turn_peak = max(turn_peak, rms(frame))
                boosted = level.amplify(frame)
                await push(boosted, amplify=False)
                speech = voiced(boosted, level.speech_threshold())
                if speech:
                    # A resumed utterance makes the earlier audio snapshot stale.
                    await gate.discard_candidate()
                silence = 0 if speech else silence + len(frame)
                if speculate_ms and silence >= speculate_ms * 32 and not gate.speculated and not gate.committed:
                    await gate.speculate(bytes(audio), source, target, fallback)
                turn_hangover = (max(hangover_ms, QUIET_HANGOVER_MS)
                                 if fluid_turns and quiet_input and turn_peak < vad_threshold
                                 else hangover_ms)
                rollover = fluid_turns and (
                    len(audio) >= MAX_TURN_BYTES - FRAME_BYTES or
                    (len(audio) >= 22 * 32000 and silence >= 200 * 32))
                if silence >= turn_hangover * 32 or rollover:
                    if rollover and silence < turn_hangover * 32:
                        await emit({"kind": "warning", "text": "Long speech turn split at the safety limit", "turn_id": turn_id})
                    await finish()
                    last_loud = 0.0 if rollover else turn_peak
                    task = turn_frames = audio = gate = None
                    level.reset()
                    voice = silence = 0
        finally:
            unfinished = list(retired) + ([task] if task is not None else [])
            for pending in unfinished:
                pending.cancel()
            await asyncio.gather(*unfinished, return_exceptions=True)
            if gate is not None:
                await gate.discard_candidate()

    tasks = []
    try:
        hello = json.loads(await asyncio.wait_for(reader.readline(), 3))
        source, target = hello["source"], hello["target"]
        if (source, target) not in (("es", "en"), ("en", "es")):
            raise ValueError("unsupported languages")
        await emit({"kind": "ready", **({"turn_tracking": True} if fluid_turns else {})})
        tasks = [asyncio.create_task(read_frames()), asyncio.create_task(process(source, target))]
        await asyncio.gather(*tasks)
    except (asyncio.IncompleteReadError, ConnectionError):
        pass
    except Exception as exc:
        detail = str(exc) if isinstance(exc, ProviderError) else f"Guarded stream failed ({type(exc).__name__})"
        try:
            await emit({"kind": "error", "text": detail})
        except Exception:
            pass
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        writer.close()
        try:
            await writer.wait_closed()
        except ConnectionError:
            pass
