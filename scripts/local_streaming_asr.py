#!/usr/bin/env python3
"""CPU-only ASR lab, with incremental frames and matched prior Soniox corpus.

No recognition SDK is imported by core VoxBridge. Model downloads occur once at
initialization, before measuring. Only public benchmark recordings are read by CI.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import time
import wave

import bench_speech as bench
from paired_corpus import select

RATE = 16000
CHUNK_MS = 100
TAIL_MS = 600
MODES = ("moonshine-tiny", "moonshine-small", "vosk-small", "zipformer-en", "tinyasr")


@dataclass
class Update:
    partial: str = ""
    final: str = ""


class Moonshine:
    def __init__(self, language, size, path=None, keyterms=(), *, update_interval=0.2):
        from moonshine_voice import ModelArch, Transcriber, get_model_for_language

        requested = ModelArch.TINY_STREAMING if size == "tiny" else ModelArch.SMALL_STREAMING
        if path:
            arch = requested
        else:
            path, arch = get_model_for_language(language, requested)
        if arch != requested:
            raise ValueError("Requested streaming model architecture not available")
        if update_interval not in (.05,.1,.2,.3):
            raise ValueError("Unsupported research streaming update interval")
        self.update_interval = update_interval
        self.transcriber = Transcriber(model_path=path, model_arch=arch, update_interval=update_interval,
                                      options={"identify_speakers": "false"})
        if keyterms:
            self.transcriber.set_keyterms(list(keyterms))
        self.identity = {"architecture": str(arch), "files": tree_hash(Path(path))}

    @contextmanager
    def session(self):
        stream = self.transcriber.create_stream(update_interval=self.update_interval)
        pending = []
        errors = []

        # Listener receives real native streaming updates, not a batch transcript.
        from moonshine_voice import Error, LineCompleted, LineStarted, LineTextChanged
        def listener(event):
            if isinstance(event, Error):
                errors.append("native-stream-error")
            elif isinstance(event, LineCompleted):
                pending.append(Update(final=event.line.text))
            elif isinstance(event, (LineStarted, LineTextChanged)):
                pending.append(Update(partial=event.line.text))
        stream.add_listener(listener)

        class Session:
            @staticmethod
            def drain():
                if errors:
                    raise RuntimeError(errors[0])
                updates = pending[:]
                pending.clear()
                return updates

            def push(self, pcm):
                stream.add_audio(to_float(pcm), RATE)
                return self.drain()

            def finish(self):
                transcript = stream.stop()
                if transcript is None:
                    raise RuntimeError("Moonshine did not return a final transcript")
                updates = self.drain()
                # Full session transcript is authoritative; event text describes
                # timing only. No double counting repeated partials/finals.
                return updates, " ".join(line.text for line in transcript.lines).strip()

        try:
            stream.start()
            yield Session()
        finally:
            stream.close()

    def close(self):
        self.transcriber.close()


class Vosk:
    def __init__(self, language, path):
        import vosk
        if path is None:
            raise ValueError("--model-dir required for Vosk")
        vosk.SetLogLevel(-1)
        self.library = vosk
        self.model = vosk.Model(str(path))
        self.identity = {"files": tree_hash(Path(path))}

    @contextmanager
    def session(self):
        decoder = self.library.KaldiRecognizer(self.model, RATE)
        finals = []

        class Session:
            def push(self, pcm):
                if decoder.AcceptWaveform(pcm):
                    text = json.loads(decoder.Result()).get("text", "")
                    if text:
                        finals.append(text)
                        return [Update(final=text)]
                    return []
                text = json.loads(decoder.PartialResult()).get("partial", "")
                return [Update(partial=text)] if text else []

            def finish(self):
                text = json.loads(decoder.FinalResult()).get("text", "")
                if text:
                    finals.append(text)
                return [Update(final=text)] if text else [], " ".join(finals)
        yield Session()

    def close(self):
        pass


class Zipformer:
    def __init__(self, path, threads):
        import sherpa_onnx
        if path is None:
            raise ValueError("--model-dir required for Zipformer")
        path = Path(path)
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(path / "tokens.txt"),
            encoder=str(path / "encoder-epoch-99-avg-1.int8.onnx"),
            decoder=str(path / "decoder-epoch-99-avg-1.onnx"),
            joiner=str(path / "joiner-epoch-99-avg-1.int8.onnx"),
            num_threads=threads, sample_rate=RATE, feature_dim=80,
            decoding_method="greedy_search", enable_endpoint_detection=True,
            rule2_min_trailing_silence=0.6, provider="cpu")
        self.identity = {"files": tree_hash(path)}

    @contextmanager
    def session(self):
        rec = self.recognizer
        stream = rec.create_stream()
        finals = []

        def decode():
            while rec.is_ready(stream):
                rec.decode_stream(stream)
            return rec.get_result(stream).strip()

        class Session:
            def push(self, pcm):
                stream.accept_waveform(RATE, to_float(pcm))
                text = decode()
                if rec.is_endpoint(stream):
                    rec.reset(stream)
                    if text:
                        finals.append(text)
                        return [Update(final=text)]
                    return []
                return [Update(partial=text)] if text else []

            def finish(self):
                stream.input_finished()
                text = decode()
                if text:
                    finals.append(text)
                return [Update(final=text)] if text else [], " ".join(finals)
        yield Session()

    def close(self):
        pass


class TinyAsr:
    """Optional benchmark-only GPL engine; not a VoxBridge runtime dependency."""
    def __init__(self, language, threads):
        from tinyasr import Model
        self.language = language
        self.model = Model("en-es-it-pt", threads=threads)
        self.identity = {"model_id": "en-es-it-pt", "package": "tinyasr==0.2.0"}

    @contextmanager
    def session(self):
        from tinyasr import Commit, Partial
        finals = []
        def convert(events):
            updates = []
            for event in events:
                if isinstance(event, Commit):
                    text = " ".join(word.text for word in event.words)
                    if text:
                        finals.append(text)
                        updates.append(Update(final=text))
                elif isinstance(event, Partial):
                    text = " ".join(word.text for word in event.open + event.tail)
                    if text:
                        updates.append(Update(partial=text))
            return updates

        with self.model.stream(language=self.language) as stream:
            class Session:
                def push(self, pcm):
                    return convert(stream.push(pcm))

                def finish(self):
                    updates = convert(stream.finish())
                    return updates, " ".join(finals)
            yield Session()

    def close(self):
        pass


def to_float(pcm):
    import numpy as np
    return (np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768).tolist()


def tree_hash(path):
    """Report exact bytes of loaded model files, never copy model weights to PR."""
    if not path.is_dir():
        raise ValueError("Model directory missing")
    hashes = {}
    for file in sorted(p for p in path.rglob("*") if p.is_file() and p.suffix != ".lock"):
        digest = hashlib.sha256()
        with file.open("rb") as f:
            for chunk in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(chunk)
        hashes[file.relative_to(path).as_posix()] = digest.hexdigest()
    if not hashes:
        raise ValueError("Empty model directory")
    return hashes


def load_engine(mode, language, threads, path=None, keyterms=(), *, update_interval=.2):
    if mode.startswith("moonshine-"):
        return Moonshine(language, mode.split("-")[1], path, keyterms, update_interval=update_interval)
    if keyterms:
        raise ValueError("Keyterms are only supported for Moonshine in this lab")
    if update_interval != .2:
        raise ValueError("Update cadence is only configurable for Moonshine")
    if mode == "vosk-small":
        return Vosk(language, path)
    if mode == "zipformer-en" and language == "en":
        return Zipformer(path, threads)
    if mode == "tinyasr":
        return TinyAsr(language, threads)
    raise ValueError("Unsupported model/language combination")


def load_pcm(folder, row):
    clip_id = row["id"]
    if Path(clip_id).name != clip_id:
        raise ValueError("Invalid clip id")
    data = (folder / "audio" / (clip_id + ".wav")).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["sha256"]:
        raise ValueError("Corpus checksum mismatch")
    with wave.open(io.BytesIO(data), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
            raise ValueError("Expected PCM16 mono 16kHz")
        samples = wav.readframes(wav.getnframes())
    if not samples or len(samples) % 2 or abs(len(samples) / 32 - row["duration_ms"]) > 1:
        raise ValueError("Corpus duration mismatch")
    return samples


def replay(engine, pcm, *, paced=False, chunk_ms=CHUNK_MS, clock=time.perf_counter, sleep=time.sleep):
    """Measure compute and capture-clock availability without feeding future audio.

    Unpaced mode simulates arrival at frame boundaries using measured wall time.
    Paced mode actually waits for the capture clock. Both include the fixed
    600 ms post-clip silence; neither is speaker-to-speaker call latency.
    """
    if type(chunk_ms) is not int or not 20 <= chunk_ms <= 500:
        raise ValueError("Invalid replay chunk duration")
    if not pcm or len(pcm) % 2:
        raise ValueError("Invalid PCM replay")
    duration = len(pcm) / 32
    audio = pcm + bytes(TAIL_MS * 32)
    start = clock()
    virtual = compute = 0.
    first_partial = first_final = None
    finals = 0
    previous_partial = ""
    corrections = 0

    def collect(updates, at):
        nonlocal first_partial, first_final, finals, corrections, previous_partial
        for update in updates:
            if update.partial.strip():
                if first_partial is None:
                    first_partial = at
                if previous_partial and not update.partial.startswith(previous_partial):
                    corrections += 1
                previous_partial = update.partial
            if update.final.strip():
                if first_final is None:
                    first_final = at
                finals += 1
                previous_partial = ""

    def timed(fn, arrival):
        nonlocal virtual, compute
        if paced:
            sleep(max(0., start + arrival / 1000 - clock()))
        before = clock()
        value = fn()
        spent = (clock() - before) * 1000
        compute += spent
        virtual = (clock() - start) * 1000 if paced else max(virtual, arrival) + spent
        return value

    with engine.session() as session:
        for offset in range(0, len(audio), chunk_ms * 32):
            frame = audio[offset:offset + chunk_ms * 32]
            arrival = (offset + len(frame)) / 32
            collect(timed(lambda: session.push(frame), arrival), virtual)
        updates, text = timed(session.finish, len(audio) / 32)
        collect(updates, virtual)
    return {"text": text, "compute_ms": compute, "rtf": compute / duration,
            "first_partial_after_clip_ms": None if first_partial is None else first_partial - duration,
            "first_final_after_clip_ms": None if first_final is None else first_final - duration,
            "all_text_after_clip_ms": virtual - duration, "final_events": finals,
            "partial_revisions": corrections, "paced": paced}


def summarize(rows):
    refs = [bench.words(row["sample"]["text"]) for row in rows]
    hypotheses = [bench.words(row.get("text", "")) for row in rows]
    def stats(field):
        values = [row[field] for row in rows if row.get(field) is not None]
        return bench.stats(values) if values else None
    errors = sum(bench.edits(ref, hyp) for ref, hyp in zip(refs, hypotheses))
    words = sum(map(len, refs))
    source = rows[0]["sample"]["source"] if rows else None
    neg = {"es": {"no", "nunca", "sin", "tampoco", "jamás", "ni"},
           "en": {"no", "not", "never", "without", "neither", "nor", "t"}}
    def critical(tokens):
        return [t for t in tokens if t.isdecimal() or t in neg.get(source, set())]
    return {"n": len(rows), "nonempty": sum(bool(hyp) for hyp in hypotheses),
            "errors": sum("error" in row for row in rows),
            "wer_pct": round(100 * errors / words, 2) if words else None,
            "word_edits": errors, "reference_words": words,
            "critical_lexical_mismatches": sum(critical(ref) != critical(hyp) for ref, hyp in zip(refs, hypotheses)),
            "compute_ms": stats("compute_ms"),
            "rtf_p50": stats("rtf")["p50_ms"] if stats("rtf") else None,
            "rtf_p95": stats("rtf")["p95_ms"] if stats("rtf") else None,
            "first_partial_after_clip_ms": stats("first_partial_after_clip_ms"),
            "first_final_after_clip_ms": stats("first_final_after_clip_ms"),
            "all_text_after_clip_ms": stats("all_text_after_clip_ms"),
            "final_within_700ms": sum(bool(bench.words(row.get("text", ""))) and
                                     row.get("first_final_after_clip_ms") is not None and
                                     row["first_final_after_clip_ms"] <= 700 for row in rows)}


def run(args):
    folder = args.corpus.resolve()
    rows = [r for r in select(json.loads((folder / "manifest.json").read_text(encoding="utf-8")),
                              fluid_pair=True) if r["source"] == args.language]
    # Check ALL waveforms before model initialization.
    clips = [(r, load_pcm(folder, r)) for r in rows]
    if args.limit:
        clips = clips[:args.limit]
    if args.paced:
        clips = clips[:10]
    if args.threads < 1:
        raise ValueError("threads must be positive")
    if hasattr(os, "sched_getaffinity"):
        available = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, available[:args.threads])
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["OPENBLAS_NUM_THREADS"] = str(args.threads)
    os.environ["MKL_NUM_THREADS"] = str(args.threads)

    start = time.perf_counter()
    terms = tuple(line.strip() for line in args.keyterms.read_text(encoding="utf-8").splitlines()
                  if line.strip()) if args.keyterms else ()
    if len(terms) > 200:
        raise ValueError("At most 200 fixed domain terms; no per-clip reference hints")
    chunk_ms = getattr(args, "chunk_ms", CHUNK_MS)
    update_ms = getattr(args, "update_ms", 200)
    engine = load_engine(args.model, args.language, args.threads, args.model_dir, terms, update_interval=update_ms/1000)
    load_ms = (time.perf_counter() - start) * 1000
    records = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {"model": args.model, "language": args.language,
              "identity": engine.identity, "load_ms_including_download_and_hash": load_ms,
              "machine": platform.platform(), "cpu": platform.processor(),
              "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
              "threads_requested": args.threads, "paced": args.paced,
              "chunk_ms": chunk_ms, "update_ms": update_ms, "tail_ms": TAIL_MS, "keyterms_count": len(terms),
              "keyterms_sha256": hashlib.sha256("\n".join(terms).encode()).hexdigest() if terms else None,
              "rows": records}
    try:
        # A warmup outside the sample score; use silence instead of eval speech.
        replay(engine, bytes(RATE * 2 // 2), chunk_ms=chunk_ms)
        for sample, pcm in clips:
            try:
                result = replay(engine, pcm, paced=args.paced, chunk_ms=chunk_ms)
            except Exception as exc:
                result = {"text": "", "error": type(exc).__name__}
            record = {"sample": sample, **result}
            records.append(record)
            report["summary"] = {"all": summarize(records), **{
                origin: summarize([r for r in records if r["sample"]["origin"] == origin])
                for origin in ("FLEURS", "synthetic")}}
            args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            print(f"{sample['id']} {args.model} final={record.get('first_final_after_clip_ms')} "
                  f"rtf={record.get('rtf')} error={record.get('error', '')}", flush=True)
        print(json.dumps(report["summary"], indent=2), flush=True)
        if any("error" in r for r in records):
            raise RuntimeError("One or more ASR clip failures; partial artifact retained")
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", choices=MODES, required=True)
    parser.add_argument("--language", choices=("es", "en"), required=True)
    parser.add_argument("--model-dir", type=Path, help="Use pinned local model files instead of download")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--keyterms", type=Path, help="Fixed independent domain list, one term per line (Moonshine only)")
    parser.add_argument("--chunk-ms", type=int, choices=(50,100,200), default=100,
                        help="Research capture cadence; default unchanged")
    parser.add_argument("--update-ms", type=int, choices=(50,100,200,300), default=200,
                        help="Research Moonshine update cadence; default unchanged")
    parser.add_argument("--paced", action="store_true", help="Real-time replay of 10 clips per language")
    parser.add_argument("--limit", type=int, choices=range(1, 101), help="Explicit smoke-only limit")
    run(parser.parse_args())
