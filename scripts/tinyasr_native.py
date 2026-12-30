"""Benchmark-only binding to the official TinyASR v10 C API.

No model download, network inference, or production dependency. A caller
supplies the compiled shared library and verified, decompressed model files.
"""
from __future__ import annotations

from contextlib import contextmanager
import ctypes as C
import json
import os
from pathlib import Path
import time

import numpy as np
from local_streaming_asr import Update, tree_hash

API_VERSION = 10
SOURCE_COMMIT = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
MODEL_SHA256 = {
    "en-es-it-pt.tzf.gz": "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20",
    "silero_vad.onnx.gz": "4f4fd094f7d05a852d037c5c190c91fd2c0b87047f4f788da63ad7322e7fbc13",
}
CLOCK = C.CFUNCTYPE(C.c_double)


def word_text(words):
    if not isinstance(words, list):
        raise ValueError("Unexpected TinyASR words")
    result = ""
    for word in words:
        if not isinstance(word, dict) or not isinstance(word.get("text"), str):
            raise ValueError("Unexpected TinyASR word")
        result += ("" if not result or word.get("join", False) else " ") + word["text"]
    return result


class EventState:
    """Translate native events; committed words are authoritative at finish."""
    def __init__(self):
        self.committed = []
        self.eou_events = 0

    def consume(self, raw):
        if raw is None:
            raise RuntimeError("Missing TinyASR event array")
        events = json.loads(raw)
        if not isinstance(events, list):
            raise ValueError("Unexpected TinyASR event array")
        updates = []
        for event in events:
            kind = event["type"]
            if kind == "commit":
                text = word_text(event["words"])
                if text.strip():
                    self.committed.extend(event["words"])
                    updates.append(Update(final=text))
            elif kind == "partial":
                text = word_text(event["open"] + event["tail"])
                if text.strip():
                    updates.append(Update(partial=text))
            elif kind == "replace":
                # No paragraph model is loaded in this benchmark. A replacement
                # is not a new final event and must never double-count words.
                self.committed = list(event["words"])
                word_text(self.committed)
            elif kind == "eou":
                self.eou_events += 1
            else:
                raise ValueError("Unsupported TinyASR native event")
        return updates

    @property
    def text(self):
        return word_text(self.committed).strip()


class TinyAsrNative:
    def __init__(self, library, model_dir, language, threads=2, beam=4):
        if language not in ("es", "en") or type(threads) is not int or threads < 1 or beam not in (1, 4):
            raise ValueError("Unsupported TinyASR research recipe")
        self.language, self.beam = language, beam
        self.lib = C.CDLL(os.fspath(library))
        self.model = None
        self.active = False
        self.clock = CLOCK(time.perf_counter)
        p, s, u, n = C.c_void_p, C.c_char_p, C.c_uint32, C.c_size_t
        types = {
            "version": (u, []),
            "load_file": (p, [s, s, p, n]),
            "free": (None, [p]),
            "lang_count": (u, [p]),
            "lang": (s, [p, u]),
            "chunk_ms": (u, [p]),
            "set_threads": (None, [p, u]),
            "session_new": (p, [p, s, CLOCK, u, C.c_int, p, n]),
            "session_push": (s, [p, C.POINTER(C.c_float), n]),
            "session_finish": (s, [p]),
            "session_free": (None, [p]),
        }
        for name, (restype, argtypes) in types.items():
            fn = getattr(self.lib, "tinyasr_" + name)
            fn.argtypes, fn.restype = argtypes, restype
            setattr(self, "_" + name, fn)
        if self._version() != API_VERSION:
            raise RuntimeError("Unexpected TinyASR API version")
        directory = Path(model_dir)
        asr, vad = directory / "en-es-it-pt.tzf", directory / "silero_vad.onnx"
        err = C.create_string_buffer(512)
        self.model = self._load_file(os.fsencode(asr), os.fsencode(vad), err, len(err))
        if not self.model:
            raise RuntimeError("TinyASR model load failed")
        try:
            languages = [self._lang(self.model, i).decode("utf-8") for i in range(self._lang_count(self.model))]
            if not {"en", "es"} <= set(languages) or self._chunk_ms(self.model) <= 0:
                raise RuntimeError("TinyASR model lacks required languages or streaming chunk")
            self._set_threads(self.model, threads)
            self.identity = {"files": tree_hash(directory), "api": API_VERSION,
                             "source_commit": SOURCE_COMMIT, "beam": beam,
                             "native_chunk_ms": self._chunk_ms(self.model)}
        except BaseException:
            self.close()
            raise

    @contextmanager
    def session(self):
        if self.active or not self.model:
            raise RuntimeError("TinyASR session lifecycle violation")
        err = C.create_string_buffer(512)
        handle = self._session_new(self.model, self.language.encode(), self.clock, self.beam, 0, err, len(err))
        if not handle:
            raise RuntimeError("TinyASR session creation failed")
        self.active = True
        state = EventState()
        owner = self

        class Session:
            done = False

            def push(self, pcm):
                if self.done or not pcm or len(pcm) % 2:
                    raise ValueError("Invalid TinyASR PCM/session")
                floats = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / np.float32(32768)
                raw = owner._session_push(handle, floats.ctypes.data_as(C.POINTER(C.c_float)), len(floats))
                return state.consume(raw)

            def finish(self):
                if self.done:
                    raise RuntimeError("TinyASR session already finished")
                self.done = True
                updates = state.consume(owner._session_finish(handle))
                return updates, state.text

        try:
            yield Session()
        finally:
            self._session_free(handle)
            self.active = False

    def close(self):
        if self.active:
            raise RuntimeError("Cannot free TinyASR with an active session")
        if self.model:
            self._free(self.model)
            self.model = None
