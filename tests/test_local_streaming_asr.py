import hashlib
import io
from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from local_streaming_asr import Update, load_pcm, replay, summarize
from paired_corpus import select


def corpus():
    rows = []
    for language in ("es", "en"):
        for origin, condition, count in (("FLEURS", "original", 400),
                                         ("synthetic", "clean", 60),
                                         ("synthetic", "quiet", 20),
                                         ("synthetic", "noise-15db", 20)):
            for i in range(count):
                cid = f"{language}-{origin}-{condition}-{i}"
                rows.append({"id": cid, "sha256": cid, "source": language,
                             "origin": origin, "condition": condition, "duration_ms": 5000})
    return rows


class Clock:
    def __init__(self):
        self.t = 0

    def now(self):
        return self.t

    def sleep(self, seconds):
        self.t += seconds


class Engine:
    def __init__(self, clock):
        self.clock = clock
        self.frames = []

    @contextmanager
    def session(self):
        yield self

    def push(self, pcm):
        self.frames.append(pcm)
        self.clock.sleep(.01)
        if len(self.frames) == 1:
            return [Update(partial="hola")]
        if len(self.frames) == 3:
            return [Update(final="hola mundo")]
        return []

    def finish(self):
        self.clock.sleep(.02)
        return [], "hola mundo"


class LocalReplayTests(unittest.TestCase):
    def test_matched_200_selection_is_deterministic(self):
        rows = select(corpus(), fluid_pair=True)
        self.assertEqual(rows, select(list(reversed(corpus())), fluid_pair=True))
        self.assertEqual(len(rows), 200)
        for lang in ("es", "en"):
            group = [r for r in rows if r["source"] == lang]
            self.assertEqual(len(group), 100)
            self.assertEqual(sum(r["origin"] == "FLEURS" for r in group), 50)

    def test_capture_clock_no_future_audio_and_paced_equals_simulation(self):
        for paced in (False, True):
            clock = Clock()
            engine = Engine(clock)
            row = replay(engine, b"\x01\0" * 3200, paced=paced,
                         clock=clock.now, sleep=clock.sleep)
            self.assertEqual(len(engine.frames), 8)
            self.assertEqual(row["text"], "hola mundo")
            self.assertAlmostEqual(row["first_partial_after_clip_ms"], -90)
            self.assertAlmostEqual(row["first_final_after_clip_ms"], 110)
            self.assertAlmostEqual(row["all_text_after_clip_ms"], 630)
            self.assertAlmostEqual(row["compute_ms"], 100)
            self.assertAlmostEqual(row["rtf"], .5)
            self.assertEqual(row["final_events"], 1)

    def test_failures_remain_in_wer_denominator(self):
        sample = {"text": "no tengo diez", "source": "es"}
        rows = [{"sample": sample, "text": "no tengo diez", "first_final_after_clip_ms": 100},
                {"sample": sample, "text": "", "error": "RuntimeError"}]
        result = summarize(rows)
        self.assertEqual(result["wer_pct"], 50)
        self.assertEqual(result["errors"], 1)
        self.assertEqual(result["nonempty"], 1)
        self.assertEqual(result["final_within_700ms"], 1)

    def test_checksum_and_pcm_contract(self):
        raw = io.BytesIO()
        with wave.open(raw, "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(bytes(640))
        data = raw.getvalue()
        row = {"id": "clip", "sha256": hashlib.sha256(data).hexdigest(), "duration_ms": 20}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "audio").mkdir()
            file = folder / "audio/clip.wav"
            file.write_bytes(data)
            self.assertEqual(load_pcm(folder, row), bytes(640))
            file.write_bytes(data + b"invalid")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_pcm(folder, row)


if __name__ == "__main__":
    unittest.main()
