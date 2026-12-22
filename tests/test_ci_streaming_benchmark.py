import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bench_speech import Clip
from ci_streaming_benchmark import summarize


class SummaryTests(unittest.TestCase):
    def test_missing_audio_is_a_failure_not_zero_latency_or_success(self):
        clips = [Clip(b"", 500, ["hola"]), Clip(b"", 500, ["no"])]
        complete = dict(text="hola", translation="hello", spoken="hello",
                        missing=[], first_audio_ms=1000, audio_after_clip_ms=500,
                        first_stable_text_ms=900, audio_before_clip_end=False,
                        audio_before_finish=True)
        failed = dict(text="", translation="", spoken="", missing=["transcript", "translation", "tts"],
                      first_audio_ms=None, audio_after_clip_ms=None, first_stable_text_ms=None,
                      audio_before_clip_end=False, audio_before_finish=False)
        result = summarize(clips, [complete, failed])
        self.assertEqual(result["complete"], 1)
        self.assertEqual(result["missing_audio"], 1)
        self.assertEqual(result["wer_pct"], 50)
        self.assertEqual(result["critical_mismatches"], 1)
        self.assertEqual(result["spoken_matches_translation"], 1)
        self.assertEqual(result["first_audio_after_clip_ms"]["n"], 1)
        self.assertEqual(result["first_audio_after_clip_ms"]["p50_ms"], 500)
        all_failed = summarize([clips[1]], [failed])
        self.assertIsNone(all_failed["first_audio_after_clip_ms"])
        with self.assertRaises(ValueError):
            summarize(clips, [complete])
