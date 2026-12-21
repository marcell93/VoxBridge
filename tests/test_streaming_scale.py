import sys
from pathlib import Path
import unittest
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ci_streaming_scale import plan, metrics, empty_result, critical


class ScaleTests(unittest.TestCase):
    def test_200_balanced_unique_rows_and_40_paired(self):
        rows = plan()
        self.assertEqual(len(rows), 200)
        self.assertEqual(len({(r["source"], r["text"]) for r in rows}), 200)
        self.assertEqual(Counter((r["shard"], r["source"]) for r in rows),
                         {(i, lang): 25 for i in range(4) for lang in ("es", "en")})
        self.assertEqual(sum(r["paired"] for r in rows), 40)

    def test_missing_audio_included_in_wer_and_completion(self):
        row = {"sample": plan()[0], "result": empty_result(TimeoutError())}
        report = metrics([row])
        self.assertEqual(report["complete"], 0)
        self.assertEqual(report["wer_pct"], 100)
        self.assertIsNone(report["first_audio_after_clip_ms"])

    def test_bilingual_negation(self):
        self.assertEqual(critical(["not", "available", "5"], "en"), ["not", "5"])
        self.assertEqual(critical(["no", "disponible", "5"], "es"), ["no", "5"])
