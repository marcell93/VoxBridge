import sys
from pathlib import Path
import unittest
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ci_streaming_scale import plan, metrics, empty_result, critical
from streaming_diagnostics import numeric_signature, char_ngram_f1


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

    def test_stratified_paired_examples_cover_conditions(self):
        paired = [r for r in plan() if r["paired"]]
        self.assertEqual(Counter(r["condition"] for r in paired),
                         {"clean": 24, "quiet": 8, "noise-15db": 8})
        self.assertEqual(Counter(r["shard"] for r in paired), {i: 10 for i in range(4)})

    def test_integer_normalization_distinguishes_critical_numbers(self):
        self.assertEqual(numeric_signature("ciento veinte, cuarenta y dos, quince", "es"),
                         numeric_signature("120, 42, 15", "es"))
        self.assertEqual(numeric_signature("one hundred and twenty, forty-two, fifteen", "en"),
                         numeric_signature("120, 42, 15", "en"))
        self.assertNotEqual(numeric_signature("fifty", "en"), numeric_signature("fifteen", "en"))
        self.assertEqual(numeric_signature("seven eight nine", "en"), ["#7", "#8", "#9"])
        self.assertEqual(char_ngram_f1("Hola mundo", "hola mundo"), 1)
        self.assertEqual(char_ngram_f1("Hola mundo", ""), 0)
