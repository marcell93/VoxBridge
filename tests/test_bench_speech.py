"""Performance harness tests. All service traffic stays in MockTransport."""
import copy
import io
import json
import sys
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_speech as bench


def wav(size=16000):
    output = io.BytesIO()
    with wave.open(output, "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", ""))
        f.writeframes(b"\x01\x02" * size)
    return output.getvalue()


class BenchTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.csv = self.folder / "es.csv"
        self.csv.write_text("wav,text\n01.wav,No hay 50 usuarios\n", encoding="utf-8")
        self.file = self.folder / "01.wav"
        self.file.write_bytes(wav())
        self.clips, self.digest = bench.read_corpus(self.csv, self.folder)
        self.health = {"model": r"C:\personal\small", "save_clips": False, "context_max": 0}
        self.text = "No hay 50 usuarios"
        self.calls = []
        self.client = httpx.Client(transport=httpx.MockTransport(self.handle))
        self.addCleanup(self.client.close)

    def handle(self, req):
        self.assertEqual(req.url.host, "127.0.0.1")
        if req.url.path == "/health":
            return httpx.Response(200, json={
                8080: self.health, 8082: {"engine": "opus-mt"},
                8081: {"model": "/private/voice.onnx", "sample_rate": 22050},
            }[req.url.port])
        self.calls.append(req.url.port)
        if req.url.port == 8080:
            self.assertIn(self.clips[0].audio, req.content)
            return httpx.Response(200, json={"text": self.text})
        if req.url.port == 8082:
            self.assertEqual(json.loads(req.content)["messages"][-1]["content"], self.text)
            return httpx.Response(200, json={"choices": [{"message": {"content": "test phrase"}}]})
        self.assertEqual(json.loads(req.content)["text"], "test phrase")
        return httpx.Response(200, content=wav(500))

    def measure(self, full=False):
        return bench.run(self.client, self.clips, self.digest, full=full, repeats=2)

    def test_full_chain_excludes_warmup_and_reports_no_private_paths_or_text(self):
        with patch.object(bench, "time") as clock:
            clock.perf_counter.side_effect = range(12)
            result = self.measure(full=True)
        self.assertEqual(self.calls, [8080, 8082, 8081] * 3)
        self.assertEqual(result["quality"]["edits"], 0)
        self.assertEqual(result["stt_rtf"], 1)
        self.assertEqual(result["timings"]["total"], {"n": 2, "p50_ms": 3000, "p95_ms": 3000})
        self.assertEqual(result["whisper"]["model"], "small")
        for secret in ["personal", "private", "usuarios", "test phrase"]:
            self.assertNotIn(secret, json.dumps(result))

    def test_edits_and_critical_changes(self):
        self.assertEqual(bench.words("¿QUE\u0301 día?"), ["qué", "día"])
        self.assertEqual(bench.edits(["a", "b"], ["b", "c"]), 2)
        self.assertEqual(bench.edits(["a", "b"], []), 2)
        self.assertEqual(bench.edits([], ["b"]), 1)
        self.text = "Hay 15 usuarios."
        result = self.measure()
        self.assertEqual(self.calls, [8080] * 3)
        self.assertEqual(result["quality"]["wer_pct"], 50)
        self.assertEqual(result["quality"]["critical_mismatches"], 2)

    def test_empty_transcript_is_not_a_fast_full_run(self):
        with patch.object(bench, "replay", side_effect=[
            ("ok", "ok", dict(stt=1, mt=1, tts=1, total=3)),
            ("", "", dict(stt=1)),
            (self.text, "ok", dict(stt=2, mt=2, tts=2, total=6)),
        ]):
            result = self.measure(full=True)
        self.assertEqual(result["quality"]["empty"], 1)
        self.assertEqual(result["quality"]["wer_pct"], 50)
        self.assertEqual(result["timings"]["total"]["n"], 1)
        self.assertEqual(result["timings"]["total"]["p50_ms"], 6)
        self.text = ""
        with self.assertRaisesRegex(ValueError, "warm-up"):
            self.measure(full=True)

    def test_refuses_unsafe_service_settings_before_post(self):
        for key in ("context_max", "save_clips"):
            self.health[key] = True
            with self.assertRaises(ValueError):
                self.measure()
            self.health[key] = False
        self.assertFalse(self.calls)

    def test_fingerprint_and_pcm_validation(self):
        self.file.write_bytes(wav(8000))
        _, changed = bench.read_corpus(self.csv, self.folder)
        self.assertNotEqual(changed, self.digest)
        self.csv.write_text("wav,text\n01.wav,No\n", encoding="utf-8")
        _, relabeled = bench.read_corpus(self.csv, self.folder)
        self.assertNotEqual(changed, relabeled)
        for raw in [wav()[:-2], wav(0)]:
            with self.assertRaises(ValueError):
                bench.duration_ms(raw)

    def test_tail_latency_and_regression_threshold(self):
        self.assertEqual(bench.stats(list(range(1, 101)))["p95_ms"], 95)
        old = self.measure()
        old["timings"]["stt"].update(p50_ms=100, p95_ms=200)
        new = copy.deepcopy(old)
        new["timings"]["stt"]["p95_ms"] = 220
        self.assertEqual(bench.regressions(old, new, 10), [])
        new["timings"]["stt"]["p95_ms"] = 221
        self.assertEqual(bench.regressions(old, new, 10), ["stt.p95_ms"])
        for key in ("corpus_sha256", "mode", "repeats", "platform", "schema"):
            with self.assertRaisesRegex(ValueError, key):
                bench.regressions(old, dict(new, **{key: "different"}), 10)

    def test_cli_fails_on_accuracy_regression_even_when_faster(self):
        old = self.measure()
        old["timings"]["stt"].update(p50_ms=10000, p95_ms=10000)
        baseline, out = self.folder / "old.json", self.folder / "candidate.json"
        baseline.write_text(json.dumps(old), encoding="utf-8")
        self.text = "Hay 50 usuarios"
        fresh = httpx.Client(transport=httpx.MockTransport(self.handle))
        with patch.object(bench.httpx, "Client", return_value=fresh), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            code = bench.main(["--manifest", str(self.csv), "--audio-dir", str(self.folder),
                               "--repeats", "2", "--baseline", str(baseline), "--out", str(out)])
        self.assertEqual(code, 1)
        self.assertTrue(out.exists())
        self.assertEqual(old, json.loads(baseline.read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
