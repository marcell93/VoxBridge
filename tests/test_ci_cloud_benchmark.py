"""Offline checks of the paid CI runner. No secret or API request is used."""
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr, contextmanager
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_speech as bench
import ci_cloud_benchmark as ci


def report(cloud=False):
    return {"schema": 1, "corpus_sha256": "same", "mode": "full", "repeats": 2,
            "platform": ["Linux", "x86_64"], "clips": 12,
            "quality": {"edits": 0, "empty": 0, "critical_mismatches": 0, "wer_pct": 0},
            "timings": {stage: {"n": 24, "p50_ms": 10 if cloud else 100,
                                "p95_ms": 20 if cloud else 200}
                        for stage in ["stt", "mt", "tts", "total"]},
            **({"estimated_cloud_cost_usd": {"per_hour_of_input_audio": 0.1}} if cloud else {})}


class CiCloudTests(unittest.TestCase):
    def test_runner_limits_corpus_and_passes_key_only_to_gateway(self):
        fake_key = "fake-key-for-test"
        calls = []

        @contextmanager
        def service(_client, _folder, script, _port, env, *args):
            calls.append((script, env.get("GROQ_API_KEY"), args))
            yield

        with tempfile.TemporaryDirectory() as f:
            folder = Path(f)
            (folder / "models.json").write_text(json.dumps(
                {"whisper": "local-small", "piper": "local-voice"}))
            clips = [bench.Clip(b"", 1000, ["test"])] * 12
            with patch.dict(os.environ, {"GROQ_API_KEY": fake_key, "GITHUB_STEP_SUMMARY": ""}), \
                 patch.object(bench, "read_corpus", return_value=(clips, "same")), \
                 patch.object(ci, "service", side_effect=service), \
                 patch.object(bench, "run", side_effect=[report(), report(True), report(True)]) as run, \
                 redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                self.assertEqual(ci.run(folder), 0)
            self.assertEqual([c[1] for c in calls], [None, None, None, fake_key, fake_key])
            self.assertEqual([c[2][-1] for c in calls[-2:]], ["groq", "groq-large"])
            self.assertEqual(run.call_count, 3)
            self.assertEqual(run.call_args_list[1].kwargs["pace_seconds"], 7)
            self.assertEqual(run.call_args_list[1].kwargs["repeats"], 2)
            self.assertIn("quantitative gate passed", (folder / "summary.md").read_text())
            self.assertNotIn(fake_key, (folder / "summary.md").read_text())

    def test_table_flags_cost_and_missing_baseline(self):
        candidate = report(True)
        candidate["estimated_cloud_cost_usd"]["per_hour_of_input_audio"] = 1
        self.assertIn("no baseline", ci.table({"groq": candidate}))
        self.assertIn("estimated cost", ci.table({"local": report(), "groq": candidate}))

    def test_no_secret_no_paid_run(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}), patch.object(ci, "service") as service:
            with self.assertRaisesRegex(ValueError, "repository secret"):
                ci.run(Path("/not-used"))
            service.assert_not_called()


if __name__ == "__main__":
    unittest.main()
