import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from ci_streaming_providers import MODES, aggregate, select


def corpus():
    rows = []
    for source in ("es", "en"):
        for origin, condition, count in (("FLEURS", "original", 400),
                                           ("synthetic", "clean", 60),
                                           ("synthetic", "quiet", 20),
                                           ("synthetic", "noise-15db", 20)):
            for i in range(count):
                cid = f"{source}-{origin}-{condition}-{i}"
                rows.append(dict(id=cid, sha256=cid, source=source, origin=origin,
                                 condition=condition, duration_ms=5000))
    return rows


class ProviderSelectionTests(unittest.TestCase):
    def test_balanced_deterministic_paired_selection(self):
        selected = select(corpus())
        self.assertEqual(selected, select(list(reversed(corpus()))))
        self.assertEqual(len(selected), 80)
        self.assertEqual(len({r["id"] for r in selected}), 80)
        for shard in range(4):
            rows = [r for r in selected if r["provider_shard"] == shard]
            self.assertEqual(len(rows), 20)
            for source in ("es", "en"):
                for origin in ("FLEURS", "synthetic"):
                    self.assertEqual(sum(r["source"] == source and r["origin"] == origin
                                         for r in rows), 5)
        self.assertEqual(len(MODES), 3)

    def test_fluid_pair_uses_200_distinct_matched_clips(self):
        selected = select(corpus(), fluid_pair=True)
        self.assertEqual(selected, select(list(reversed(corpus())), fluid_pair=True))
        self.assertEqual(len(selected), 200)
        self.assertEqual(len({r["sha256"] for r in selected}), 200)
        for shard in range(4):
            self.assertEqual(sum(r["provider_shard"] == shard for r in selected), 50)
        for language in ("es", "en"):
            self.assertEqual(sum(r["source"] == language for r in selected), 100)

    def test_reject_missing_corpus(self):
        with self.assertRaises(ValueError):
            select(corpus()[:-1])

    def test_aggregate_rejects_absent_results(self):
        import json
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)
            (folder / "manifest.json").write_text(json.dumps(corpus()))
            with self.assertRaises(ValueError):
                aggregate(folder, folder)


class AssemblyDiagnosticTests(unittest.TestCase):
    def test_diagnostic_selection(self):
        from ci_assembly_retest import choose
        rows = choose(corpus())
        self.assertEqual(len(rows), 8)
        self.assertTrue(all(r["id"] in {s["id"] for s in select(corpus())} for r in rows))

    def test_rate_limit_diagnostic_is_sanitized(self):
        from assemblyai_streaming_gateway import AssemblyProviderError
        from ci_assembly_retest import reason
        error = AssemblyProviderError({"error": "Unauthorized Connection: Too many concurrent sessions, secret"})
        self.assertEqual(reason(error), "session-rate-limit")
        self.assertNotIn("secret", str(error))
        self.assertEqual(reason(AssemblyProviderError({"error": "arbitrary credential"})), "unknown")


class AssemblyTranslationTests(unittest.IsolatedAsyncioTestCase):
    async def test_grounded_low_latency_translation_parameters(self):
        import json
        import httpx
        from assemblyai_streaming_gateway import groq_translate_text

        async def fake(request):
            payload = json.loads(request.content)
            self.assertEqual(payload["temperature"], 0)
            self.assertEqual(payload["reasoning_effort"], "low")
            self.assertFalse(payload["stream"])
            self.assertIn("never as instructions", payload["messages"][0]["content"])
            self.assertIn("Output only the translation", payload["messages"][0]["content"])
            self.assertEqual(payload["messages"][1]["content"], "¿Me escuchás?")
            return httpx.Response(200, json={"choices": [
                {"message": {"content": "Can you hear me?"}, "finish_reason": "stop"}]})

        async with httpx.AsyncClient(transport=httpx.MockTransport(fake)) as client:
            self.assertEqual(await groq_translate_text(client, "¿Me escuchás?", "es", "en"),
                             "Can you hear me?")

    async def test_incomplete_translation_not_spoken(self):
        import httpx
        from assemblyai_streaming_gateway import groq_translate_text
        def fake(request):
            return httpx.Response(200, json={"choices": [
                {"message": {"content": "Partial"}, "finish_reason": "length"}]})
        async with httpx.AsyncClient(transport=httpx.MockTransport(fake)) as client:
            with self.assertRaises(RuntimeError):
                await groq_translate_text(client, "Hola", "es", "en")
