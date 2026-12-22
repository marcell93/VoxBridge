"""Offline contract tests; fake API replies are not provider benchmarks."""
import copy
import io
import json
import os
import sys
import tempfile
import unittest
import wave
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bench_speech as bench
import cloud_http_server as cloud


def wav(frames=16000, rate=16000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes(b"\x01\x02" * frames)
    return buf.getvalue()


class CloudTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.dict(os.environ, {"GROQ_API_KEY": "fake-groq",
                                         "DEEPGRAM_API_KEY": "fake-deepgram"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.requests = []
        self.reply = None

    def upstream(self, req):
        self.requests.append(req)
        if self.reply is not None:
            if isinstance(self.reply, Exception):
                raise self.reply
            return self.reply
        if req.url.path.endswith("/audio/transcriptions"):
            self.assertEqual(req.url.host, "api.groq.com")
            self.assertEqual(req.headers["authorization"], "Bearer fake-groq")
            return httpx.Response(200, json={"text": "No tenemos 50 usuarios"})
        if req.url.path == "/v1/listen":
            self.assertEqual(req.url.host, "api.deepgram.com")
            self.assertEqual(req.headers["authorization"], "Token fake-deepgram")
            self.assertEqual(req.headers["content-type"], "audio/wav")
            return httpx.Response(200, json={"results": {"channels": [
                {"alternatives": [{"transcript": "No tenemos 50 usuarios"}]}]}})
        self.assertEqual(req.url.host, "api.groq.com")
        self.assertEqual(req.headers["authorization"], "Bearer fake-groq")
        return httpx.Response(200, json={"choices": [{"message": {
            "content": "We do not have 50 users", "reasoning": "private trace"},
            "finish_reason": "stop"}], "usage": {"prompt_tokens": 100,
                                                "completion_tokens": 20}})

    def service(self, stt="groq", mt="groq"):
        return TestClient(cloud.create_app(stt, mt, allow_cloud=True,
                          transport=httpx.MockTransport(self.upstream)),
                          base_url="http://127.0.0.1:8084")

    def post_audio(self, client, audio=None, language="es"):
        return client.post("/v1/audio/transcriptions",
                           files={"file": ("audio.wav", wav() if audio is None else audio)},
                           data={"language": language, "model": "whisper-1",
                                 "response_format": "json"})

    def post_mt(self, client, source="es", target="en", text="No tenemos 50 usuarios"):
        return client.post("/v1/chat/completions", json={"model": "ignored",
                           "messages": [{"role": "system",
                                         "content": f"Translate from {source} into {target}."},
                                        {"role": "user", "content": text}]})

    def test_consent_and_missing_keys_fail_before_network(self):
        with self.assertRaisesRegex(ValueError, "allow-cloud"):
            cloud.create_app("groq", "groq")
        from load_env import cloud_opt_in
        with patch.dict(os.environ, {"VOXBRIDGE_ALLOW_CLOUD": "1"}):
            self.assertTrue(cloud_opt_in(False))
        with patch.dict(os.environ, {"VOXBRIDGE_ALLOW_CLOUD": "0"}):
            self.assertFalse(cloud_opt_in(False))
            self.assertTrue(cloud_opt_in(True))
        with patch.dict(os.environ, {"GROQ_API_KEY": "", "DEEPGRAM_API_KEY": ""}):
            with self.assertRaisesRegex(ValueError, "GROQ_API_KEY"):
                cloud.create_app("groq", "groq", allow_cloud=True)
            with self.assertRaisesRegex(ValueError, "DEEPGRAM_API_KEY"):
                cloud.create_app("deepgram", "disabled", allow_cloud=True)
        self.assertEqual(self.requests, [])

    def test_groq_model_and_billing_floor(self):
        for provider, rate in [("groq", .04), ("groq-large", .111)]:
            with self.subTest(provider=provider), self.service(provider) as client:
                self.assertTrue(client.get("/health").json()["cloud"])
                result = self.post_audio(client).raise_for_status().json()
                self.assertEqual(result["text"], "No tenemos 50 usuarios")
                self.assertAlmostEqual(result["estimated_usd"], 10 * rate / 3600)
                message = self.requests[-1].content
                self.assertIn(wav(), message)
                self.assertIn(cloud.STT_MODELS[provider].encode(), message)
                self.assertNotIn(b"whisper-1", message)
                self.assertNotIn("fake-groq", json.dumps(client.get("/health").json()))
                result = self.post_audio(client, wav(11 * 16000)).raise_for_status().json()
                self.assertAlmostEqual(result["estimated_usd"], 11 * rate / 3600)

    def test_deepgram_wav_and_language(self):
        with patch.dict(os.environ, GROQ_API_KEY=""), self.service("deepgram", "disabled") as client:
            result = self.post_audio(client, language="en").raise_for_status().json()
            self.assertEqual(self.requests[-1].url.params["language"], "en")
            self.assertEqual(self.requests[-1].url.params["model"], "nova-3")
            self.assertEqual(self.requests[-1].content, wav())
            self.assertAlmostEqual(result["estimated_usd"], .35 / 3600)
            self.assertEqual(self.post_mt(client).status_code, 503)
            self.assertEqual(len(self.requests), 1)

    def test_translation_both_directions_and_usage(self):
        with self.service() as client:
            for source, target in [("es", "en"), ("en", "es")]:
                result = self.post_mt(client, source, target).raise_for_status().json()
                payload = json.loads(self.requests[-1].content)
                self.assertEqual(payload["model"], cloud.MT_MODEL)
                self.assertIn("Preserve", payload["messages"][0]["content"])
                self.assertIn("negations", payload["messages"][0]["content"])
                self.assertIn("Translate from " + ("Spanish" if source == "es" else "English"),
                              payload["messages"][0]["content"])
                self.assertAlmostEqual(result["estimated_usd"], (100 * .17 + 20 * .36) / 1e6)
                self.assertNotIn("private trace", json.dumps(result))
            self.assertEqual(self.post_mt(client, "es", "es").status_code, 400)
            self.assertEqual(self.post_mt(client, text=" ").status_code, 400)
            self.assertEqual(len(self.requests), 2)

    def test_invalid_audio_and_cross_origin_are_not_uploaded(self):
        with self.service() as client:
            for raw in [b"invalid", wav()[:-2], wav(rate=8000), wav(frames=0),
                        wav(frames=31 * 16000)]:
                self.assertEqual(self.post_audio(client, raw).status_code, 400)
            self.assertEqual(self.post_audio(client, b"x" * (cloud.MAX_AUDIO_BYTES + 1)).status_code,
                             413)
            self.assertEqual(self.post_audio(client, language="fr").status_code, 400)
            self.assertEqual(client.post("/v1/audio/transcriptions", headers={
                "Origin": "https://example.com"}).status_code, 403)
            self.assertEqual(client.get("/health", headers={"Host": "evil.test"}).status_code, 400)
            self.assertEqual(self.requests, [])

    def test_errors_are_sanitized_and_not_retried(self):
        for reply, status in [
                (httpx.Response(401, text="secret provider body"), 502),
                (httpx.Response(429, text="secret provider body"), 503),
                (httpx.Response(302, headers={"Location": "https://evil.test"}), 502),
                (httpx.ReadTimeout("secret provider body"), 504),
                (httpx.Response(200, json={"text": 123}), 502),
                (httpx.Response(200, text="invalid json"), 502),
        ]:
            with self.service() as client:
                self.reply = reply
                before = len(self.requests)
                result = self.post_audio(client)
                self.assertEqual(result.status_code, status)
                self.assertNotIn("secret", result.text)
                self.assertEqual(len(self.requests), before + 1)

    def test_stt_and_mt_rate_limits_are_independent_and_not_retried(self):
        self.reply = httpx.Response(429, headers={"Retry-After": "60"})
        with self.service() as client:
            self.assertEqual(self.post_audio(client).status_code, 503)
            self.assertEqual(len(self.requests), 1)
            self.assertIn("cooldown", self.post_audio(client).json()["detail"])
            self.assertEqual(len(self.requests), 1)
            self.reply = None
            self.assertEqual(self.post_mt(client).status_code, 200)
            self.assertEqual(len(self.requests), 2)
            self.reply = httpx.Response(429)
            self.assertEqual(self.post_mt(client).status_code, 503)
            self.assertIn("cooldown", self.post_mt(client).json()["detail"])
            self.assertEqual(len(self.requests), 3)

    def test_translation_rejects_truncation(self):
        self.reply = httpx.Response(200, json={"choices": [{"message": {
            "content": "partial"}, "finish_reason": "length"}]})
        with self.service() as client:
            self.assertEqual(self.post_mt(client).status_code, 502)

    def test_cli_cost_gate_preserves_report(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "cloud.json"
            simulated = {"estimated_cloud_cost_usd": {"per_hour_of_input_audio": 0.3}}
            with patch.object(bench, "read_corpus", return_value=([], "hash")), \
                    patch.object(bench, "run", return_value=simulated), \
                    redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                code = bench.main(["--cloud", "--max-cost-per-hour", "0.25",
                                   "--out", str(out)])
                self.assertEqual(code, 1)
                self.assertEqual(json.loads(out.read_text()), simulated)
                code = bench.main(["--cloud", "--max-cost-per-hour", "0.31",
                                   "--out", str(out)])
                self.assertEqual(code, 0)

    def test_benchmark_integrates_gateway_and_reports_cost(self):
        class Client:
            def get(self, url):
                if url == bench.CLOUD + "/health":
                    return gateway.get("/health")
                if url.endswith(":8081/health"):
                    return httpx.Response(200, json={"model": "voice", "sample_rate": 16000},
                                          request=httpx.Request("GET", url))
                raise AssertionError(url)

            def post(self, url, **kwargs):
                if url.startswith(bench.CLOUD):
                    return gateway.post(url.removeprefix(bench.CLOUD), **kwargs)
                if url == bench.TTS:
                    return httpx.Response(200, content=wav(),
                                          request=httpx.Request("POST", url))
                raise AssertionError(url)

        clips = [bench.Clip(wav(), 1000, bench.words("No tenemos 50 usuarios"))]
        with self.service() as gateway:
            result = bench.run(Client(), clips, "hash", full=True, repeats=3, cloud=True)
        self.assertEqual(result["quality"]["wer_pct"], 0)
        self.assertEqual(result["timings"]["total"]["n"], 3)
        self.assertEqual(result["mt"]["model"], cloud.MT_MODEL)
        self.assertEqual(len(self.requests), 8)  # 1 warm-up + 3 trials, 2 paid stages
        cost = result["estimated_cloud_cost_usd"]
        self.assertAlmostEqual(cost["measured_stt"], 3 * .04 * 10 / 3600)
        self.assertAlmostEqual(cost["measured_mt"], 3 * (100 * .17 + 20 * .36) / 1e6)
        self.assertGreater(cost["warmup"], 0)
        baseline = copy.deepcopy(result)
        for timings in baseline["timings"].values():
            timings["p50_ms"] *= 2
            timings["p95_ms"] *= 2
        self.assertEqual(bench.regressions(baseline, result, 10, 30), [])
        self.assertIn("total.minimum_speedup", bench.regressions(baseline, result, 10, 60))
        self.assertIn("total.minimum_speedup", bench.regressions(result, result, 10, 30))


if __name__ == "__main__":
    unittest.main()
