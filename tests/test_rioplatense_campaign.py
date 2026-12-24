import asyncio
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rioplatense_dual as dual
import rioplatense_scratch as scratch
import reference_benchmark as refs
from moonshine_http_server import create_app, decode_wav
from fastapi.testclient import TestClient


class CampaignTests(unittest.TestCase):
    def test_shared_budget_and_priority(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data-report.json").write_text(json.dumps({"stages": {"1h": {}, "full": {}}}))
            args = SimpleNamespace(data=root, tiny_output=root/"tiny", small_output=root/"small",
                    scratch_output=root/"scratch", scratch_stage="1h", scratch_epochs=20, scratch_batch=16,
                    mode="train", budget_minutes=180, work=root/"work", upstream=root/"upstream",
                    sites="both", batch=4, max_steps=5000, threads=2, remeasure=False)
            commands = []
            with patch.object(dual, "completed_arms", side_effect=[{}, {"1h": {}}]):
                dual.run_campaign(args, clock=lambda: 0, runner=lambda command, **kw: commands.append(command))
            self.assertEqual(len(commands), 3)
            self.assertIn("tiny", commands[0])
            self.assertIn("rioplatense_scratch.py", Path(commands[1][1]).name)
            self.assertIn("small", commands[2])
            self.assertEqual(int(commands[0][commands[0].index("--budget-minutes")+1]), 60)
            self.assertEqual(int(commands[1][commands[1].index("--budget-minutes")+1]), 90)

    def test_no_second_job_after_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data-report.json").write_text(json.dumps({"stages": {"1h": {}}}))
            args = SimpleNamespace(data=root, tiny_output=root/"tiny", small_output=root/"small",
                    scratch_output=None, mode="train", budget_minutes=10, work=root/"work", upstream=root/"upstream",
                    sites="both", batch=4, max_steps=5000, threads=2, remeasure=False)
            commands = []
            with patch.object(dual, "completed_arms", side_effect=[{}, {}]):
                dual.run_campaign(args, clock=iter([0, 0, 601]).__next__,
                                  runner=lambda command, **kw: commands.append(command))
            self.assertEqual(len(commands), 1)


class ScratchTests(unittest.TestCase):
    def test_frames_invariant_to_capture_chunking(self):
        pcm = np.random.default_rng(26).integers(-30000, 30000, 12001, dtype=np.int16).astype("<i2").tobytes()
        full = scratch.Framer().push(pcm)
        streaming = scratch.Framer()
        split = np.concatenate([streaming.push(pcm[i:i+318]) for i in range(0, len(pcm), 318)])
        np.testing.assert_allclose(full, split, atol=1e-6, rtol=1e-6)
        self.assertEqual(full.shape[1], 64)
        self.assertLess(len(streaming.buffer), scratch.WINDOW)

    def test_ctc_repetition_across_chunks(self):
        n = scratch.IDS["n"]
        a = scratch.IDS["a"]
        first, state = scratch.ctc_append([n, n, a])
        second, _ = scratch.ctc_append([a, 0, a, n], state)
        self.assertEqual(first+second, "naan")
        self.assertEqual(scratch.labels("¡Sí, 50!"), [scratch.IDS[x] for x in "sí 50"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch available in the training smoke job")
    def test_own_model_gradients_and_causal_state(self):
        import torch
        torch.set_num_threads(2)
        torch.manual_seed(26)
        model = scratch.make_model(32)
        x = torch.randn(1, 40, 64)
        with torch.inference_mode():
            all_logits, _ = model(x)
            a, state = model(x[:, :17])
            b, _ = model(x[:, 17:], state)
            torch.testing.assert_close(all_logits, torch.cat([a,b], 1), atol=1e-5, rtol=1e-5)
        original = next(model.parameters()).detach().clone()
        opt = torch.optim.AdamW(model.parameters(), lr=.001)
        loss = scratch.ctc_loss(model, [(x[0], torch.tensor(scratch.labels("hola")))], "cpu")
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        opt.step()
        self.assertFalse(torch.equal(original, next(model.parameters()).detach()))


class ReferenceTests(unittest.TestCase):
    def test_opt_in_and_independent_keys(self):
        calls = []
        async def fake(key, pcm):
            calls.append(pcm)
            return {"text": "hola"}
        handlers = {name: fake for name in refs.KEYS}
        clips = [({"id":"sample","text":"hola","source":"es"}, b"\0\0")]
        env = {"SONIOX_API_KEY":"dummy"}
        report = asyncio.run(refs.run_refs(clips, allowed=False, env=env, handlers=handlers))
        self.assertTrue(all(r["status"] == "skipped" for r in report.values()))
        self.assertEqual(calls, [])
        report = asyncio.run(refs.run_refs(clips, allowed=True, env=env, handlers=handlers))
        self.assertEqual(report["soniox"]["summary"]["wer_pct"], 0)
        self.assertEqual(report["groq"]["status"], "skipped")
        self.assertEqual(report["assemblyai"]["status"], "skipped")
        self.assertEqual(len(calls), 1)

    def test_provider_failure_stops_and_counts_missing(self):
        calls = []
        async def failing(key, pcm):
            calls.append(pcm)
            raise RuntimeError("DO NOT LOG SECRET")
        clip = {"text":"hola","source":"es"}
        clips = [(dict(clip,id=str(i)), b"x") for i in range(3)]
        report = asyncio.run(refs.run_refs(clips, allowed=True, env={"GROQ_API_KEY":"dummy"},
                             handlers={"groq": failing}))
        self.assertEqual(len(calls), 1)
        self.assertEqual(report["groq"]["status"], "failed")
        self.assertEqual(report["groq"]["summary"]["errors"], 3)
        self.assertNotIn("SECRET", json.dumps(report))

    def test_private_corpus_refused_and_unmatched_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"manifest.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "original public"):
                refs.public_clips(folder)
            clip = {"id":"sample","text":"hola","source":"es","sha256":"expected"}
            path = folder/"local.json"
            path.write_text(json.dumps({"rows":[{"sample":dict(clip,sha256="wrong"),"text":"hola"}]}))
            with self.assertRaisesRegex(ValueError, "identical"):
                refs.matched_local(path, [(clip,b"")])
            path.write_text(json.dumps({"rows":[{"sample":clip,"text":"hola"}]}))
            self.assertEqual(refs.matched_local(path, [(clip,b"")])["summary"]["wer_pct"], 0)


class LocalHTTPTests(unittest.TestCase):
    def test_endpoint_contract_no_network_or_clip_save(self):
        class Engine:
            def __init__(self, text):
                self.text=text
            from contextlib import contextmanager
            @contextmanager
            def session(self):
                from local_streaming_asr import Update
                text = self.text
                class Session:
                    def push(self, pcm):
                        return []
                    def finish(self):
                        return [Update(final=text)], text
                yield Session()
        with TestClient(create_app({"es": Engine("hola"), "en": Engine("hello")}, "tiny"),
                        base_url="http://localhost") as client:
            self.assertFalse(client.get("/health").json()["cloud"])
            wav = refs.wav_bytes(b"\x00\x01"*1600)
            for language, expected in (("es","hola"),("en","hello")):
                post = client.post("/v1/audio/transcriptions", files={"file":("audio.wav",wav)},
                                   data={"language":language,"response_format":"json"})
                self.assertEqual(post.status_code, 200)
                self.assertEqual(post.json()["text"],expected)
            self.assertEqual(client.post("/v1/audio/transcriptions", files={"file":("bad", b"bad")}).status_code,400)
            self.assertEqual(client.post("/v1/audio/transcriptions", headers={"Origin":"https://example.org"}).status_code,403)


if __name__ == "__main__":
    unittest.main()
