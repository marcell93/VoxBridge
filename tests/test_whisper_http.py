"""Local HTTP contract tests. No weights, microphone or network required."""
import io
import json
import os
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import whisper_http_server as server


def wav(seconds=1, *, level=2400, rate=16000):
    buf = io.BytesIO()
    samples = np.arange(round(seconds * rate))
    pcm = (level * np.sin(2 * np.pi * 200 * samples / rate)).astype("<i2")
    with wave.open(buf, "wb") as f:
        f.setparams((1, 2, rate, 0, "NONE", ""))
        f.writeframes(pcm.tobytes())
    return buf.getvalue()


class WhisperTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Mock()
        self.client = TestClient(server.app)
        self.addCleanup(self.client.close)
        self.pack = Path(tmp.name) / "pack.json"
        self.corrections = Path(tmp.name) / "corrections.jsonl"
        self.pack.write_text(json.dumps({"phrases": [
            "El servidor funciona", "La reunión es el martes", "Tenemos 15 usuarios",
        ]}), encoding="utf-8")
        self.corrections.write_text(
            json.dumps({"heard": "El de ploy", "correct": "El deploy"}) + "\n",
            encoding="utf-8",
        )
        scoped = patch.multiple(
            server, _model=self.model, SAVE_CLIPS=False,
            VOICE_PACK_PATH=str(self.pack), CORRECTIONS_PATH=str(self.corrections),
            CLIPS_DIR=tmp.name, CONTEXT_MAX=0, INITIAL_PROMPT_ES="",
            _user_phrases=[], _correction_pairs=[], _phrase_norms=[], _hotwords="",
            _corrections_mtime=None, _pack_mtime=0, _recent_transcripts={},
        )
        scoped.start()
        self.addCleanup(scoped.stop)
        env = patch.dict(os.environ, VOXBRIDGE_STT_LEXICON="off")
        env.start()
        self.addCleanup(env.stop)

    def request(self, phrase, lang="es", *, speech=0.05, lp=-0.3, audio=None, fmt="json"):
        self.model.transcribe.return_value = (
            iter([SimpleNamespace(text=phrase, no_speech_prob=speech, avg_logprob=lp)]),
            SimpleNamespace(language=lang),
        )
        return self.client.post(
            "/v1/audio/transcriptions", data={"language": lang, "response_format": fmt},
            files={"file": ("test.wav", wav() if audio is None else audio, "audio/wav")},
        )

    def test_personal_phrases_do_not_replace_different_utterances(self):
        for phrase in ["El servidor no funciona", "La reunión es el jueves", "Tenemos 50 usuarios"]:
            with self.subTest(phrase=phrase):
                response = self.request(phrase)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["text"], phrase)
                self.assertIsNone(response.json()["lexicon"])

    def test_default_offers_hints_without_rewriting_the_result(self):
        with patch.dict(os.environ):
            os.environ.pop("VOXBRIDGE_STT_LEXICON", None)
            self.assertEqual(server.lexicon_mode(), "hints")
            for phrase in ["El servidor no funciona", "Tenemos 50 usuarios", "El de ploy"]:
                response = self.request(phrase, lang="es-UY")
                self.assertEqual(response.json()["text"], phrase)
                kwargs = self.model.transcribe.call_args.kwargs
                self.assertEqual(kwargs["language"], "es")
                self.assertIn("servidor", kwargs["hotwords"])
                self.assertIsNone(response.json()["lexicon"])

    def test_legacy_substitutions_require_explicit_opt_in(self):
        with patch.dict(os.environ, VOXBRIDGE_STT_LEXICON="legacy"):
            result = self.request("El servidor no funciona").json()
            self.assertEqual(result["raw_text"], "El servidor no funciona")
            self.assertEqual(result["text"], "El servidor funciona")

    def test_genuine_short_replies(self):
        for text in ["No puse nada.", "No", "Sí", "5"]:
            self.assertEqual(self.request(text, fmt="text").text, text)

    def test_quiet_or_invalid_input_never_reaches_whisper(self):
        self.assertEqual(self.request("", audio=wav(level=0)).json()["skipped"], "low_rms")
        self.assertEqual(self.request("", audio=b"abc").status_code, 400)
        self.model.transcribe.assert_not_called()

    def test_repetition_stays_filtered(self):
        self.assertEqual(self.request("fantasía " * 15).json()["text"], "")

    def test_rejected_segment_is_not_reinstated(self):
        self.assertEqual(self.request("inventado", speech=.83).json()["text"], "")
        self.assertEqual(self.request("inventado", lp=-2.2).json()["text"], "")

    def test_duplicate_requests_do_not_scan_clips_in_off_mode(self):
        with patch.object(server.os, "listdir", wraps=os.listdir) as listing:
            self.request("El de ploy")
            self.request("No gracias")
            self.assertNotIn((server.CLIPS_DIR,), [c.args for c in listing.call_args_list])

    def test_exact_mapping_only_when_enabled_and_unambiguous(self):
        self.assertEqual(self.request("El de ploy").json()["text"], "El de ploy")
        with patch.dict(os.environ, VOXBRIDGE_STT_LEXICON="exact"):
            self.assertEqual(self.request("El de ploy").json()["text"], "El deploy")
            self.assertEqual(self.request("El de ploy no").json()["text"], "El de ploy no")
            self.assertEqual(self.request("El de ploy", "en").json()["text"], "El de ploy")
            with self.corrections.open("a") as f:
                f.write(json.dumps({"heard": "El de ploy", "correct": "El otro"}) + "\n")
            server.reload_user_corrections(force=True)
            self.assertEqual(self.request("El de ploy").json()["text"], "El de ploy")

    def test_english_does_not_inherit_spanish_prompt_or_history(self):
        with patch.object(server, "CONTEXT_MAX", 2), patch.dict(os.environ, VOXBRIDGE_STT_LEXICON="legacy"):
            self.request("Esta es una frase larga")
            self.request("An English response", "en", audio=wav(5))
            kwargs = self.model.transcribe.call_args.kwargs
            self.assertIsNone(kwargs["initial_prompt"])
            self.assertNotIn("hotwords", kwargs)

    def test_48k_wav_reaches_model_at_16k_without_vocabulary_bias(self):
        response = self.request("Hola", audio=wav(rate=48000))
        self.assertEqual(response.json()["duration_ms"], 1000)
        arg = self.model.transcribe.call_args
        self.assertEqual(arg.args[0].shape, (16000,))
        self.assertEqual(arg.kwargs["language"], "es")
        self.assertNotIn("hotwords", arg.kwargs)
        self.assertIsNone(arg.kwargs["initial_prompt"])


if __name__ == "__main__":
    unittest.main()
