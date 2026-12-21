"""Local CPU profile tests with stand-ins for weights and the microphone."""
import importlib
import io
import os
import sys
import struct
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import piper_http_server as piper
import record_bench


class CpuServicesTests(unittest.TestCase):
    def test_outbound_preload_reuses_weights_and_allows_reverse_on_demand(self):
        torch = MagicMock()
        models = MagicMock()
        with patch.dict(sys.modules, torch=torch, transformers=models), \
                patch.dict(os.environ, VOXBRIDGE_MT_PRELOAD="es-en", VOXBRIDGE_MT_THREADS="3"):
            mt = importlib.import_module("mt_http_server")
            mt.preload()
            torch.set_num_threads.assert_called_once_with(3)
            self.assertEqual(mt.health()["loaded"], ["es->en"])
            mt.translate_text("hola", "es", "en")
            torch.inference_mode.assert_called_once()
            loader = models.MarianMTModel.from_pretrained
            loader.assert_called_once_with("Helsinki-NLP/opus-mt-es-en")
            mt.get_pair("en", "es")
            self.assertEqual(loader.call_count, 2)
            self.assertEqual(mt.health()["loaded"], ["es->en", "en->es"])

    def test_piper_loads_once_after_disabling_telemetry(self):
        runtime = MagicMock()
        package = MagicMock()

        def load(_model):
            runtime.disable_telemetry_events.assert_called_once()
            return SimpleNamespace(config=SimpleNamespace(sample_rate=24000))

        package.PiperVoice.load.side_effect = load
        with patch.dict(sys.modules, onnxruntime=runtime, piper_tts=package), \
                patch.multiple(piper, _voices={}, MODELS={"en": "english.onnx"}):
            self.assertIs(piper.get_voice(), piper.get_voice())
            self.assertEqual(piper.health()["sample_rate"], 24000)
            package.PiperVoice.load.assert_called_once()

    def test_piper_stream_frames_and_bilingual_model_selection(self):
        from fastapi.testclient import TestClient
        spanish = SimpleNamespace(synthesize=lambda _: [
            SimpleNamespace(audio_int16_bytes=b"\x01\x00\x02\x00"),
            SimpleNamespace(audio_int16_bytes=b"\x03\x00")])
        with patch.object(piper, "get_voice", return_value=(spanish, 16000)) as voice:
            result = TestClient(piper.app).post("/v1/tts-stream", json={"text": "Hola.", "language": "es"})
            self.assertEqual(result.status_code, 200)
            self.assertEqual(result.headers["x-voxbridge-sample-rate"], "16000")
            self.assertEqual(result.content, struct.pack("<I", 4) + b"\x01\x00\x02\x00" +
                             struct.pack("<I", 2) + b"\x03\x00" + struct.pack("<I", 0))
            voice.assert_called_once_with("es")

    def test_recording_resumes_without_overwriting_a_clip(self):
        device = MagicMock()

        def stream(**options):
            options["callback"](b"\xac\x02" * 320, 320, None, None)
            return MagicMock()

        device.RawInputStream.side_effect = stream
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, sounddevice=device), \
                patch.object(record_bench, "ROOT", Path(tmp)), patch("builtins.input", return_value=""), \
                redirect_stdout(io.StringIO()):
            manifest = Path(tmp) / "benchmarks/es.csv"
            manifest.parent.mkdir()
            manifest.write_text("wav,text\n01.wav,Hola\n", encoding="utf-8")
            record_bench.main()
            record_bench.main()
            device.RawInputStream.assert_called_once()
            with wave.open(str(Path(tmp) / "bench-local/01.wav"), "rb") as f:
                self.assertEqual((f.getnframes(), f.getframerate()), (320, 16000))


if __name__ == "__main__":
    unittest.main()
