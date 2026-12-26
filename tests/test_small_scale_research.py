"""No private audio or remote services required."""
import sys
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from small_scale_research import gain_interval, gates
from local_streaming_asr import summarize
from colab_private_store import PrivateStore


def report(text, ms=100):
    rows = [{"sample": {"id": str(i), "source": "es", "text": "hola mundo"},
             "text": text, "compute_ms": 50, "first_final_after_clip_ms": ms, "rtf": .1}
            for i in range(10)]
    return {"rows": rows, "samples_sha256": "same", "threads": 2, "paced": False,
            "summary": summarize(rows)}


class ScaleTests(unittest.TestCase):
    def test_clear_gain_and_latency(self):
        a, b = report("hola"), report("hola mundo")
        self.assertEqual(gain_interval(a["rows"], b["rows"])["low_pp"], 50)
        self.assertTrue(gates(a, b)["strict_pass"])
        self.assertFalse(gates(a, report("hola mundo", 750))["strict_pass"])

    def test_no_gain_and_identity(self):
        a, b = report("hola mundo"), report("hola mundo")
        self.assertFalse(gates(a, b)["strict_pass"])
        b["rows"][0]["sample"]["id"] = "different"
        with self.assertRaises(ValueError):
            gain_interval(a["rows"], b["rows"])

    def test_upload_ambiguous_response_readback(self):
        import tempfile
        from colab_transfer import digest
        with tempfile.TemporaryDirectory() as d:
            src = Path(d)/"source.zip"
            src.write_bytes(b"test")
            checksum = digest(src)
            store = object.__new__(PrivateStore)
            store.folder = "folder"
            store.service = Mock()
            result = {"name":"test.zip", "parents":["folder"], "size":"4", "appProperties":{"sha256":checksum}}
            store.find = Mock(side_effect=[None, result])
            store.require_private = Mock()
            store.get = Mock(return_value=checksum)
            req = store.service.files.return_value.create.return_value
            req.next_chunk.side_effect = BrokenPipeError()
            with patch("googleapiclient.http.MediaFileUpload"):
                self.assertEqual(store.put("test.zip",src),checksum)
            store.service.files.return_value.create.assert_called_once()
            req.next_chunk.assert_called_once_with(num_retries=3)
            store.get.assert_called_once()

    def test_upload_never_recreates_on_missing(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            src = Path(d)/"source.zip"
            src.write_bytes(b"test")
            store = object.__new__(PrivateStore)
            store.folder = "folder"
            store.service = Mock()
            store.find = Mock(return_value=None)
            store.service.files.return_value.create.return_value.next_chunk.side_effect = BrokenPipeError()
            with patch("googleapiclient.http.MediaFileUpload"):
                with self.assertRaises(BrokenPipeError):
                    store.put("test.zip",src)
            store.service.files.return_value.create.assert_called_once()


if __name__ == "__main__":
    unittest.main()
