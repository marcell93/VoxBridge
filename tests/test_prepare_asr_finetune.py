import csv
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_asr_finetune import prepare


class ManifestTests(unittest.TestCase):
    def test_disjoint_manifest_and_leak_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            heldout = root / "heldout.json"
            heldout.write_text(json.dumps([{"sha256": f"{i:064x}", "text": "reservado", "source": "es"} for i in range(1000)]))
            data = []
            for i, split in enumerate(("train", "dev", "test")):
                with wave.open(str(root / f"{i}.wav"), "wb") as wav:
                    wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    wav.writeframes(struct.pack("<h", i+1)*1600)
                data.append(dict(audio=f"{i}.wav", text=f"frase {i}", language="es", speaker=f"s{i}", session=f"session{i}", split=split, license="consented"))
            manifest = root / "data.tsv"
            def write():
                with manifest.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=data[0].keys(), delimiter="\t")
                    writer.writeheader()
                    writer.writerows(data)
            write()
            self.assertEqual(prepare(manifest, heldout, root / "ok", "es"), {"train": 1, "dev": 1, "test": 1})
            data[1]["speaker"] = data[0]["speaker"]
            write()
            with self.assertRaisesRegex(ValueError, "Speaker/session"):
                prepare(manifest, heldout, root / "leak", "es")
            data[1]["speaker"] = "s1"
            data[1]["text"] = "¡RESERVADO!"
            write()
            with self.assertRaisesRegex(ValueError, "Transcript"):
                prepare(manifest, heldout, root / "leak", "es")
            data[1]["text"] = "otra frase"
            data[1]["audio"] = "0.wav"
            write()
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                prepare(manifest, heldout, root / "leak", "es")
