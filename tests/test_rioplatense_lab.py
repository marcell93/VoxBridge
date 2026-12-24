import ast
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_rioplatense import prepare_cv, write_wav, round_robin, prefix_budget
from train_rioplatense import exact_dev_hours, stage_fingerprint, read_jsonl, training_budget
from evaluate_rioplatense import select_dev, cv_clips
from reassemble_rioplatense_benchmark import NAME, reassemble
from rioplatense_free import plan_stages, comparison


class FreePlanTests(unittest.TestCase):
    def test_budget_uses_only_missing_arms(self):
        data = {"stages": {name: {"clips": n} for name, n in
                            (("1h", 651), ("4h", 2609), ("8h", 5244), ("full", 9903))}}
        pilot = {"1h": {"elapsed_seconds": 130, "summary": {"steps_run": 326}}}
        self.assertEqual([x["stage"] for x in plan_stages(data, {}, 180, 4, 5000)], ["1h"])
        self.assertEqual([x["stage"] for x in plan_stages(data, pilot, 180, 4, 5000)], ["4h","8h","full"])
        self.assertEqual(plan_stages(data, pilot, 5, 4, 5000), [])
        self.assertEqual([x["stage"] for x in plan_stages(data, pilot, 32, 4, 5000)], ["4h"])

    def test_promotion_gate_rejects_latency_and_critical_regression(self):
        def rep(wer, p95, rtf, critical=0, n=266):
            return {"samples_sha256":"same", "threads":2, "paced":False, "summary":{
                "n":n,"nonempty":n,"errors":0,"reference_words":2652,
                "wer_pct":wer,"critical_lexical_mismatches":critical,
                "first_final_after_clip_ms":{"n":n, "p95_ms":p95},"rtf_p95":rtf}}
        baseline = rep(7.09, 683.419, .696)
        pilot = rep(6.86, 1180.782, .859, 1)
        result = comparison(baseline, pilot)
        self.assertFalse(result["eligible_for_further_testing"])
        self.assertIn("first-final-p95-regression", result["reasons"])
        self.assertIn("rtf-p95-regression", result["reasons"])
        self.assertIn("critical-words-regression", result["reasons"])
        self.assertTrue(comparison(baseline, rep(6.5, 680, .69))["eligible_for_further_testing"])
        self.assertFalse(comparison(baseline, rep(7.0, 680, .69))["eligible_for_further_testing"])
        with self.assertRaisesRegex(ValueError, "not matched"):
            comparison(baseline, dict(pilot, samples_sha256="changed"))

    def test_free_notebook_preserves_cpu_path(self):
        p = Path(__file__).resolve().parents[1]/"notebooks/voxbridge_rioplatense_free.ipynb"
        notebook = json.loads(p.read_text())
        try:
            import nbformat
        except ImportError:
            pass # Lightweight local checks; CI installs nbformat.
        else:
            nbformat.validate(nbformat.read(p, as_version=4))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]))
                self.assertEqual(cell["outputs"], [])
        source = "".join(notebook["cells"][1]["source"])
        self.assertIn('if MODE == "train":\n    run("nvidia-smi")', source)
        self.assertIn('if MODE == "train":\n    run(sys.executable,"-c","import torch;', source)
        self.assertIn('MODE', "".join(notebook["cells"][5]["source"]))


class ArchiveTests(unittest.TestCase):
    def test_reassembly_and_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            original = root / NAME
            with zipfile.ZipFile(original, "w") as archive:
                archive.writestr("manifest.json", "[]")
            data = original.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            parts = []
            for i, chunk in enumerate((data[:30], data[30:]), 1):
                name = f"{NAME}.part{i:02d}"
                (root/name).write_bytes(chunk)
                parts.append(dict(name=name, size=len(chunk), sha256=hashlib.sha256(chunk).hexdigest()))
            spec = dict(name=NAME, size=len(data), sha256=digest, parts=parts)
            manifest = root / (NAME+".parts.json")
            manifest.write_text(json.dumps(spec))
            out = root/"reconstructed"/NAME
            self.assertEqual(reassemble(manifest, out, digest).read_bytes(), data)
            out.unlink()
            (root/parts[0]["name"]).write_bytes(b"x"*30)
            with self.assertRaisesRegex(ValueError, "Checksum"):
                reassemble(manifest, out, digest)
            self.assertFalse(out.exists())
            self.assertEqual(list(out.parent.iterdir()), [])
            parts[0]["name"] = "../unsafe"
            manifest.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "Invalid part"):
                reassemble(manifest, out, digest)


class DataTests(unittest.TestCase):
    def test_disjoint_splits_and_benchmark_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = root / "bench"
            (bench / "audio").mkdir(parents=True)
            rows = []
            for i in range(1000):
                wav = bench / "audio" / f"clip{i}.wav"
                write_wav(wav, struct.pack("<h", i + 1) * 1600)
                rows.append({"id": f"clip{i}", "sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
                             "source": "es" if i < 500 else "en", "text": f"reservada {i}", "duration_ms": 100})
            (bench / "manifest.json").write_text(json.dumps(rows))
            cv = root / "cv"
            (cv / "clips").mkdir(parents=True)
            fields = ["client_id","path","sentence","up_votes","down_votes"]
            examples = {
                "test":[("test-speaker","t.mp3","prueba"),("test-speaker","t2.mp3","prueba extra")],
                "dev":[("dev-speaker","d.mp3","validación"),("test-speaker","d2.mp3","otra cosa")],
                "train":[("a","a.mp3","entrenamiento"),("b","b.mp3","otra frase"),
                         ("c","c.mp3","¡PRUEBA!"),("dev-speaker","dd.mp3","otra"),
                         ("x","xx.mp3","reservada 2"),("z","zz.mp3","audio duplicado"),
                         ("a","a2.mp3","entrenamiento adicional")],
            }
            pcms = {}
            for split, items in examples.items():
                with (cv/f"{split}.tsv").open("w",newline="",encoding="utf-8") as f:
                    writer=csv.DictWriter(f,fieldnames=fields,delimiter="\t")
                    writer.writeheader()
                    for speaker,name,sentence in items:
                        (cv/"clips"/name).touch()
                        pcms[name] = struct.pack("<h", 2000 + len(pcms)) * 1600
                        writer.writerow(dict(client_id=speaker,path=name,sentence=sentence,up_votes=2,down_votes=0))
            pcms["zz.mp3"] = struct.pack("<h", 1)*1600  # exact PCM from heldout
            out=root/"prepared"
            report=prepare_cv(cv,bench,out,decoder=lambda p: pcms[p.name])
            self.assertEqual([report["splits"][s]["clips"] for s in ("train","dev","test")],[3,1,2])
            self.assertEqual(report["discarded"]["train:duplicate-pcm"],1)
            self.assertEqual(report["discarded"]["train:text-speaker-path-overlap"],3)
            self.assertEqual(report["discarded"]["dev:text-speaker-path-overlap"],1)
            train=read_jsonl(out/"manifests/train-full.jsonl")
            self.assertEqual(stage_fingerprint(train), report["stages"]["full"]["sha256"])
            self.assertEqual(len(list(cv_clips(out/"manifests/test.jsonl"))),2)
            self.assertNotIn("test-speaker",json.dumps(report))

    def test_nested_speaker_balanced_arm(self):
        rows=[dict(speaker=s,audio=f"{s}{i}",samples=16000*3600) for s in ("a","b","c") for i in range(3)]
        ordered=round_robin(rows)
        self.assertEqual(len({r["speaker"] for r in ordered[:3]}),3)
        self.assertEqual(ordered,round_robin(list(reversed(rows))))
        self.assertEqual(prefix_budget(ordered,1),ordered[:1])
        self.assertEqual(prefix_budget(ordered,4),ordered[:4])

    def test_training_budget_requires_full_pass(self):
        with self.assertRaisesRegex(ValueError, "one full epoch"):
            training_budget(9903, 4, 2, 1000, 100)
        steps, cap, patience = training_budget(9903, 4, 2, 5000, 100)
        self.assertEqual((steps, cap), (2476, 4952))
        self.assertGreaterEqual(patience * 100, steps)

    def test_exact_dev_tail(self):
        dev=[{"samples":1601},{"samples":93015},{"samples":32001}]
        threshold=exact_dev_hours(dev)*3600*16000
        self.assertGreater(threshold,sum(x["samples"] for x in dev[1:]))
        self.assertLess(threshold,sum(x["samples"] for x in dev))


class EvaluationTests(unittest.TestCase):
    def test_gate_preserves_baseline_if_missing_utterances(self):
        base={"n":20,"nonempty":20,"errors":0,"wer_pct":15,"reference_words":200}
        reports={"baseline":base,"1h":dict(base,wer_pct=8,nonempty=19),"4h":dict(base,wer_pct=12)}
        self.assertEqual(select_dev(reports),"4h")
        self.assertEqual(select_dev({"baseline":base,"1h":dict(base,wer_pct=15)}),"baseline")
        self.assertRaises(ValueError,select_dev,{"baseline":dict(base,errors=1)})
        self.assertRaises(ValueError,select_dev,{"baseline":base,"4h":dict(base,n=19)})

    def test_colab_notebook_is_valid_python_and_no_outputs(self):
        notebook=json.loads((Path(__file__).resolve().parents[1]/"notebooks/voxbridge_rioplatense_training.ipynb").read_text())
        self.assertEqual(notebook["nbformat"],4)
        self.assertEqual(len({c["id"] for c in notebook["cells"]}),len(notebook["cells"]))
        for cell in notebook["cells"]:
            if cell["cell_type"]=="code":
                ast.parse("".join(cell["source"]))
                self.assertEqual(cell["outputs"],[])
                self.assertIsNone(cell["execution_count"])


if __name__ == "__main__":
    unittest.main()
