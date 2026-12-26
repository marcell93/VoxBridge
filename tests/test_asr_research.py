"""Synthetic unit checks for learnability, leakage and public report boundaries."""
import json
from pathlib import Path
import sys
import tempfile
import time
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import asr_research as lab
import scratch_learning_probe as scratch
from rioplatense_scratch import ctc_append, labels, make_model
from train_rioplatense import stage_fingerprint


class ResearchTests(unittest.TestCase):
    def test_normalized_frontend_stream_parity(self):
        pcm = np.random.default_rng(42).integers(-2000, 2000, 3200, dtype=np.int16).astype("<i2").tobytes()
        expected = scratch.NormalizedFramer().push(pcm)
        streamed = scratch.NormalizedFramer()
        actual = np.concatenate([streamed.push(pcm[i:i+306]) for i in range(0, len(pcm), 306)])
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
        self.assertTrue(np.isfinite(scratch.NormalizedFramer().push(bytes(3200))).all())

    def test_uniform_path_never_loses_repeated_symbols(self):
        target = labels("casa silla")
        for frames in (len(target)+1, 100):
            path = scratch.uniform_path(target, frames)
            self.assertEqual(ctc_append(path.tolist())[0], "casa silla")
            self.assertEqual(len(path), frames)
        with self.assertRaises(ValueError):
            scratch.uniform_path([2,2], 2)

    def test_all_objectives_have_finite_gradient(self):
        torch.set_num_threads(2)
        examples = [(torch.randn(40,64), torch.tensor(labels("hola"))) for _ in range(2)]
        for variant in scratch.VARIANTS:
            for epoch in (1, 25):
                model = make_model(16)
                val = scratch.objective(model, examples, variant, epoch)
                self.assertTrue(torch.isfinite(val))
                val.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_synthetic_overfit_control(self):
        # Speech-independent numeric sanity: the optimizer can fit two known
        # distinct sequences. This test is not an accuracy claim on real audio.
        torch.set_num_threads(2)
        torch.manual_seed(7)
        model = make_model(32)
        opt = torch.optim.AdamW(model.parameters(), lr=.01)
        x = torch.zeros(20,64); x[:10,0] = 1; x[10:,1] = 1
        y = torch.zeros(20,64); y[:10,2] = 1; y[10:,3] = 1
        batch = [(x, torch.tensor([3,4])), (y, torch.tensor([5,6]))]
        start = float(scratch.objective(model, batch, "normalized-ctc", 25).detach())
        for epoch in range(1, 81):
            scratch.epoch_step(model, opt, batch, "normalized-warmup", epoch, 2, time.monotonic()+10)
        end = float(scratch.objective(model, batch, "normalized-ctc", 25).detach())
        self.assertLess(end, start*.15)
        for feature, target in batch:
            with torch.no_grad():
                logits, _ = model(feature.unsqueeze(0))
            self.assertEqual(ctc_append(logits.argmax(-1)[0].tolist())[0], ctc_append(target.tolist())[0])

    def test_teacher_filters_and_cap(self):
        ref = "hoy vamos a probar una nueva versión"
        good = "hoy vamos a probar una otra versión"
        self.assertTrue(lab.choose_target(ref, good)[1])
        for bad in ("hoy no vamos a probar una nueva versión", "", ref, "esto es distinto"):
            self.assertEqual(lab.choose_target(ref, bad), (ref, False))
        self.assertFalse(lab.choose_target("hay 5 cosas para hacer hoy", "hay 6 cosas para hacer hoy")[1])
        rows = [{"audio": str(i), "text": ref} for i in range(8)]
        result, counts = lab.distilled_rows(rows, [good]*8)
        self.assertEqual(counts["teacher_targets_used"], 2)
        self.assertEqual([r["audio"] for r in result], [r["audio"] for r in rows])
        self.assertEqual(rows[0]["text"], ref)
        self.assertEqual(counts["human_targets_retained"], 6)

    def test_distilled_manifest_preserves_dev(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)/"original"; subset=Path(tmp)/"distilled"
            (data/"manifests").mkdir(parents=True)
            train = [{"audio": f"/tmp/t{i}.wav", "text":"hoy vamos a probar una nueva versión"} for i in range(4)]
            dev = [{"audio": "/tmp/d.wav", "text": "no tocar"}]
            reports = {"stages":{"1h":{"sha256":stage_fingerprint(train)}},
                       "splits":{"dev":{"sha256":stage_fingerprint(dev)}}}
            for name, rows in (("train-1h",train),("dev",dev)):
                (data/"manifests"/f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
            (data/"data-report.json").write_text(json.dumps(reports))
            original = (data/"manifests/train-1h.jsonl").read_bytes()
            lab.distillation_manifest(data,subset,["hoy vamos a probar una otra versión"]*4)
            self.assertEqual((data/"manifests/train-1h.jsonl").read_bytes(), original)
            self.assertEqual((data/"manifests/dev.jsonl").read_bytes(), (subset/"manifests/dev.jsonl").read_bytes())
            new=json.loads((subset/"data-report.json").read_text())
            self.assertEqual(new["splits"], reports["splits"])
            self.assertNotEqual(new["stages"], reports["stages"])

    def test_aggregate_whitelist_and_gate(self):
        m={"n":16,"nonempty":16,"errors":0,"wer_pct":7.,"critical_lexical_mismatches":0,
           "final_within_700ms":16,"rtf_p95":.1,"compute_ms":{"p95_ms":10.,"text":"do not export"},
           "first_final_after_clip_ms":{"p95_ms":620.}, "text":"private"}
        result=lab.aggregate(m)
        self.assertEqual(result["p95_compute_ms"],10.)
        self.assertNotIn("private",json.dumps(result))
        self.assertNotIn("do not export",json.dumps(result))
        self.assertTrue(scratch.passed({"n":16,"nonempty":16,"wer_pct":30,"cer_pct":10}))
        self.assertFalse(scratch.passed({"n":16,"nonempty":15,"wer_pct":7,"cer_pct":1}))
        self.assertFalse(scratch.passed({"n":16,"nonempty":16,"wer_pct":99,"cer_pct":50}))


if __name__ == "__main__":
    unittest.main()
