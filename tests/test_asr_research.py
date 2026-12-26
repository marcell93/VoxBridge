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
        # Positive control with KNOWN frame alignments, not a claim that any
        # experimental CTC regime can learn real speech. Unlike the real
        # probe, the synthetic target construction provides exact timings.
        torch.set_num_threads(2)
        torch.manual_seed(7)
        model = make_model(32)
        opt = torch.optim.AdamW(model.parameters(), lr=.005)
        x = torch.zeros(20,64); x[:10,0] = 8; x[10:,1] = 8
        y = torch.zeros(20,64); y[:10,2] = 8; y[10:,3] = 8
        features = torch.stack([x,y])
        targets = torch.tensor([[3]*10+[4]*10,[5]*10+[6]*10])
        logits, _ = model(features)
        initial = torch.nn.functional.cross_entropy(logits.flatten(0,1),targets.flatten()).item()
        for _ in range(160):
            opt.zero_grad(set_to_none=True)
            logits, _ = model(features)
            val = torch.nn.functional.cross_entropy(logits.flatten(0,1),targets.flatten())
            val.backward()
            opt.step()
        with torch.no_grad():
            logits,_ = model(features)
            final=torch.nn.functional.cross_entropy(logits.flatten(0,1),targets.flatten()).item()
        self.assertLess(final, initial*.10)
        for got, expected in zip(logits.argmax(-1).tolist(),targets.tolist()):
            self.assertEqual(ctc_append(got)[0], ctc_append(expected)[0])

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
