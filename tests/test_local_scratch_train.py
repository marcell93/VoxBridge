"""Synthetic causal parity and loss tests, not remote scratch training."""
from pathlib import Path
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from local_scratch_train import (AcousticModel, objective, passed, features, should_evaluate,
                                 should_checkpoint, merge_checkpoint_config, STABLE_CONFIG_KEYS)
from scratch_train_notify import summary_from_metrics
from rioplatense_scratch import MELS, atomic_checkpoint, labels, ctc_append
from scratch_learning_probe import uniform_path


class LocalScratchTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(123)

    def test_causal_chunk_parity(self):
        model = AcousticModel(16).eval()
        x = torch.randn(1, 47, MELS)
        with torch.no_grad():
            all_frames, _ = model(x)
            blocks, state = [], None
            for chunk in x.split(7, dim=1):
                z, state = model(chunk, state)
                blocks.append(z)
        torch.testing.assert_close(all_frames, torch.cat(blocks, dim=1), rtol=1e-5, atol=1e-6)

    def test_aligned_loss_gradient_and_resume(self):
        model = AcousticModel(16)
        opt = torch.optim.AdamW(model.parameters())
        y = torch.tensor(labels("llama"))
        x = torch.randn(80, MELS)
        path = torch.cat([uniform_path(y, 65), torch.zeros(15, dtype=torch.long)])
        self.assertEqual(ctc_append(path.tolist())[0], "llama")
        for epoch in (1, 60, 81):
            opt.zero_grad()
            loss = objective(model, [(x,y,path)], epoch, True)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()))
            opt.step()
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp)/"train.pt"
            atomic_checkpoint(checkpoint, {"model":model.state_dict(),"optimizer":opt.state_dict()})
            state = torch.load(checkpoint, weights_only=True)
            copy = AcousticModel(16)
            copy.load_state_dict(state["model"])
            torch.testing.assert_close(model(x[None])[0], copy(x[None])[0])

    def test_probe_threshold(self):
        self.assertTrue(passed({"n":4,"nonempty":4,"errors":0,"wer_pct":10,"cer_pct":5}))
        self.assertFalse(passed({"n":4,"nonempty":3,"errors":0,"wer_pct":10,"cer_pct":5}))
        self.assertFalse(passed({"n":4,"nonempty":4,"errors":0,"wer_pct":99,"cer_pct":90}))

    def test_eval_and_checkpoint_schedule(self):
        self.assertTrue(should_evaluate(1, 50, 5))
        self.assertFalse(should_evaluate(3, 50, 5))
        self.assertTrue(should_evaluate(5, 50, 5))
        self.assertTrue(should_evaluate(50, 50, 5))
        self.assertTrue(should_checkpoint(5, 50, 5, evaluated=False, advanced=False))
        self.assertFalse(should_checkpoint(3, 50, 5, evaluated=False, advanced=False))
        self.assertTrue(should_checkpoint(3, 50, 10, evaluated=True, advanced=False))

    def test_resume_allows_trainer_code_change(self):
        saved = {k: f"v-{k}" for k in STABLE_CONFIG_KEYS}
        saved["implementation_sha256"] = "old"
        current = dict(saved)
        current["implementation_sha256"] = "new"
        merge_checkpoint_config(saved, current)

    def test_metrics_notification_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "metrics.json"
            path.write_text('{"phase_index":1,"epoch":3,"history":[{"phase":"4","epoch":3,"wer_pct":25,"cer_pct":8}]}',
                            encoding="utf-8")
            text = summary_from_metrics(path)
            self.assertIn("phase=4", text)
            self.assertIn("WER=25%", text)


if __name__ == "__main__":
    unittest.main()
