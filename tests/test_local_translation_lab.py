import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from local_translation_data import Pair, evaluate_pairs, generated, validate


class CorpusTests(unittest.TestCase):
    def test_template_families_and_prior_benchmark_are_disjoint(self):
        pairs = generated()
        prior = evaluate_pairs(Path(__file__).resolve().parents[1] / "benchmarks/bilingual-dialogues.tsv")
        validate(pairs, prior)
        self.assertEqual(len(pairs), 1080)
        self.assertEqual(sum(row.split == "train" for row in pairs), 720)
        self.assertEqual(len(prior), 100)

    def test_rejects_same_group_and_normalized_text_leakage(self):
        train = Pair("same", "train", "Hola", "Hello")
        dev = Pair("dev", "dev", "Adiós", "Goodbye")
        test = Pair("test", "test", "Gracias", "Thanks")
        with self.assertRaisesRegex(ValueError, "Group"):
            validate([train, dev, Pair("same", "test", "Más", "More")])
        with self.assertRaisesRegex(ValueError, "sentence"):
            validate([train, dev, test], [Pair("external", "benchmark", "¡HOLA!", "Hi")])

    def test_custom_data_needs_all_splits(self):
        with self.assertRaisesRegex(ValueError, "nonempty"):
            validate([Pair("train", "train", "Hola", "Hello")])


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("sentencepiece"),
                     "optional training environment")
class TrainingTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(2)

    def test_random_student_trains_reloads_and_uses_cached_incremental_decoder(self):
        import torch
        from local_translation_lab import (Student, batch, fit, tokenizer, directed, encode,
                                           EOS, PAD, BOS, UNK)
        train = [p for p in generated() if p.split == "train"][:32]
        dev = [p for p in generated() if p.split == "dev"][:4]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            tok = tokenizer(train, folder, vocab_size=512)
            torch.manual_seed(20261223)
            initial = Student(tok.vocab_size(), 64)
            model, history = fit(directed(train, "es"), directed(dev, "es"), tok,
                                 epochs=2, size=64, batch_size=8,
                                 device=torch.device("cpu"), output=folder / "student.pt")
            self.assertEqual(len(history), 2)
            self.assertTrue(all(torch.isfinite(torch.tensor(row["train_loss"])) for row in history))
            self.assertFalse(torch.equal(initial.encoder.weight_ih_l0, model.encoder.weight_ih_l0))
            # Greedy logits must not emit PAD/BOS/UNK before EOS.
            source = encode(tok, train[0].es).unsqueeze(0)
            tokens, ended = model.greedy(source, max_new=10)
            self.assertFalse(any(t in (PAD, BOS, UNK) for t in tokens[0].tolist()))
            restored = Student(tok.vocab_size(), 64)
            restored.load_state_dict(torch.load(folder / "student.pt", weights_only=True))
            restored.eval()
            self.assertTrue(torch.equal(tokens, restored.greedy(source, max_new=10)[0]))
            # Teacher-forced model output matches incremental decoding on a
            # fixed target prefix (within float tolerance).
            src, target = batch(tok, directed(train[:2], "es"), torch.device("cpu"))
            with torch.inference_mode():
                full = model(src, target[:, :-1])
                mem, hidden, mask = model.encode(src)
                pieces = []
                for i in range(target.shape[1] - 1):
                    states, hidden = model.decoder(model.embedding(target[:, i:i+1]), hidden)
                    pieces.append(model.attend(states, mem, mask))
                self.assertTrue(torch.allclose(full, torch.cat(pieces, dim=1), atol=2e-5))

    def test_sequence_distillation_is_train_only_and_keeps_examples(self):
        from local_translation_lab import pseudo_labels
        class Tok:
            def encode(self, t, out_type=int):
                return [4] * len(t.split())
        class Teacher:
            def many(self, texts):
                return ["teacher answer" for t in texts]
        train = [("uno", "one"), ("dos", "two"), ("tres", "three"), ("cuatro", "four")]
        result, used = pseudo_labels(Teacher(), train, Tok())
        self.assertEqual(used, 2)
        self.assertEqual([p[1] for p in result], ["teacher answer", "two", "teacher answer", "four"])

    def test_quality_metric_and_latency_include_empty_translations(self):
        from local_translation_lab import measure
        result = measure(lambda source: "", [("No", "No"), ("Sí", "Yes")], "en")
        self.assertEqual(result["nonempty"], 0)
        self.assertEqual(result["char_ngram_f1_pct"], 0)
        self.assertEqual(result["timing_ms"]["n"], 2)
        self.assertEqual(result["critical_lexical_matches"], 1)


if __name__ == "__main__":
    unittest.main()
