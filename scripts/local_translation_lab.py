#!/usr/bin/env python3
"""Train a compact from-scratch specialized ES/EN translator, CPU or CUDA.

The student is an attention encoder/decoder with a shared subword vocabulary
and incremental GRU decoding; no pretrained student weights. Optional
sequence distillation uses *local* Marian teacher translations on train only.
The synthetic lab is a plumbing/learning experiment, not a production model.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence
import sentencepiece as spm

import bench_speech as bench
from local_translation_data import evaluate_pairs, generated, load_pairs, normalize, validate

PAD, BOS, EOS, UNK = 0, 1, 2, 3
MAX_TOKENS = 96
SEED = 20261223


class Student(nn.Module):
    def __init__(self, vocab_size, width=96):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, width, padding_idx=PAD)
        self.encoder = nn.GRU(width, width, batch_first=True)
        self.decoder = nn.GRU(width, width, batch_first=True)
        self.combine = nn.Linear(width * 2, width)
        self.projection = nn.Linear(width, vocab_size)

    def encode(self, source):
        lengths = source.ne(PAD).sum(1).cpu()
        packed = pack_padded_sequence(self.embedding(source), lengths, batch_first=True,
                                      enforce_sorted=False)
        outputs, hidden = self.encoder(packed)
        outputs, _ = pad_packed_sequence(outputs, batch_first=True, total_length=source.shape[1])
        return outputs, hidden, source.eq(PAD)

    def attend(self, states, memory, mask):
        scores = torch.bmm(states, memory.transpose(1, 2)) / math.sqrt(memory.shape[-1])
        weights = scores.masked_fill(mask.unsqueeze(1), float("-inf")).softmax(-1)
        context = torch.bmm(weights, memory)
        return self.projection(torch.tanh(self.combine(torch.cat((states, context), dim=-1))))

    def forward(self, source, decoder_in):
        memory, hidden, mask = self.encode(source)
        states, _ = self.decoder(self.embedding(decoder_in), hidden)
        return self.attend(states, memory, mask)

    @torch.inference_mode()
    def greedy(self, source, max_new=MAX_TOKENS):
        # Encode once, then retain decoder state instead of reprocessing prefix.
        memory, hidden, mask = self.encode(source)
        token = source.new_full((source.shape[0], 1), BOS)
        ended = torch.zeros(source.shape[0], dtype=torch.bool, device=source.device)
        result = []
        for _ in range(max_new):
            states, hidden = self.decoder(self.embedding(token), hidden)
            logits = self.attend(states, memory, mask)[:, 0, :]
            logits[:, [PAD, BOS, UNK]] = float("-inf")
            next_token = logits.argmax(-1)
            next_token = torch.where(ended, torch.full_like(next_token, PAD), next_token)
            result.append(next_token)
            ended |= next_token.eq(EOS)
            token = next_token.unsqueeze(1)
            if bool(ended.all()):
                break
        return torch.stack(result, dim=1), ended


def tokenizer(train, folder, vocab_size=768):
    # Fit the tokenizer exclusively on human-authored training pairs, shared
    # across supervised and distilled variants. No held-out/teacher targets.
    prefix = str(folder / "student-tokenizer")
    sentences = [text for pair in train for text in (pair.es, pair.en)]
    spm.SentencePieceTrainer.train(sentence_iterator=iter(sentences), model_prefix=prefix,
                                   model_type="bpe", vocab_size=vocab_size,
                                   bos_id=BOS, eos_id=EOS, pad_id=PAD, unk_id=UNK,
                                   byte_fallback=True, hard_vocab_limit=False,
                                   shuffle_input_sentence=False, num_threads=1,
                                   minloglevel=2)
    return spm.SentencePieceProcessor(model_file=prefix + ".model")


def encode(tok, text):
    ids = [BOS] + tok.encode(text, out_type=int) + [EOS]
    if len(ids) > MAX_TOKENS:
        raise ValueError("Text exceeds lab token limit; do not silently truncate")
    return torch.tensor(ids, dtype=torch.long)


def batch(tok, pairs, device):
    source = pad_sequence([encode(tok, a) for a, _ in pairs], batch_first=True, padding_value=PAD)
    target = pad_sequence([encode(tok, b) for _, b in pairs], batch_first=True, padding_value=PAD)
    return source.to(device), target.to(device)


def decode(tok, tokens):
    ids = []
    for token in tokens:
        if token == EOS:
            break
        if token not in (PAD, BOS):
            ids.append(token)
    return tok.decode(ids)


def directed(rows, language):
    target = "en" if language == "es" else "es"
    return [(getattr(p, language), getattr(p, target)) for p in rows]


def fit(train, dev, tok, *, epochs, size, batch_size, device, output, seed=SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    model = Student(tok.vocab_size(), size).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD, reduction="sum")

    def loss(pairs, do_train):
        model.train(do_train)
        total, count = 0., 0
        for i in range(0, len(pairs), batch_size):
            source, target = batch(tok, pairs[i:i+batch_size], device)
            with torch.set_grad_enabled(do_train):
                logits = model(source, target[:, :-1])
                expected = target[:, 1:]
                n = int(expected.ne(PAD).sum())
                summed = loss_fn(logits.reshape(-1, logits.shape[-1]), expected.reshape(-1))
                l = summed / n
                if not bool(torch.isfinite(l)):
                    raise ValueError("Nonfinite training loss")
                if do_train:
                    opt.zero_grad(set_to_none=True)
                    l.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    opt.step()
            total += float(summed.detach())
            count += n
        return total / count

    history, best = [], float("inf")
    for epoch in range(epochs):
        order = list(train)
        random.Random(seed + epoch).shuffle(order)
        training_loss = loss(order, True)
        val_loss = loss(dev, False)
        history.append({"epoch": epoch + 1, "train_loss": training_loss, "dev_loss": val_loss})
        if val_loss < best:
            best = val_loss
            # Save only state tensors + architecture; reload weights_only.
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, output)
        print(f"{output.stem} epoch={epoch + 1} train={training_loss:.4f} dev={val_loss:.4f}", flush=True)
    model.load_state_dict(torch.load(output, map_location=device, weights_only=True))
    return model.eval(), history


class Teacher:
    """Local Apache-2.0 OPUS-MT baseline and offline sequence teacher."""
    def __init__(self, path, threads, quantized_dir):
        from transformers import MarianTokenizer
        import ctranslate2
        from ctranslate2.converters import TransformersConverter
        self.tokenizer = MarianTokenizer.from_pretrained(str(path), local_files_only=True)
        if not quantized_dir.exists():
            TransformersConverter(str(path), low_cpu_mem_usage=False).convert(str(quantized_dir), quantization="int8")
        self.translator = ctranslate2.Translator(str(quantized_dir), device="cpu",
                                                compute_type="int8", intra_threads=threads, inter_threads=1)

    def many(self, texts):
        ids = [self.tokenizer.encode(t) for t in texts]
        if any(len(seq) > MAX_TOKENS for seq in ids):
            raise ValueError("Teacher input exceeds lab token limit")
        tokens = [self.tokenizer.convert_ids_to_tokens(seq) for seq in ids]
        translated = self.translator.translate_batch(tokens, beam_size=1, max_decoding_length=MAX_TOKENS,
                                                     max_input_length=MAX_TOKENS)
        return [self.tokenizer.decode(self.tokenizer.convert_tokens_to_ids(r.hypotheses[0]),
                                      skip_special_tokens=True).strip() if len(r.hypotheses[0]) < MAX_TOKENS else "" for r in translated]

    def one(self, text):
        return self.many([text])[0]


def pseudo_labels(teacher, train, tok):
    # A fixed 50% sequence-label blend retaining the original number of rows
    # and excluding unfit outputs. Same number of updates as supervised.
    mixed, used = [], 0
    for offset in range(0, len(train), 16):
        items = train[offset:offset+16]
        texts = [source for source, _ in items]
        outputs = teacher.many(texts)
        for j, ((source, reference), prediction) in enumerate(zip(items, outputs)):
            if (offset + j) % 2 == 0 and normalize(prediction):
                try:
                    encode(tok, prediction)
                except ValueError:
                    prediction = reference
                else:
                    used += 1
            else:
                prediction = reference
            mixed.append((source, prediction))
    if not used:
        raise ValueError("Teacher produced no usable sequence labels")
    return mixed, used


def char_f1(reference, candidate):
    # Transparent character 1–6 gram F1, not a claim of standard sacreBLEU chrF.
    a, b = normalize(reference), normalize(candidate)
    scores = []
    for n in range(1, 7):
        left = Counter(a[i:i+n] for i in range(max(0, len(a)-n+1)))
        right = Counter(b[i:i+n] for i in range(max(0, len(b)-n+1)))
        total = sum(left.values()) + sum(right.values())
        if total:
            scores.append(2 * sum((left & right).values()) / total)
    return sum(scores) / len(scores) if scores else 0.


def measure(translate, pairs, target_lang):
    neg = {"es": {"no", "nunca", "sin", "tampoco"}, "en": {"no", "not", "never", "without", "t"}}
    records = []
    def critical(text):
        return [w for w in bench.words(text) if w.isdecimal() or w in neg[target_lang]]
    for source, reference in pairs:
        before = time.perf_counter()
        candidate = translate(source)
        elapsed = (time.perf_counter() - before) * 1000
        records.append({"source": source, "reference": reference, "hypothesis": candidate,
                        "time_ms": elapsed, "char_ngram_f1": char_f1(reference, candidate),
                        "exact": normalize(reference) == normalize(candidate),
                        "critical_lexical_match": critical(reference) == critical(candidate)})
    return {"n": len(records), "nonempty": sum(bool(normalize(r["hypothesis"])) for r in records),
            "exact_pct": round(100 * sum(r["exact"] for r in records) / len(records), 2),
            "char_ngram_f1_pct": round(100 * sum(r["char_ngram_f1"] for r in records) / len(records), 2),
            "critical_lexical_matches": sum(r["critical_lexical_match"] for r in records),
            "timing_ms": bench.stats([r["time_ms"] for r in records]), "rows": records}


def student_translate(model, tok, device):
    def infer(text):
        source = encode(tok, text).unsqueeze(0).to(device)
        output, ended = model.greedy(source)
        # A cut-off generation is a failed translation rather than pretending
        # the truncated result is acceptable.
        return decode(tok, output[0].tolist()) if bool(ended[0]) else ""
    return infer


def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "translation-results.json").exists():
        raise ValueError("Choose a fresh output directory for reproducible experiments")
    if args.adapt_steps and args.teacher is None:
        raise ValueError("--adapt-steps requires --teacher")
    if args.dataset and not args.provenance:
        raise ValueError("Custom dataset requires explicit provenance/rights")
    if args.teacher and not args.teacher.is_dir():
        raise ValueError("Teacher must be an explicit local model directory")
    pairs = load_pairs(args.dataset) if args.dataset else generated()
    prior = evaluate_pairs(args.benchmark)
    validate(pairs, prior)
    groups = {split: [p for p in pairs if p.split == split] for split in ("train", "dev", "test")}
    tok = tokenizer(groups["train"], args.output)
    train, dev, test = [directed(groups[split], args.language) for split in ("train", "dev", "test")]
    heldout = directed(prior, args.language)
    target = "en" if args.language == "es" else "es"
    report = {"direction": f"{args.language}-{target}", "seed": SEED,
              "threads": args.threads, "device": args.device,
              "training_data": args.provenance or "original scenario templates; synthetic",
              "data_sha256": hashlib.sha256(json.dumps([p.__dict__ for p in pairs], sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
              "train": len(train), "dev": len(dev), "heldout_synthetic": len(test),
              "heldout_prior": len(heldout), "variants": {}}

    def checkpoint():
        (args.output / "translation-results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")

    def score(name, inference, extra):
        inference(train[0][0])  # excluded warmup
        report["variants"][name] = {**extra, "template_test": measure(inference, test, target),
                                      "prior_benchmark": measure(inference, heldout, target)}
        checkpoint()
        print(name, json.dumps({group: {k: v for k, v in value.items() if k != "rows"}
                                for group, value in report["variants"][name].items()
                                if group in {"template_test", "prior_benchmark"}}), flush=True)

    variants = [("supervised", train, 0)]
    if args.teacher:
        # Resource downloads belong to a separate explicit CI step. No paid APIs.
        from local_streaming_asr import tree_hash
        report["teacher_files"] = tree_hash(args.teacher)
        teacher_fingerprint = hashlib.sha256(json.dumps(report["teacher_files"], sort_keys=True).encode()).hexdigest()[:16]
        teacher = Teacher(args.teacher, args.threads, args.output / ("teacher-int8-" + teacher_fingerprint))
        score("teacher-int8", teacher.one, {"model": "OPUS-MT", "quantization": "int8"})
        mixed, used = pseudo_labels(teacher, train, tok)
        variants.append(("distilled", mixed, used))
    for name, training, used in variants:
        output = args.output / (name + ".pt")
        start = time.perf_counter()
        model, history = fit(training, dev, tok, epochs=args.epochs, size=args.width,
                             batch_size=args.batch, device=device, output=output)
        train_seconds = time.perf_counter() - start
        score(name, student_translate(model, tok, device),
              {"weights_bytes": output.stat().st_size,
               "parameters": sum(p.numel() for p in model.parameters()),
               "width": args.width, "vocab": tok.vocab_size(),
               "train_seconds": train_seconds, "teacher_labels": used,
               "loss": history, "initialization": "random"})

    if args.adapt_steps:
        if args.teacher is None:
            raise ValueError("--adapt-steps requires the pretrained local --teacher")
        from local_marian_adapt import adapt
        adapted = args.output / "adapted-marian"
        metrics = adapt(args.teacher, adapted, train, dev, steps=args.adapt_steps,
                        batch_size=min(8, args.batch), device=device, seed=SEED)
        optimized = Teacher(adapted, args.threads, args.output / "adapted-marian-int8")
        score("adapted-teacher-int8", optimized.one, metrics)
        # Test-set decisions are explicitly reported; no auto-deploy.
        prior_base = report["variants"]["teacher-int8"]["prior_benchmark"]
        prior_new = report["variants"]["adapted-teacher-int8"]["prior_benchmark"]
        report["adapted_prior_char_f1_delta_pp"] = round(prior_new["char_ngram_f1_pct"] - prior_base["char_ngram_f1_pct"], 2)
        checkpoint()

    # Store enough metadata to reload the student without Python pickle code.
    (args.output / "student-config.json").write_text(json.dumps({"width": args.width,
                  "vocab": tok.vocab_size(), "language": args.language, "max_tokens": MAX_TOKENS,
                  "architecture": "gru-attention-v1"}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language", choices=("es", "en"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, default=Path("benchmarks/bilingual-dialogues.tsv"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--provenance", help="License/consent for custom dataset; never log private audio/text externally")
    parser.add_argument("--teacher", type=Path, help="Optional local OPUS-MT directory for sequence distillation")
    parser.add_argument("--adapt-steps", type=int, choices=range(0, 101), default=0,
                        help="Optional bounded fine-tuning of the pretrained final decoder block")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, choices=range(1, 101), default=12)
    parser.add_argument("--width", type=int, choices=(64, 96, 128, 192), default=96)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    if not 1 <= args.threads <= 32 or not 1 <= args.batch <= 128:
        parser.error("threads or batch outside bounded range")
    run(args)
