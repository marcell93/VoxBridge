"""Diagnose learnability before spending hours on another random CTC model.

Only training clips enter the memorization probe. A passing probe may unlock
one fresh, bounded 1h pilot; validation is never used as a training target.
All diagnostics are aggregate; don't log audio, labels or weights.
"""
from __future__ import annotations

import random
import time
from contextlib import contextmanager

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from bench_speech import edits, words
from evaluate_rioplatense import cv_clips
from local_streaming_asr import replay, summarize, Update
from rioplatense_scratch import Framer, labels, ctc_append, SEED, batches
import rioplatense_federated as fed
import rioplatense_quality_v3 as v3

VARIANTS = ("alignment-v3", "normalized-ctc", "normalized-warmup")
PROBE_EPOCHS = 180
PROBE_COUNT = 16
WARMUP = 24
BATCH = 4
PILOT_EPOCHS = 16


class NormalizedFramer(Framer):
    """10 ms causal mel frames; per-frame normalization needs no future audio."""
    def push(self, pcm):
        x = super().push(pcm)
        if not len(x):
            return x
        return ((x - x.mean(axis=1, keepdims=True)) /
                np.maximum(x.std(axis=1, keepdims=True), .1)).astype(np.float32)


def framer(variant):
    return v3.QualityFramer() if variant == VARIANTS[0] else NormalizedFramer()


def uniform_path(target, frames):
    """Fixed monotonic training-only warm-up; repeated symbols need a blank."""
    target = [int(x) for x in target]
    if not target or any(x <= 0 for x in target):
        raise ValueError("Invalid target")
    seq = []
    for token in target:
        if seq and seq[-1] == token:
            seq.append(0)
        seq.append(token)
    if frames < len(seq):
        raise ValueError("Infeasible target")
    # Place compulsory CTC symbols in nearly uniform intervals. Include blank
    # frames at edges where possible; no reference text at inference.
    idx = np.minimum(np.arange(frames) * len(seq) // frames, len(seq) - 1)
    return torch.tensor(seq, dtype=torch.long)[torch.from_numpy(idx)]


def objective(model, batch, variant, epoch):
    if variant == VARIANTS[0]:
        return v3.objective(model, batch, "cpu", epoch)
    xs, ys = zip(*batch)
    lens = torch.tensor([len(x) for x in xs], dtype=torch.long)
    tlens = torch.tensor([len(y) for y in ys], dtype=torch.long)
    logits, _ = model(pad_sequence(xs, batch_first=True))
    logp = logits.log_softmax(-1)
    loss = F.ctc_loss(logp.transpose(0, 1), torch.cat(ys), lens, tlens,
                      blank=0, zero_infinity=False)
    if variant == "normalized-warmup" and epoch <= WARMUP:
        # CTC remains active; fade the fixed alignment out to avoid locking
        # the model to approximate timings. No model-derived pseudo alignment.
        aux = torch.stack([F.nll_loss(logp[i, :n], uniform_path(ys[i], n))
                           for i, n in enumerate(lens.tolist())]).mean()
        weight = .5 * (WARMUP + 1 - epoch) / WARMUP
        loss = loss + weight * aux
    return loss


def epoch_step(model, opt, examples, variant, epoch, batch_size, deadline):
    model.train()
    total = 0.
    for batch in batches(examples, batch_size, epoch=epoch):
        if time.monotonic() >= deadline:
            return None
        opt.zero_grad(set_to_none=True)
        loss = objective(model, batch, variant, epoch)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite CTC objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
        opt.step()
        total += float(loss.detach()) * len(batch)
    return total / len(examples)


class Engine:
    def __init__(self, model, variant):
        self.model, self.variant = model.eval(), variant

    @contextmanager
    def session(self):
        model, variant = self.model, self.variant

        class Session:
            def __init__(self):
                self.framer = framer(variant)
                self.state = None
                self.previous = 0
                self.text = ""

            @torch.inference_mode()
            def push(self, pcm):
                x = self.framer.push(pcm)
                if not len(x):
                    return []
                logits, self.state = model(torch.from_numpy(x).unsqueeze(0), self.state)
                new, self.previous = ctc_append(logits.argmax(-1)[0].tolist(), self.previous)
                self.text += new
                return [Update(partial=self.text.strip())] if new and self.text.strip() else []

            def finish(self):
                text = self.text.strip()
                return ([Update(final=text)] if text else []), text

        yield Session()


def select_subset(clips, count=PROBE_COUNT):
    """Deterministic, feasible and short, with no dev/test lookup."""
    eligible = []
    for sample, pcm in clips:
        y = labels(sample["text"])
        required = len(y) + sum(a == b for a, b in zip(y, y[1:]))
        if 2 * 32000 <= len(pcm) <= 8 * 32000 and len(words(sample["text"])) >= 3:
            if y and 1 not in y and len(framer(VARIANTS[0]).push(pcm)) >= required:
                eligible.append((sample, pcm))
    if len(eligible) < count:
        raise ValueError("Not enough feasible training clips")
    random.Random(SEED).shuffle(eligible)
    return eligible[:count]


def features(clips, variant):
    examples = []
    for sample, pcm in clips:
        x = framer(variant).push(pcm)
        y = labels(sample["text"])
        required = len(y) + sum(a == b for a, b in zip(y, y[1:]))
        if y and len(x) >= required:
            examples.append((torch.from_numpy(x), torch.tensor(y, dtype=torch.long)))
    if not examples:
        raise ValueError("Empty feasible training set")
    return examples


def char_error(rows):
    refs = [" ".join(words(r["sample"]["text"])) for r in rows]
    hyps = [" ".join(words(r.get("text", ""))) for r in rows]
    return round(100 * sum(edits(list(a), list(b)) for a, b in zip(refs, hyps)) /
                 max(1, sum(map(len, refs))), 2)


@torch.inference_mode()
def measure(model, variant, clips):
    model.eval()
    engine = Engine(model, variant)
    rows = [{"sample": sample, **replay(engine, pcm)} for sample, pcm in clips]
    # Direct greedy decode without the replay tail: diagnoses whether the
    # acoustic learner or final silence/streaming path is the limiting factor.
    direct = []
    blanks = frames = 0
    for sample, pcm in clips:
        logits, _ = model(torch.from_numpy(framer(variant).push(pcm)).unsqueeze(0))
        tokens = logits.argmax(-1)[0].tolist()
        blanks += tokens.count(0)
        frames += len(tokens)
        direct.append({"sample": sample, "text": ctc_append(tokens)[0]})
    m = summarize(rows)
    return {"n": m["n"], "wer_pct": m["wer_pct"], "cer_pct": char_error(rows),
            "direct_cer_pct": char_error(direct), "blank_frame_pct": round(100 * blanks / frames, 2),
            "nonempty": m["nonempty"], "critical_lexical_mismatches": m["critical_lexical_mismatches"],
            "p95_compute_ms": m["compute_ms"]["p95_ms"], "final_within_700ms": m["final_within_700ms"]}


def passed(m):
    return m["n"] == PROBE_COUNT and m["nonempty"] == m["n"] and m["cer_pct"] <= 10 and m["wer_pct"] <= 30


def initialized():
    return fed.model_for(v3.initialize(fed.initial()))


def run(data, progress, save_checkpoint, budget_minutes=25):
    train = list(cv_clips(data / "manifests/train-1h.jsonl"))
    subset = select_subset(train)
    deadline = time.monotonic() + budget_minutes * 60
    report = {"probe_clips": len(subset), "probe_audio_seconds": round(sum(len(p) for _,p in subset)/32000, 3),
              "variants": {}, "pilot": None, "not_a_deployment_approval": True}
    for variant in VARIANTS:
        # Separate equally bounded arm; an unlucky slow control cannot consume
        # all the budget reserved for other hypotheses.
        end = min(deadline, time.monotonic() + 5 * 60)
        examples = features(subset, variant)
        if len(examples) != len(subset):
            raise ValueError("Incomparable probe subset")
        model = initialized()
        opt = torch.optim.AdamW(model.parameters(), lr=v3.LR)
        rows = [{"epoch": 0, **measure(model, variant, subset)}]
        started = time.monotonic()
        for e in range(1, PROBE_EPOCHS + 1):
            val = epoch_step(model, opt, examples, variant, e, BATCH, end)
            if val is None:
                break
            if e in (10, 20, 40, 80, 120, 180):
                rows.append({"epoch": e, "loss": val, **measure(model, variant, subset)})
                if passed(rows[-1]):
                    break
        report["variants"][variant] = {"history": rows, "sanity_pass": passed(rows[-1]),
                                       "seconds": round(time.monotonic() - started, 3)}
        progress(report)
    # Only a passing TRAIN-MEMORIZATION gate unlocks a fresh random 1h pilot.
    # Choose using the train probe only; no holdout metric has been consulted.
    eligible = [v for v in VARIANTS if report["variants"][v]["sanity_pass"]]
    if not eligible or time.monotonic() >= deadline:
        return report
    variant = min(eligible, key=lambda v: (report["variants"][v]["history"][-1]["cer_pct"],
                                          report["variants"][v]["history"][-1]["wer_pct"]))
    model = initialized()
    opt = torch.optim.AdamW(model.parameters(), lr=v3.LR)
    examples = features(train, variant)
    dev = list(cv_clips(data / "manifests/dev.jsonl"))
    pilot = {"variant": variant, "train_clips": len(examples), "history": [], "private_readback": False}
    report["pilot"] = pilot
    for e in range(1, PILOT_EPOCHS + 1):
        val = epoch_step(model, opt, examples, variant, e, fed.BATCH, deadline)
        if val is None:
            break
        if e % 4 == 0:
            m = {"epoch": e, "loss": val, **measure(model, variant, dev)}
            save_checkpoint(model, opt, variant, e, m)
            pilot["history"].append(m)
            pilot["private_readback"] = True
            progress(report)
    return report
