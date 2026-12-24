#!/usr/bin/env python3
"""VoxBridge's own Spanish streaming CTC experiment, trained from random weights.

No pretrained model, remote API, language model or test-set access. A causal
two-layer GRU receives 64-band log-mel frames and preserves recurrent and CTC
state across audio chunks. It is an acoustic baseline, not a production model.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import random
import time
import tempfile
import os
import uuid

import numpy as np

from bench_speech import words
from evaluate_rioplatense import configure_cpu, cv_clips, json_write
from local_streaming_asr import Update, replay, summarize
from train_rioplatense import read_jsonl, stage_fingerprint

RATE, WINDOW, HOP, FFT, MELS = 16000, 400, 160, 512, 64
VOCAB = ("<blank>", "<unk>", *" abcdefghijklmnopqrstuvwxyzáéíóúüñ0123456789")
IDS = {char: i for i, char in enumerate(VOCAB)}
SEED = 20261223
ARCH = "voxbridge-causal-gru-ctc-v1"


def labels(text):
    return [IDS.get(char, 1) for char in " ".join(words(text))]


def ctc_append(ids, previous=0):
    chars = []
    for token in ids:
        if token != 0 and token != previous:
            chars.append(VOCAB[token] if token != 1 else "�")
        previous = token
    return "".join(chars), previous


def mel_filters():
    m = np.linspace(0, 2595 * np.log10(1 + (RATE / 2) / 700), MELS + 2)
    edges = 700 * (10 ** (m / 2595) - 1)
    freq = np.fft.rfftfreq(FFT, 1 / RATE)
    return np.stack([np.maximum(0, np.minimum((freq - a) / (b - a),
                        (c - freq) / (c - b))) for a, b, c in zip(edges, edges[1:], edges[2:])],
                    axis=1).astype(np.float32)


FILTERS = mel_filters()
WIN = np.hanning(WINDOW).astype(np.float32)


class Framer:
    """No centered windows/future samples; retain only the overlapping tail."""
    def __init__(self):
        self.buffer = np.empty(0, dtype=np.float32)

    def push(self, pcm):
        block = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
        audio = np.concatenate((self.buffer, block))
        if len(audio) < WINDOW:
            self.buffer = audio
            return np.empty((0, MELS), dtype=np.float32)
        windows = np.lib.stride_tricks.sliding_window_view(audio, WINDOW)[::HOP]
        power = np.abs(np.fft.rfft(windows * WIN, n=FFT, axis=1)) ** 2
        features = (np.log(np.maximum(power @ FILTERS, 1e-10)) / 10).astype(np.float32)
        self.buffer = audio[len(windows) * HOP:].copy()
        return features


def make_model(hidden=128):
    import torch
    from torch import nn

    class AcousticModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(MELS, hidden)
            self.recurrent = nn.GRU(hidden, hidden, num_layers=2, batch_first=True)
            self.output = nn.Linear(hidden, len(VOCAB))

        def forward(self, features, state=None):
            x, state = self.recurrent(torch.relu(self.proj(features)), state)
            return self.output(x), state

    return AcousticModel()


class ScratchEngine:
    def __init__(self, model):
        self.model = model.eval()

    @contextmanager
    def session(self):
        import torch
        model = self.model

        class Session:
            def __init__(self):
                self.framer = Framer()
                self.state = None
                self.previous = 0
                self.text = ""

            @torch.inference_mode()
            def push(self, pcm):
                features = self.framer.push(pcm)
                if not len(features):
                    return []
                logits, self.state = model(torch.from_numpy(features).unsqueeze(0), self.state)
                token_ids = logits.argmax(-1)[0].tolist()
                new, self.previous = ctc_append(token_ids, self.previous)
                self.text += new
                return [Update(partial=self.text.strip())] if new and self.text.strip() else []

            def finish(self):
                text = self.text.strip()
                # This acoustic baseline has no learned endpoint detector.
                return ([Update(final=text)] if text else []), text

        yield Session()


def verified_rows(data, stage):
    report = json.loads((data / "data-report.json").read_text())
    manifests = data / "manifests"
    train = read_jsonl(manifests / f"train-{stage}.jsonl")
    dev = read_jsonl(manifests / "dev.jsonl")
    if (stage_fingerprint(train) != report["stages"][stage]["sha256"] or
            stage_fingerprint(dev) != report["splits"]["dev"]["sha256"]):
        raise ValueError("Prepared manifest fingerprint mismatch")
    if {Path(r["audio"]).stem for r in train} & {Path(r["audio"]).stem for r in dev}:
        raise ValueError("Train/dev clip overlap")
    return report


def prepare_features(manifest):
    import torch
    examples, impossible, unknown = [], 0, 0
    seconds = 0.
    for sample, pcm in cv_clips(manifest):
        features = Framer().push(pcm)
        target = labels(sample["text"])
        required = len(target) + sum(a == b for a, b in zip(target, target[1:]))
        if not target or len(features) < required:
            impossible += 1
            continue
        unknown += target.count(1)
        seconds += len(pcm) / (2 * RATE)
        examples.append((torch.from_numpy(features), torch.tensor(target, dtype=torch.long)))
    if not examples:
        raise ValueError("No feasible CTC training examples")
    return examples, {"clips": len(examples), "excluded_ctc_infeasible": impossible,
                      "unknown_characters": unknown, "audio_hours": seconds / 3600}


def batches(examples, count, *, epoch=None):
    order = list(range(len(examples)))
    if epoch is not None:
        random.Random(SEED + epoch).shuffle(order)
    for start in range(0, len(order), count):
        yield [examples[i] for i in order[start:start + count]]


def ctc_loss(model, batch, device):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
    target_lengths = torch.tensor([len(y) for y in ys], dtype=torch.long)
    logits, _ = model(pad_sequence(xs, batch_first=True).to(device))
    return torch.nn.functional.ctc_loss(logits.log_softmax(-1).transpose(0, 1),
               torch.cat(ys).to(device), lengths, target_lengths, blank=0, zero_infinity=False)


def atomic_checkpoint(path, state):
    import torch
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        name = f.name
    try:
        torch.save(state, name)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.remove(name)


def settings_for(args, report):
    return {"architecture": ARCH, "stage": args.stage, "stage_sha256": report["stages"][args.stage]["sha256"],
            "dev_sha256": report["splits"]["dev"]["sha256"],
            "benchmark_manifest_sha256": report["benchmark_manifest_sha256"], "hidden": args.hidden,
            "batch": args.batch, "seed": SEED, "lr": 0.001, "vocab": list(VOCAB),
            "trainer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def train(args, report):
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime before training")
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output / "training.pt"
    settings = settings_for(args, report)
    model = make_model(args.hidden).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=settings["lr"])
    state = None
    if checkpoint.is_file():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["settings"] != settings:
            raise ValueError("Different scratch settings; use a separate experiment folder")
        model.load_state_dict(state["current"])
        opt.load_state_dict(state["optimizer"])
    completed = state["epoch"] if state else 0
    if completed >= args.epochs:
        print(f"Already completed {completed} epochs; raise the epoch target to continue.")
        return
    deadline = time.monotonic() + args.budget_minutes * 60
    train_rows, train_counts = prepare_features(args.data / "manifests" / f"train-{args.stage}.jsonl")
    dev_rows, dev_counts = prepare_features(args.data / "manifests/dev.jsonl")
    best_loss = state["best_loss"] if state else float("inf")
    best_weights = state["best"] if state else None
    best_epoch = state["best_epoch"] if state else 0
    history = state["history"] if state else []
    for epoch in range(completed + 1, args.epochs + 1):
        if time.monotonic() >= deadline:
            break
        started = time.monotonic()
        torch.manual_seed(SEED + epoch)
        model.train()
        total, n = 0., 0
        for batch in batches(train_rows, args.batch, epoch=epoch):
            opt.zero_grad(set_to_none=True)
            loss = ctc_loss(model, batch, args.device)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite CTC loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            total += loss.item() * len(batch)
            n += len(batch)
        # Epoch is the restart boundary: no optimizer state is silently lost
        # after a completed epoch. Never select on the held-out test set.
        model.eval()
        with torch.inference_mode():
            dev_loss = sum(ctc_loss(model, b, args.device).item() * len(b)
                           for b in batches(dev_rows, args.batch)) / len(dev_rows)
        if not math.isfinite(dev_loss):
            raise RuntimeError("Nonfinite dev loss")
        if dev_loss < best_loss:
            best_loss, best_epoch = dev_loss, epoch
            best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append({"epoch": epoch, "train_loss": total / n, "dev_loss": dev_loss,
                        "elapsed_seconds": time.monotonic() - started, "device": args.device,
                        "hardware": torch.cuda.get_device_name(0) if args.device == "cuda" else "CPU"})
        state = {"settings": settings, "epoch": epoch, "current": model.state_dict(),
                 "optimizer": opt.state_dict(), "best": best_weights, "best_epoch": best_epoch,
                 "best_loss": best_loss, "history": history,
                 "train_counts": train_counts, "dev_ctc_counts": dev_counts}
        atomic_checkpoint(checkpoint, state)
        summary = {"architecture": ARCH, "settings": settings, "epoch": epoch,
                   "best_epoch": best_epoch, "best_loss": best_loss, "history": history,
                   "train_counts": train_counts, "dev_ctc_counts": dev_counts,
                   "gpu_or_cpu": args.device, "parameters": sum(p.numel() for p in model.parameters()),
                   "train_epoch_seconds": sum(r["elapsed_seconds"] for r in history),
                   "checkpoint_sha256": file_hash(checkpoint)}
        json_write(args.output / "training-summary.json", summary)
        print(json.dumps(history[-1]), flush=True)
    print("Training phase ended; switch to CPU evaluation.")


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_scratch(output, report, stage):
    import torch
    checkpoint = output / "training.pt"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    s = state["settings"]
    if (s["architecture"] != ARCH or s["stage"] != stage or
            s["stage_sha256"] != report["stages"][stage]["sha256"] or
            s["dev_sha256"] != report["splits"]["dev"]["sha256"] or
            s["benchmark_manifest_sha256"] != report["benchmark_manifest_sha256"] or
            s["vocab"] != list(VOCAB)):
        raise ValueError("Scratch checkpoint identity mismatch")
    model = make_model(s["hidden"])
    model.load_state_dict(state["best"])
    identity = {"architecture": ARCH, "checkpoint_sha256": file_hash(checkpoint),
                "best_epoch": state["best_epoch"], "parameters": sum(p.numel() for p in model.parameters()),
                "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
                "train_hours": state["train_counts"]["audio_hours"],
                "train_epoch_seconds": sum(r["elapsed_seconds"] for r in state["history"])}
    return ScratchEngine(model), identity


def score(engine, clips):
    rows = []
    replay(engine, bytes(RATE))
    for sample, pcm in clips:
        try:
            result = replay(engine, pcm)
        except Exception as exc:
            result = {"text": "", "error": type(exc).__name__}
        rows.append({"sample": sample, **result})
    return summarize(rows)


def evaluate(args, report):
    import torch
    configure_cpu(args.threads)
    torch.set_num_threads(args.threads)
    engine, identity = load_scratch(args.output, report, args.stage)
    groups = {"common-voice-dev": list(cv_clips(args.data / "manifests/dev.jsonl"))}
    if report.get("continual"):
        path = args.data / "manifests/continual-dev.jsonl"
        if stage_fingerprint(read_jsonl(path)) != report["continual"]["dev"]["sha256"]:
            raise ValueError("Conversation dev changed")
        groups["conversation-dev"] = list(cv_clips(path))
    result = {"identity": identity, "threads": args.threads, "not_a_deployment_approval": True,
              "dev": {name: score(engine, clips) for name, clips in groups.items()}}
    dest = args.output / ("dev-" + uuid.uuid4().hex + ".json")
    json_write(dest, result)
    print(json.dumps(result, indent=2))
    if any(r["errors"] for r in result["dev"].values()):
        raise RuntimeError("Scratch replay errors")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("plan", "train", "evaluate"), required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--stage", choices=("1h", "4h", "8h", "full"), default="1h")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--budget-minutes", type=int, default=180)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--threads", type=int, default=2)
    args = p.parse_args()
    if not (1 <= args.epochs <= 200 and 1 <= args.batch <= 64 and 32 <= args.hidden <= 256
            and 1 <= args.budget_minutes <= 660 and 1 <= args.threads <= 16):
        p.error("Invalid resource limits")
    report = verified_rows(args.data, args.stage)
    if args.mode == "train":
        train(args, report)
    elif args.mode == "evaluate":
        evaluate(args, report)
    else:
        print(json.dumps({"architecture": ARCH, "stage": report["stages"][args.stage],
                          "planned_epochs": args.epochs,
                          "checkpoint_exists": (args.output / "training.pt").is_file(),
                          "estimate_only": True}, indent=2))


if __name__ == "__main__":
    main()
