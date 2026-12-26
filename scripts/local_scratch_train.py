"""Local CPU-only scratch experiment: causal conv/GRU, staged learnability, resume.

No credentials, downloads, pretrained weights or held-out test. Private
checkpoints and aggregate metrics stay in an explicit local output folder.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from evaluate_rioplatense import cv_clips, json_write
from kaggle_rioplatense_data import safe_extract, restore_input
from local_streaming_asr import replay, summarize, Update, TAIL_MS
from rioplatense_scratch import (Framer, MELS, VOCAB, SEED, labels, ctc_append,
                                 batches, verified_rows, atomic_checkpoint)
from scratch_learning_probe import select_subset, uniform_path, char_error
from scratch_train_notify import notify_training_finished

ARCH = "voxbridge-local-causal-conv-gru-v4"
PHASES = (1, 4, 16)
TAIL = bytes(TAIL_MS * 32)
CACHE_IDENTITY = "data-identity.json"
STABLE_CONFIG_KEYS = ("architecture", "stage", "stage_sha256", "dev_sha256",
                      "hidden", "batch", "seed", "vocab")


def archive_sha256(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def load_verified_data(args) -> tuple[Path, dict]:
    """Reuse extracted train/dev tree beside --output to avoid re-unzipping each resume."""
    cache_root = (args.data_cache or args.output / "verified-data").resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    data_dir = cache_root / "data"
    identity_path = cache_root / CACHE_IDENTITY
    digest = archive_sha256(args.input)
    if identity_path.is_file() and (data_dir / f"manifests/train-{args.stage}.jsonl").is_file():
        stored = json.loads(identity_path.read_text(encoding="utf-8"))
        if (stored.get("stage") == args.stage
                and stored.get("input_archive_sha256") == digest):
            verified_rows(data_dir, args.stage)
            print(f"Using cached verified data at {cache_root}", flush=True)
            return data_dir, {"stage_sha256": stored["stage_sha256"], "dev_sha256": stored["dev_sha256"]}
    bundle = cache_root / "input-bundle"
    if bundle.exists():
        shutil.rmtree(bundle)
    if data_dir.exists():
        shutil.rmtree(data_dir)
    safe_extract(args.input, bundle)
    identity = restore_input(bundle, data_dir, args.stage)
    verified_rows(data_dir, args.stage)
    identity_path.write_text(json.dumps({
        "stage": args.stage,
        "input_archive_sha256": digest,
        "stage_sha256": identity["stage_sha256"],
        "dev_sha256": identity["dev_sha256"],
    }, sort_keys=True), encoding="utf-8")
    print(f"Prepared verified data cache at {cache_root}", flush=True)
    return data_dir, identity


def feature_cache_path(output: Path, key: str, stage_sha: str) -> Path:
    return output / f"features-{key}-{stage_sha[:16]}.pt"


def cached_features(output: Path, key: str, stage_sha: str, clips) -> list:
    path = feature_cache_path(output, key, stage_sha)
    if path.is_file():
        blob = torch.load(path, map_location="cpu", weights_only=True)
        if blob.get("key") == key and blob.get("stage_sha256") == stage_sha:
            return blob["examples"]
    examples = features(clips)
    atomic_checkpoint(path, {"key": key, "stage_sha256": stage_sha, "examples": examples})
    return examples


def should_evaluate(epoch: int, limit: int, interval: int) -> bool:
    return epoch == 1 or epoch % interval == 0 or epoch == limit


def should_checkpoint(epoch: int, limit: int, interval: int, *, evaluated: bool, advanced: bool) -> bool:
    if evaluated or advanced:
        return True
    return interval <= 1 or epoch % interval == 0 or epoch == limit


def merge_checkpoint_config(saved: dict, current: dict) -> None:
    if saved == current:
        return
    stable_saved = {k: saved[k] for k in STABLE_CONFIG_KEYS}
    stable_current = {k: current[k] for k in STABLE_CONFIG_KEYS}
    if stable_saved != stable_current:
        raise ValueError("Checkpoint recipe/data changed; choose a new output directory")
    if saved.get("implementation_sha256") != current["implementation_sha256"]:
        print("Trainer code changed; resuming weights with the current implementation.", flush=True)


class AcousticModel(nn.Module):
    def __init__(self, hidden=128):
        super().__init__()
        self.register_buffer("mean", torch.zeros(MELS))
        self.register_buffer("std", torch.ones(MELS))
        self.conv = nn.Conv1d(MELS, hidden, 5)
        self.norm = nn.LayerNorm(hidden)
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True)
        self.out = nn.Linear(hidden, len(VOCAB))

    def forward(self, x, state=None):
        x = (x - self.mean) / self.std
        if state is None:
            tail = x.new_zeros(x.shape[0], 4, MELS)
            hidden = None
        else:
            tail, hidden = state
        joined = torch.cat((tail, x), dim=1)
        z = self.norm(self.conv(joined.transpose(1, 2)).transpose(1, 2))
        z, hidden = self.gru(F.gelu(z), hidden)
        return self.out(z), (joined[:, -4:], hidden)


def features(clips):
    examples = []
    for sample, pcm in clips:
        f = Framer()
        x = f.push(pcm)
        y = labels(sample["text"])
        required = len(y) + sum(a == b for a, b in zip(y, y[1:]))
        if not y or 1 in y or len(x) < required:
            continue
        active = len(x)
        x = torch.from_numpy(np.concatenate((x, f.push(TAIL))))
        target = torch.tensor(y, dtype=torch.long)
        path = torch.cat((uniform_path(y, active), torch.zeros(len(x)-active, dtype=torch.long)))
        examples.append((x, target, path))
    if not examples:
        raise ValueError("No feasible scratch training examples")
    return examples


def normalise(model, examples):
    frames = torch.cat([x for x, _, _ in examples])
    model.mean.copy_(frames.mean(0))
    model.std.copy_(frames.std(0, unbiased=False).clamp_min(.05))


def objective(model, batch, epoch, probe):
    xs, ys, paths = zip(*batch)
    lens, tlens = torch.tensor([len(x) for x in xs]), torch.tensor([len(y) for y in ys])
    logits, _ = model(pad_sequence(xs, batch_first=True))
    logp = logits.log_softmax(-1)
    # Equal weight per represented class, including explicit trailing blanks.
    # Approximate alignment is a training-only scaffold, not a true alignment.
    aux = []
    for i, path in enumerate(paths):
        freq = torch.bincount(path, minlength=len(VOCAB)).float()
        weights = freq.clamp_min(1).reciprocal()
        aux.append(F.nll_loss(logp[i, :len(path)], path, weight=weights))
    ce = torch.stack(aux).mean()
    if probe and epoch <= 40:
        return ce
    ctc = F.ctc_loss(logp.transpose(0, 1), torch.cat(ys), lens, tlens,
                     blank=0, zero_infinity=False)
    if probe and epoch <= 80:
        weight = (81 - epoch) / 40
        return weight * ce + (1-weight) * ctc
    return ctc + .1 * ce


class Engine:
    def __init__(self, model):
        self.model = model.eval()

    @contextmanager
    def session(self):
        model = self.model
        class Session:
            def __init__(self):
                self.f = Framer()
                self.state = None
                self.previous = 0
                self.text = ""

            @torch.inference_mode()
            def push(self, pcm):
                x = self.f.push(pcm)
                if not len(x):
                    return []
                z, self.state = model(torch.from_numpy(x).unsqueeze(0), self.state)
                new, self.previous = ctc_append(z.argmax(-1)[0].tolist(), self.previous)
                self.text += new
                return [Update(partial=self.text.strip())] if new and self.text.strip() else []

            def finish(self):
                text = self.text.strip()
                return ([Update(final=text)] if text else []), text
        yield Session()


@torch.inference_mode()
def measure(model, clips):
    model.eval()
    engine = Engine(model)
    rows = [{"sample": s, **replay(engine, pcm)} for s, pcm in clips]
    blanks = frames = 0
    for _, pcm in clips:
        x = Framer().push(pcm + TAIL)
        z, _ = model(torch.from_numpy(x).unsqueeze(0))
        ids = z.argmax(-1)[0]
        blanks += int((ids == 0).sum())
        frames += len(ids)
    m = summarize(rows)
    return {"n": m["n"], "nonempty": m["nonempty"], "errors": m["errors"],
            "wer_pct": m["wer_pct"], "cer_pct": char_error(rows),
            "blank_frame_pct": round(100 * blanks / max(1, frames), 2),
            "p95_compute_ms": m["compute_ms"]["p95_ms"],
            "p95_first_final_ms": (m["first_final_after_clip_ms"] or {}).get("p95_ms"),
            "rtf_p95": m["rtf_p95"]}


def passed(m):
    return (m["n"] > 0 and m["nonempty"] == m["n"] and not m["errors"]
            and m["cer_pct"] <= 10 and m["wer_pct"] <= 30)


def run(args, data, identity, deadline):
    train = list(cv_clips(data / f"manifests/train-{args.stage}.jsonl"))
    probe = select_subset(train, 16)
    model = AcousticModel(args.hidden)
    opt = torch.optim.AdamW(model.parameters(), lr=.001)
    path = args.output / "training.pt"
    config = {"architecture": ARCH, "stage": args.stage, "stage_sha256": identity["stage_sha256"],
              "dev_sha256": identity["dev_sha256"], "hidden": args.hidden,
              "batch": args.batch, "seed": SEED, "vocab": list(VOCAB),
              "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    phase, epoch, history, train_seconds = 0, 0, [], 0.
    if path.is_file():
        state = torch.load(path, map_location="cpu", weights_only=True)
        merge_checkpoint_config(state["config"], config)
        config = state["config"] = {**state["config"], "implementation_sha256": config["implementation_sha256"]}
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        phase, epoch, history, train_seconds = (state[k] for k in ("phase", "epoch", "history", "train_seconds"))
    else:
        normalise(model, features(probe))
    def save():
        state = {"config": config, "phase": phase, "epoch": epoch,
                 "history": history, "train_seconds": train_seconds,
                 "model": model.state_dict(), "optimizer": opt.state_dict()}
        atomic_checkpoint(path, state)
        json_write(args.output / "metrics.json", {
            "architecture": ARCH, "phase_index": phase, "epoch": epoch, "history": history,
            "train_seconds": round(train_seconds, 3), "all_probes_passed": phase >= len(PHASES),
            "not_a_deployment_approval": True})
    while phase <= len(PHASES):
        is_probe = phase < len(PHASES)
        if not is_probe and not args.train_after_probe:
            print("All train-only probes passed. Add --train-after-probe to unlock the pilot.", flush=True)
            return
        if not is_probe and epoch >= args.train_epochs:
            print("Pilot epoch target reached.", flush=True)
            return
        if is_probe and epoch >= args.probe_epochs:
            print(f"Probe {PHASES[phase]} stalled. Increase --probe-epochs to resume; do not scale blindly.", flush=True)
            return
        subset = probe[:PHASES[phase]] if is_probe else train
        feat_key = str(PHASES[phase]) if is_probe else "pilot"
        examples = cached_features(args.output, feat_key, identity["stage_sha256"], subset)
        if is_probe and len(examples) != len(subset):
            raise ValueError("Probe has infeasible examples")
        eval_clips = subset if is_probe else list(cv_clips(data / "manifests/dev.jsonl"))
        print(f"Phase {PHASES[phase] if is_probe else 'full-stage'}; usable train clips {len(examples)}/{len(subset)}; epoch {epoch}.", flush=True)
        limit = args.probe_epochs if is_probe else args.train_epochs
        best = min((h["wer_pct"] for h in history if h["phase"] == "pilot"), default=float("inf"))
        while epoch < limit:
            started = time.monotonic()
            total = 0.
            model.train()
            for batch in batches(examples, args.batch, epoch=epoch+1):
                if time.monotonic() >= deadline:
                    print("Time budget reached; restart command to resume last completed epoch.", flush=True)
                    return
                opt.zero_grad(set_to_none=True)
                loss = objective(model, batch, epoch+1, is_probe)
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
                opt.step()
                total += float(loss.detach()) * len(batch)
            train_seconds += time.monotonic() - started
            epoch += 1
            eval_every = args.probe_eval_every if is_probe else args.pilot_eval_every
            evaluate = should_evaluate(epoch, limit, eval_every)
            if evaluate:
                m = measure(model, eval_clips)
                record = {"phase": str(PHASES[phase]) if is_probe else "pilot", "epoch": epoch,
                          "loss": round(total / len(examples), 5), **m}
                history.append(record)
                print(json.dumps(record, allow_nan=False), flush=True)
                if not is_probe and m["wer_pct"] < best:
                    best = m["wer_pct"]
                    atomic_checkpoint(args.output / "best-dev.pt", {"config": config, "model": model.state_dict(), "metrics": record})
                advanced = False
                if is_probe and passed(m):
                    # Advance only after measuring greedy streaming with its real tail.
                    phase += 1
                    epoch = 0
                    opt = torch.optim.AdamW(model.parameters(), lr=.001)
                    advanced = True
                    save()
                    break
            else:
                advanced = False
            # Persist optimizer after complete epochs; less often when --checkpoint-every > 1.
            if should_checkpoint(epoch, limit, args.checkpoint_every,
                                 evaluated=evaluate, advanced=advanced):
                save()
            if time.monotonic() >= deadline:
                print("Time budget reached; resume the same command.", flush=True)
                return
        else:
            break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Private input-{stage}.zip from Drive")
    p.add_argument("--output", type=Path, required=True, help="Private directory outside the repo")
    p.add_argument("--stage", choices=("1h", "4h", "8h", "full"), default="1h")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--probe-epochs", type=int, default=200)
    p.add_argument("--train-epochs", type=int, default=48)
    p.add_argument("--budget-minutes", type=int, default=180)
    p.add_argument("--train-after-probe", action="store_true")
    p.add_argument("--no-notify", action="store_true", help="Skip Windows completion toast")
    p.add_argument("--data-cache", type=Path,
                   help="Persistent verified train/dev tree (default: <output>/verified-data)")
    p.add_argument("--probe-eval-every", type=int, default=5,
                   help="Streaming probe metrics every N epochs (default: 5)")
    p.add_argument("--pilot-eval-every", type=int, default=4,
                   help="Dev metrics every N pilot epochs (default: 4)")
    p.add_argument("--checkpoint-every", type=int, default=1,
                   help="Save training.pt every N epochs (always on eval/pass); default 1")
    args = p.parse_args()
    if min(args.threads, args.hidden, args.batch, args.probe_epochs, args.train_epochs,
           args.budget_minutes, args.probe_eval_every, args.pilot_eval_every, args.checkpoint_every) < 1:
        p.error("All numeric settings must be positive")
    args.output = args.output.resolve()
    if args.output.is_relative_to(Path(__file__).resolve().parents[1]):
        p.error("Use a private output directory outside the repo")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    deadline = time.monotonic() + args.budget_minutes * 60
    notify = not args.no_notify
    exit_reason = None
    try:
        data, identity = load_verified_data(args)
        run(args, data, identity, deadline)
        exit_reason = "completed"
    except KeyboardInterrupt:
        exit_reason = "interrupted"
        print("Stopped. Last completed epoch remains in training.pt; resume the same command.")
    finally:
        if notify and exit_reason and sys.platform == "win32":
            notify_training_finished(args.output, reason=exit_reason)


if __name__ == "__main__":
    main()
