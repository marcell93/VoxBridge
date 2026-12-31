#!/usr/bin/env python3
"""Train Spanish streaming LoRA arms using Moonshine's official trainer.

Use its fit_adapter API so the published dev split (not a random tail of
training speakers) drives early stopping. No English replay/normalizer.
Checkpoints are independent, with resumable completed arms and pinned base.
"""
from __future__ import annotations

import argparse
from importlib.metadata import version
import hashlib
import json
import math
from pathlib import Path
import os
import tempfile
import random
import time
import wave

SEED = 20261223
RATE = 16000
BASES = {size: f"moonshine-ai/moonshine-streaming-{size}-es" for size in ("tiny", "small")}


def read_jsonl(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows or any(not r.get("text") or not r.get("audio") for r in rows):
        raise ValueError(f"Invalid or empty dataset: {path.name}")
    return rows


def augment_pcm(pcm, index):
    """Deterministic train-only PCM perturbation; never modifies references or dev.
    
    40% of clips receive gain, simulated channel smoothing, or low-level noise.
    Duration is unchanged so the original train/dev boundaries remain exact.
    """
    import numpy as np
    rng = np.random.default_rng(SEED + index)
    if rng.random() >= .4:
        return pcm, False
    x = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
    if rng.random() < .5:
        x = np.convolve(x, np.array([.2,.6,.2],dtype=np.float32), mode="same")
    x *= rng.uniform(.65, 1.25)
    rms = np.sqrt(np.mean(x*x))
    if rms > 0:
        snr = rng.uniform(18, 32)
        x += rng.normal(0, rms * 10**(-snr/20), size=len(x))
    return np.clip(np.rint(x), -32768, 32767).astype("<i2").tobytes(), True


def cache_rows(rows, processor, dest, *, augment_train_count=0):
    import numpy as np
    from moonshine_voice.lora import encode_text

    entries, offset = [], 0
    with dest.open("wb") as f:
        for index, row in enumerate(rows):
            with wave.open(row["audio"], "rb") as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth(), wav.getcomptype()) != (RATE, 1, 2, "NONE"):
                    raise ValueError("Non-PCM16 training input")
                pcm = wav.readframes(wav.getnframes())
                samples = wav.getnframes()
            if len(pcm) != 2 * samples or not 1600 <= samples <= 25 * RATE:
                raise ValueError("Invalid source frames")
            tokens = encode_text(processor, row["text"])
            if len(tokens) > 512:
                raise ValueError("Transcript exceeds safe token cap")
            # Default path preserves PCM exactly. Only an explicit research
            # arm may augment verified TRAIN rows; dev is byte-identical.
            changed = False
            if index < augment_train_count:
                pcm, changed = augment_pcm(pcm, index)
            f.write(pcm)
            entry = {"offset": offset, "samples": samples, "tokens": tokens}
            if augment_train_count:
                entry["augmented"] = changed
            entries.append(entry)
            offset += samples
    return entries, np.memmap(dest, dtype="<i2", mode="r", shape=(offset,))


def exact_dev_hours(dev):
    # The trainer takes a tail until it crosses the duration threshold.
    # Set the threshold half way through the *first* dev row so float error
    # can neither accidentally include a training clip nor omit a dev clip.
    return (sum(r["samples"] for r in dev) - dev[0]["samples"] / 2) / RATE / 3600


def stage_fingerprint(rows):
    return hashlib.sha256(json.dumps([(Path(r["audio"]).stem, r["text"]) for r in rows],
                      ensure_ascii=False).encode()).hexdigest()


def training_budget(clips, batch, epochs, max_steps, eval_every):
    steps_per_epoch = math.ceil(clips / batch)
    if max_steps < steps_per_epoch:
        raise ValueError(f"Need at least {steps_per_epoch} steps for one full epoch; increase --max-steps or use a larger batch")
    steps = min(max_steps, steps_per_epoch * epochs)
    # Upstream early stopping cannot stop before every training batch has
    # had a chance to run. The best checkpoint may still be step zero.
    patience = max(3, math.ceil(steps_per_epoch / min(eval_every, steps)) + 1)
    return steps_per_epoch, steps, patience


def training_run(args):
    import numpy as np
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoProcessor
    from moonshine_voice.lora import fit_adapter, default_lr
    from moonshine_voice.lora.train import tail_split

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU not enabled. In Colab select Runtime → Change runtime type → GPU.")
    if args.device == "cpu":
        torch.set_num_threads(2)
    random.seed(SEED)
    np.random.seed(SEED)
    if (args.output / "selection.json").exists():
        raise ValueError("Experiment is finalized; use a separate output for new training")
    from local_streaming_asr import tree_hash
    data = json.loads((args.data / "data-report.json").read_text())
    manifests = args.data / "manifests"
    # Private remote jobs receive one verified train/dev-only stage, not
    # the full source corpus or held-out test. Existing notebooks keep the
    # original nested-prefix validation.
    portable = getattr(args, "portable_stage", None)
    full_stage = portable or "full"
    if portable and (args.stages != [portable] or set(data["stages"]) != {portable}
                     or set(data["splits"]) != {"dev"} or data.get("continual")):
        raise ValueError("Portable training requires exactly one verified train/dev stage")
    full = read_jsonl(manifests / f"train-{full_stage}.jsonl")
    dev = read_jsonl(manifests / "dev.jsonl")
    if stage_fingerprint(full) != data["stages"][full_stage]["sha256"]:
        raise ValueError("Full training manifest fingerprint changed")
    if stage_fingerprint(dev) != data["splits"]["dev"]["sha256"]:
        raise ValueError("Dev manifest fingerprint changed")
    if set(r["audio"] for r in full) & set(r["audio"] for r in dev):
        raise ValueError("Train and dev audio overlap")
    labels = list(data["stages"]) if args.stages == ["all"] else args.stages
    if len(set(labels)) != len(labels) or not set(labels).issubset(data["stages"]):
        raise ValueError(f"Available stages: {list(data['stages'])}")

    args.output.mkdir(parents=True, exist_ok=True)
    source = BASES[args.size]
    # Resolve only once and reuse revision on reconnect; don't silently update
    # the pretrained model across experiments.
    config_path = args.output / "base.json"
    if config_path.exists():
        base = json.loads(config_path.read_text())
        if base["repo"] != source or (args.revision and base["revision"] != args.revision):
            raise ValueError("Existing output belongs to another base checkpoint")
        revision = base["revision"]
    else:
        revision = args.revision or HfApi().model_info(source).sha
        config_path.write_text(json.dumps({"repo": source, "revision": revision}, indent=2))
    checkpoint = snapshot_download(repo_id=source, revision=revision,
                                   allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.tiktoken"])
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    # Explicit continuation from independently verified merged weights.
    # The processor always comes from the immutable original base.
    warm = getattr(args, "warm_start", None)
    warm_identity = getattr(args, "warm_identity", None)
    if warm is not None:
        if (not portable or not isinstance(warm_identity, dict) or
            set(warm_identity) != {"archive_sha256", "checkpoint_files", "parent_arm"} or
            not isinstance(warm_identity["archive_sha256"], str) or len(warm_identity["archive_sha256"]) != 64 or
            tree_hash(Path(warm)) != warm_identity["checkpoint_files"] or not (Path(warm)/"config.json").is_file()):
            raise ValueError("Warm-start checkpoint identity mismatch")
    elif warm_identity is not None:
        raise ValueError("Warm-start identity without model")
    training_checkpoint = str(warm) if warm is not None else checkpoint
    args.work.mkdir(parents=True, exist_ok=True)
    research = getattr(args, "research", None)
    if research is not None:
        if (set(research) != {"augment", "lr_scale", "complete_budget"} or
            type(research["augment"]) is not bool or type(research["complete_budget"]) is not bool or
            research["lr_scale"] not in (.25, .5, 1., 2.)):
            raise ValueError("Invalid research recipe")
    entries, blob = cache_rows(full + dev, processor, args.work / "domain.i16",
        augment_train_count=len(full) if research and research["augment"] else 0)
    augmented_flags = [row.pop("augmented", False) for row in entries]
    dev_entries = entries[len(full):]
    packages = {k: version(k) for k in ("moonshine-voice", "torch", "transformers")}
    completed = []
    for label in labels:
        take = read_jsonl(manifests / f"train-{label}.jsonl")
        if take != full[:len(take)] or stage_fingerprint(take) != data["stages"][label]["sha256"]:
            raise ValueError("Training budget no longer matches the deterministic nested prefix")
        domain_rows = entries[:len(take)] + dev_entries
        dev_hours = exact_dev_hours(dev_entries)
        dev_indices, _ = tail_split(domain_rows, dev_hours)
        if set(dev_indices) != set(range(len(take), len(domain_rows))):
            raise RuntimeError("Upstream dev selection changed; refusing to train")
        steps_per_epoch, max_steps, patience = training_budget(
            len(take), args.batch, args.epochs, args.max_steps, args.eval_every)
        lr = default_lr("lora", args.sites)
        if research:
            lr *= research["lr_scale"]
            if research["complete_budget"]:
                patience = max(patience, math.ceil(max_steps / min(args.eval_every, max_steps)) + 1)
        settings = {"base_repo": source, "revision": revision, "stage": label,
                    "stage_sha256": data["stages"][label]["sha256"],
                    "dev_sha256": stage_fingerprint(dev),
                    "benchmark_manifest_sha256": data["benchmark_manifest_sha256"],
                    "seed": SEED, "sites": args.sites, "batch": args.batch,
                    "rank": args.rank, "max_steps": max_steps, "steps_per_epoch": steps_per_epoch,
                    "patience": patience, "device": args.device,
                    "packages": packages, "trainer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "replay": "none (no approved Spanish general replay configured)"}
        if research:
            settings["research"] = {**research, "lr": lr, "epochs_requested": args.epochs,
                "augmented_train_clips": sum(augmented_flags[:len(take)])}
        if warm is not None:
            settings["warm_start"] = warm_identity
        arm = args.output / label
        done = arm / "complete.json"
        if done.exists():
            receipt = json.loads(done.read_text())
            if receipt["settings"] != settings or not (arm / "adapted" / "config.json").exists() or not (arm / "adapter.safetensors").exists() or tree_hash(arm / "adapted") != receipt["checkpoint_files"]:
                raise ValueError(f"Incompatible completed checkpoint: {arm}")
            print(f"Resume: {label} already completed")
            completed.append(receipt)
            continue
        if arm.exists():
            # Don't overwrite partial results silently; preserve them for audit.
            arm.rename(args.output / f"{label}.interrupted-{time.time_ns()}")
        arm.mkdir()
        torch.manual_seed(SEED)
        started = time.monotonic()
        model = fit_adapter(training_checkpoint, processor, {"entries": domain_rows}, blob,
                train_hours=None, dev_hours=dev_hours, replay_ratio=0., rank=args.rank,
                lr=lr, batch_size=args.batch, max_steps=max_steps,
                eval_every=min(args.eval_every, max_steps), patience=patience,
                warmup=min(100, max(1, max_steps // 10)), seed=SEED, device=args.device,
                sites=args.sites, output_dir=arm, tag=f"es-{args.size}-{label}",
                extra_summary=settings)
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()
        summary = json.loads((arm / "summary.json").read_text())
        if not all(math.isfinite(summary[x]) for x in ("baseline_dev_loss", "best_dev_loss")):
            raise ValueError("Nonfinite dev score")
        receipt = {"settings": settings, "train_clips": len(take), "dev_clips": len(dev),
                   "elapsed_seconds": time.monotonic()-started, "summary": summary,
                   "checkpoint_files": tree_hash(arm / "adapted")}
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=arm, delete=False) as tmp:
            json.dump(receipt, tmp, indent=2, allow_nan=False)
            temp_name = tmp.name
        os.replace(temp_name, done)
        completed.append(receipt)
    print(json.dumps([{"stage": r["settings"]["stage"], "hours": r["summary"]["hours_actual"],
                       "dev_loss": r["summary"]["best_dev_loss"], "best_step": r["summary"]["best_step"]}
                      for r in completed], indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--size", choices=tuple(BASES), default="small")
    parser.add_argument("--stages", nargs="+", default=["1h"], choices=("1h","4h","8h","full","all"))
    parser.add_argument("--sites", choices=("decoder","encoder","both"), default="both")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--portable-stage", choices=("1h","4h","8h","full"), help="Verified single-stage train/dev-only input")
    parser.add_argument("--revision", help="Optional explicit immutable Hugging Face model revision")
    parser.add_argument("--device", choices=("cuda","cpu"), default="cuda")
    args = parser.parse_args()
    if not (1 <= args.batch <= 16 and 1 <= args.rank <= 32 and
            1 <= args.max_steps <= 20000 and 1 <= args.epochs <= 10 and args.eval_every >= 1):
        parser.error("Unsafe or invalid training limits")
    training_run(args)

