"""Bounded CPU/GPU domain adaptation of existing Marian weights.

Freeze the full pretrained model except its last decoder block. Select a
checkpoint using dev only, then export through CTranslate2 INT8 for like-for-like
comparison. The input data must be disjoint from all benchmark references.
"""
from __future__ import annotations

import copy
import random
import time
from pathlib import Path

import torch


def adapt(source_dir: Path, output_dir: Path, train, dev, *, steps, batch_size,
          device, seed, lr=2e-5):
    from transformers import MarianMTModel, MarianTokenizer

    torch.manual_seed(seed)
    tok = MarianTokenizer.from_pretrained(str(source_dir), local_files_only=True)
    model = MarianMTModel.from_pretrained(str(source_dir), local_files_only=True).to(device)
    model.requires_grad_(False)
    layer = model.model.decoder.layers[-1]
    layer.requires_grad_(True)
    parameters = [p for p in layer.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr)

    def make_batch(items):
        src = tok([a for a, _ in items], padding=True, return_tensors="pt")
        target = tok(text_target=[b for _, b in items], padding=True, return_tensors="pt")["input_ids"]
        if src["input_ids"].shape[1] > 96 or target.shape[1] > 96:
            raise ValueError("Adaptation sequence exceeds token cap")
        target[target == tok.pad_token_id] = -100
        return {k: v.to(device) for k, v in src.items()}, target.to(device)

    @torch.inference_mode()
    def dev_loss():
        model.eval()
        total, words = 0., 0
        for start in range(0, len(dev), batch_size):
            src, labels = make_batch(dev[start:start+batch_size])
            n = int(labels.ne(-100).sum())
            loss = float(model(**src, labels=labels, use_cache=False).loss)
            if not torch.isfinite(torch.tensor(loss)):
                raise ValueError("Nonfinite dev loss")
            total += loss * n
            words += n
        return total / words

    start = time.perf_counter()
    best_loss = dev_loss()
    best_weights = copy.deepcopy(layer.state_dict())
    history = [{"step": 0, "dev_loss": best_loss}]
    selected = 0
    rng = random.Random(seed)
    for step in range(1, steps + 1):
        selected_batch = rng.sample(train, min(batch_size, len(train)))
        src, labels = make_batch(selected_batch)
        # Keep frozen pretrained dropout disabled; train only the selected block.
        model.eval()
        layer.train()
        loss = model(**src, labels=labels, use_cache=False).loss
        if not bool(torch.isfinite(loss)):
            raise ValueError("Nonfinite adaptation loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.)
        optimizer.step()
        if step % max(1, steps // 2) == 0 or step == steps:
            observed = dev_loss()
            history.append({"step": step, "train_loss": float(loss.detach()), "dev_loss": observed})
            if observed < best_loss:
                best_loss = observed
                best_weights = copy.deepcopy(layer.state_dict())
                selected = step
        print(f"adapted Marian step={step} loss={float(loss.detach()):.4f}", flush=True)
    layer.load_state_dict(best_weights)
    model.eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(output_dir), safe_serialization=True)
    tok.save_pretrained(str(output_dir))
    return {"trainable_parameters": sum(p.numel() for p in parameters),
            "total_parameters": sum(p.numel() for p in model.parameters()),
            "selected_step": selected, "steps": steps, "history": history,
            "train_seconds": time.perf_counter() - start}
