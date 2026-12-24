"""Versioned CTC quality hypothesis: causal decimation, nonblank regularization,
and short monotonic-alignment warmup. Research only; no forced output or LM."""
from __future__ import annotations

from contextlib import contextmanager
import math
import time
from pathlib import Path

import numpy as np
from rioplatense_scratch import (Framer, RATE, labels, batches, ctc_append,
                                 make_model, atomic_checkpoint, SEED)
from evaluate_rioplatense import cv_clips
from local_streaming_asr import Update

RECIPE = "ctc-coverage-v2"
STRIDE = 2
WARMUP_EPOCHS = 2
LR = .001
MIN_COVERAGE = .95


class QualityFramer(Framer):
    """Select every second causal frame, with phase preserved across chunks."""
    def __init__(self):
        super().__init__()
        self.frames_seen = 0

    def push(self, pcm):
        frames = super().push(pcm)
        offset = (-self.frames_seen) % STRIDE
        self.frames_seen += len(frames)
        return frames[offset::STRIDE].copy()


class QualityEngine:
    def __init__(self, model):
        self.model = model.eval()

    @contextmanager
    def session(self):
        import torch
        model=self.model
        class Session:
            def __init__(self):
                self.framer=QualityFramer()
                self.state=None
                self.previous=0
                self.text=""

            @torch.inference_mode()
            def push(self,pcm):
                features=self.framer.push(pcm)
                if not len(features):
                    return []
                logits,self.state=model(torch.from_numpy(features).unsqueeze(0),self.state)
                new,self.previous=ctc_append(logits.argmax(-1)[0].tolist(),self.previous)
                self.text+=new
                return [Update(partial=self.text.strip())] if new and self.text.strip() else []

            def finish(self):
                text=self.text.strip()
                return ([Update(final=text)] if text else []),text
        yield Session()


def prepare_features(manifest):
    import torch
    examples, impossible, unknown = [], 0, 0
    seconds = 0.
    for sample, pcm in cv_clips(manifest):
        features = QualityFramer().push(pcm)
        target = labels(sample["text"])
        required = len(target) + sum(a == b for a, b in zip(target, target[1:]))
        if not target or len(features) < required:
            impossible += 1
            continue
        unknown += target.count(1)
        seconds += len(pcm)/(2*RATE)
        examples.append((torch.from_numpy(features), torch.tensor(target, dtype=torch.long)))
    if not examples:
        raise ValueError("No feasible quality-recipe examples")
    return examples, {"clips":len(examples), "excluded_ctc_infeasible":impossible,
                      "unknown_characters":unknown, "audio_hours":seconds/3600}


def initialize(weights):
    "Same portable random initialization as v1 except a versioned blank prior."
    result = {k: v.copy() for k,v in weights.items()}
    result["output.bias"][0] = -1.5
    return result


def objective(model, batch, device, epoch):
    """CTC plus bounded occupancy floor; weak alignment only in warmup.

    Uniform token positions are a training hypothesis, not labels for evaluation.
    The CTC target itself is unchanged. Greedy decoding never forces nonblank.
    """
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from torch.nn import functional as F
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
    target_lengths = torch.tensor([len(y) for y in ys], dtype=torch.long)
    logits, _ = model(pad_sequence(xs,batch_first=True).to(device))
    logp = logits.log_softmax(-1)
    ctc = F.ctc_loss(logp.transpose(0,1), torch.cat(ys).to(device),
                     lengths,target_lengths,blank=0,zero_infinity=False)
    # Mask padding. Penalize only insufficient average nonblank probability,
    # scaled by target density; do not suppress legitimate CTC blanks.
    penalties, align = [], []
    for i,(n,m) in enumerate(zip(lengths.tolist(),target_lengths.tolist())):
        mass = (1-logp[i,:n,0].exp()).mean()
        floor = min(.8,1.5*m/n)
        penalties.append(torch.relu(mass.new_tensor(floor)-mass).square())
        if epoch <= WARMUP_EPOCHS:
            indices = ((torch.arange(m,device=device)+.5)*n/m).long()
            align.append(F.nll_loss(logp[i,indices],ys[i].to(device)))
    loss = ctc + .5*torch.stack(penalties).mean()
    if align:
        loss = loss + .5*torch.stack(align).mean()
    return loss


def train_epoch(model, optimizer, examples, batch_size, epoch, device="cpu", deadline=None):
    """One complete reproducible epoch; never persist a partial epoch."""
    import torch
    torch.manual_seed(SEED+epoch)
    model.train()
    total,n=0.,0
    for batch in batches(examples,batch_size,epoch=epoch):
        if deadline is not None and time.monotonic()>=deadline:
            return None
        optimizer.zero_grad(set_to_none=True)
        loss=objective(model,batch,device,epoch)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite quality objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
        total+=float(loss.detach())*len(batch)
        n+=len(batch)
    if n!=len(examples):
        raise ValueError("Incomplete epoch")
    return total/n


def metrics_valid(metrics):
    n=metrics.get("n")
    return (type(n) is int and n>0 and metrics.get("errors")==0
            and type(metrics.get("nonempty")) is int and 0<=metrics["nonempty"]<=n
            and isinstance(metrics.get("wer_pct"),(int,float))
            and math.isfinite(metrics["wer_pct"]) and metrics["wer_pct"]>=0)


def research_eligible(metrics):
    """Prevent blank/high-WER results being called improvements."""
    return (metrics_valid(metrics) and metrics["nonempty"]/metrics["n"]>=MIN_COVERAGE
            and metrics["wer_pct"]<100)


def better(candidate, previous):
    if not research_eligible(candidate):
        return False
    if not research_eligible(previous):
        return True
    return (candidate["wer_pct"]<=previous["wer_pct"]-.1
            and candidate["nonempty"]>=previous["nonempty"]
            and candidate.get("critical_lexical_mismatches",math.inf)
                <= previous.get("critical_lexical_mismatches",-math.inf))


def stop_reason(history, target_epochs):
    if not history:
        return None
    last=history[-1]
    metrics=last["dev"]
    if metrics_valid(metrics) and metrics["wer_pct"]<5 and metrics["nonempty"]==metrics["n"]:
        return "dev-target-review"
    if last["epoch"]>=target_epochs:
        return "epoch-budget"
    # Allow a genuine warmup; stop only after four measured blocks and 16 epochs
    # when neither WER nor coverage improved meaningfully.
    if len(history)>=4 and last["epoch"]>=16:
        old=history[:-3]
        recent=history[-3:]
        if (min(x["dev"]["wer_pct"] for x in recent)>=min(x["dev"]["wer_pct"] for x in old)-.1
            and max(x["dev"]["nonempty"] for x in recent)<=max(x["dev"]["nonempty"] for x in old)):
            return "dev-plateau-review"
    return None


def save_state(path, model, optimizer, settings, epoch, losses, history, best):
    """Durable local optimizer checkpoint; caller persists a private copy."""
    atomic_checkpoint(Path(path), {"settings":settings, "epoch":epoch, "losses":losses,
                      "history":history,"best":best,"current":model.state_dict(),
                      "optimizer":optimizer.state_dict()})


def load_state(path, model, optimizer, settings):
    import torch
    state=torch.load(path,map_location="cpu",weights_only=True)
    if state["settings"]!=settings or type(state["epoch"]) is not int or state["epoch"]<1:
        raise ValueError("Quality checkpoint identity mismatch")
    if len(state["losses"])!=state["epoch"] or not all(math.isfinite(v) for v in state["losses"]):
        raise ValueError("Incomplete checkpoint history")
    model.load_state_dict(state["current"],strict=True)
    optimizer.load_state_dict(state["optimizer"])
    return state
