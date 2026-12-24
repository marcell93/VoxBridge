"""CTC Viterbi-guided research recipe; preserves acoustic/causal inference.

Unlike coverage-v2, retain token-weighted frame supervision throughout
training. Viterbi alignments are inferred from the known transcript, never
used during streaming inference or validation scoring.
"""
from __future__ import annotations

from contextlib import contextmanager
import time
import numpy as np

import rioplatense_quality as v2
from rioplatense_quality import (initialize, metrics_valid, save_state, load_state,
                                 stop_reason, LR, MIN_COVERAGE)
from rioplatense_scratch import Framer, RATE, labels, batches, SEED, ctc_append
from evaluate_rioplatense import cv_clips
from local_streaming_asr import Update

RECIPE="ctc-alignment-v3"
STRIDE=3


class QualityFramer(Framer):
    def __init__(self):
        super().__init__()
        self.frames_seen=0

    def push(self,pcm):
        frames=super().push(pcm)
        offset=(-self.frames_seen)%STRIDE
        self.frames_seen+=len(frames)
        return frames[offset::STRIDE].copy()


class QualityEngine:
    def __init__(self,model):
        self.model=model.eval()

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
    examples,impossible,unknown,seconds=[],0,0,0.
    for sample,pcm in cv_clips(manifest):
        features=QualityFramer().push(pcm)
        target=labels(sample["text"])
        required=len(target)+sum(a==b for a,b in zip(target,target[1:]))
        if not target or len(features)<required:
            impossible+=1
            continue
        unknown+=target.count(1)
        seconds+=len(pcm)/(2*RATE)
        examples.append((torch.from_numpy(features),torch.tensor(target,dtype=torch.long)))
    if not examples:
        raise ValueError("No feasible alignment-recipe examples")
    return examples,{"clips":len(examples),"excluded_ctc_infeasible":impossible,
        "unknown_characters":unknown,"audio_hours":seconds/3600}


def viterbi_path(logp,target):
    """Highest-score valid CTC path, including compulsory blanks for repeats."""
    logp=np.asarray(logp,dtype=np.float32)
    target=np.asarray(target,dtype=np.int64)
    if (logp.ndim!=2 or target.ndim!=1 or not len(target) or
        not np.isfinite(logp).all() or np.any(target<=0) or np.any(target>=logp.shape[1])
        or len(logp)<len(target)+np.count_nonzero(target[:-1]==target[1:])):
        raise ValueError("Invalid CTC alignment inputs")
    ext=np.zeros(2*len(target)+1,dtype=np.int64)
    ext[1::2]=target
    states=len(ext)
    skip=np.zeros(states,dtype=bool)
    skip[2:]=(ext[2:]!=0)&(ext[2:]!=ext[:-2])
    dp=np.full(states,-np.inf,dtype=np.float32)
    dp[:2]=logp[0,ext[:2]]
    back=np.zeros((len(logp),states),dtype=np.uint8)
    for t in range(1,len(logp)):
        a=np.full(states,-np.inf,dtype=np.float32);a[1:]=dp[:-1]
        b=np.full(states,-np.inf,dtype=np.float32);b[2:]=dp[:-2];b[~skip]=-np.inf
        choices=np.stack((dp,a,b))
        back[t]=choices.argmax(axis=0)
        dp=choices.max(axis=0)+logp[t,ext]
    s=states-1 if dp[-1]>=dp[-2] else states-2
    if not np.isfinite(dp[s]):
        raise ValueError("No valid CTC path")
    path=np.empty(len(logp),dtype=np.int64)
    for t in range(len(logp)-1,-1,-1):
        path[t]=ext[s]
        s-=int(back[t,s])
    return path


def objective(model,batch,device,epoch):
    import torch
    from torch.nn.utils.rnn import pad_sequence
    from torch.nn import functional as F
    xs,ys=zip(*batch)
    lengths=torch.tensor([len(x) for x in xs],dtype=torch.long)
    targets=torch.tensor([len(y) for y in ys],dtype=torch.long)
    logits,_=model(pad_sequence(xs,batch_first=True).to(device))
    logp=logits.log_softmax(-1)
    ctc=F.ctc_loss(logp.transpose(0,1),torch.cat(ys).to(device),lengths,targets,blank=0,zero_infinity=False)
    # One CPU copy for Viterbi search; gradients flow through original logits.
    raw=logp.detach().cpu().numpy()
    token_losses,blank_losses=[],[]
    for i,n in enumerate(lengths.tolist()):
        path=torch.from_numpy(viterbi_path(raw[i,:n],ys[i].cpu().numpy())).to(device)
        values=F.nll_loss(logp[i,:n],path,reduction="none")
        token_losses.append(values[path!=0].mean())
        if (path==0).any():
            blank_losses.append(values[path==0].mean())
    # Persistent token-balanced auxiliary objective; blank predictions are
    # allowed and lightly supervised but cannot dominate this auxiliary loss.
    loss=ctc+torch.stack(token_losses).mean()
    if blank_losses:
        loss=loss+.1*torch.stack(blank_losses).mean()
    return loss


def train_epoch(model,optimizer,examples,batch_size,epoch,device="cpu",deadline=None):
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
            raise ValueError("Nonfinite alignment objective")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
        optimizer.step()
        total+=float(loss.detach())*len(batch)
        n+=len(batch)
    if n!=len(examples):
        raise ValueError("Incomplete epoch")
    return total/n


def research_eligible(metrics):
    return (metrics_valid(metrics) and metrics["nonempty"]/metrics["n"]>=MIN_COVERAGE
            and metrics["wer_pct"]<=95.)


def better(candidate,previous):
    if not research_eligible(candidate):
        return False
    if not research_eligible(previous):
        return True
    return v2.better(candidate,previous)
