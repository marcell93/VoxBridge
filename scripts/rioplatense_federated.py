"""Synchronous sample-weighted FedAvg research for the local causal CTC model.

No optimizer state is averaged; each worker starts from the identical global
weights and trains only its assigned train shard. Dev is coordinator-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import time
import zipfile

import numpy as np
import rioplatense_quality as quality
import rioplatense_quality_v3 as quality3
from kaggle_rioplatense_data import STAGES

from kaggle_rioplatense_data import HEX, safe_extract, restore_input
from rioplatense_scratch import (ARCH, SEED, VOCAB, make_model, verified_rows,
                                 prepare_features, batches, ctc_loss, ScratchEngine, score)
from train_rioplatense import read_jsonl, stage_fingerprint
from evaluate_rioplatense import cv_clips, configure_cpu
from colab_transfer import digest
from colab_remote_worker import make_zip

HIDDEN, BATCH, EPOCHS, LR, THREADS = 128, 16, 2, .001, 2
STAGE = "1h"
MAX_UPDATE = 4 * 1024**2
SHARDS = ("a", "b")


def quality_recipe(recipe):
    if recipe==quality.RECIPE:
        return quality
    if recipe==quality3.RECIPE:
        return quality3
    if recipe=="legacy":
        return None
    raise ValueError("Unknown quality recipe")


def split(rows):
    """Balanced deterministic content-ID split, independent of filesystem paths."""
    ordered = sorted(rows, key=lambda r: Path(r["audio"]).stem)
    ids = [Path(r["audio"]).stem for r in ordered]
    if len(ids) < 2 or len(set(ids)) != len(ids) or not all(HEX.fullmatch(i) for i in ids):
        raise ValueError("Expected unique content-addressed training clips")
    return dict(zip(SHARDS, (ordered[::2], ordered[1::2])))


def state(model):
    return {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}


def initial(recipe="legacy"):
    # Explicit portable initialization, not dependent on torch's RNG version.
    rng = np.random.Generator(np.random.PCG64(SEED))
    weights = {k: rng.uniform(-1/math.sqrt(HIDDEN), 1/math.sqrt(HIDDEN), v.shape).astype("<f4")
               for k, v in sorted(state(make_model(HIDDEN)).items())}
    q=quality_recipe(recipe)
    return q.initialize(weights) if q else weights


def check_state(weights, template):
    if set(weights) != set(template):
        raise ValueError("Parameter names mismatch")
    for k, v in weights.items():
        if v.dtype != np.dtype("<f4") or v.shape != template[k].shape or not np.isfinite(v).all():
            raise ValueError("Invalid parameter shape, type or value")
    return weights


def fingerprint(weights):
    h = hashlib.sha256()
    for k, v in sorted(weights.items()):
        header = json.dumps([k, list(v.shape), str(v.dtype)], separators=(",", ":")).encode()
        h.update(struct.pack(">I", len(header)))
        h.update(header)
        h.update(v.astype("<f4", copy=False).tobytes(order="C"))
    return h.hexdigest()


def read_state(path, template):
    if not 0 < path.stat().st_size <= MAX_UPDATE:
        raise ValueError("Invalid checkpoint size")
    with zipfile.ZipFile(path) as z:
        names = [i.filename for i in z.infolist()]
        if set(names) != {k+".npy" for k in template} or len(names) != len(template) or sum(i.file_size for i in z.infolist()) > MAX_UPDATE:
            raise ValueError("Invalid checkpoint inventory")
    with np.load(path, allow_pickle=False) as z:
        return check_state({k: z[k] for k in z.files}, template)


def model_for(weights):
    import torch
    m = make_model(HIDDEN)
    m.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in weights.items()}, strict=True)
    return m


def average(updates, counts, template):
    """Weights are the actual unique feasible examples, not batches or epochs."""
    if len(updates) != 2 or len(counts) != 2 or not all(type(n) is int and n > 0 for n in counts):
        raise ValueError("Two nonempty contributions required")
    for update in updates:
        check_state(update, template)
    total = sum(counts)
    result = {k: (sum(up[k].astype(np.float64) * n for up, n in zip(updates, counts)) / total).astype("<f4")
              for k in template}
    return check_state(result, template)


def round_settings(recipe="legacy", stage=STAGE, epochs=EPOCHS):
    if recipe=="legacy" and stage==STAGE and epochs==EPOCHS:
        return {}
    q=quality_recipe(recipe)
    if q is None or stage not in STAGES or not 1<=epochs<=16:
        raise ValueError("Invalid versioned round recipe")
    return {"recipe":recipe,"stage":stage,"local_epochs":epochs,
            "recipe_sha256":digest(Path(q.__file__))}


def plan(data, identity, campaign, round_id, commit, parent, providers,
         recipe="legacy", stage=STAGE, epochs=EPOCHS):
    extra=round_settings(recipe,stage,epochs)
    verified_rows(data, stage)
    shards = split(read_jsonl(data/"manifests"/f"train-{stage}.jsonl"))
    return {"schema": 2 if extra else 1, "architecture": ARCH, "vocab": list(VOCAB), "campaign": campaign,
            "round": round_id, "commit": commit, "stage": stage, "stage_sha256": identity["stage_sha256"],
            "dev_sha256": identity["dev_sha256"], "files_sha256": hashlib.sha256(json.dumps(identity["files"], sort_keys=True).encode()).hexdigest(),
            "parent_sha256": fingerprint(parent), "hidden": HIDDEN, "batch": BATCH,
            "local_epochs": epochs, "lr": LR, "optimizer": "AdamW-reset", "threads": THREADS,
            "shards": {s: {"clips": len(rows), "sha256": stage_fingerprint(rows), "provider": providers[s]}
                       for s, rows in shards.items()}, **extra}


def validate_plan(data, identity, config, parent):
    if config != plan(data, identity, config["campaign"], config["round"], config["commit"], parent,
                      {s: config["shards"][s]["provider"] for s in SHARDS},
                      config.get("recipe","legacy"),config["stage"],config["local_epochs"]):
        raise ValueError("Worker data, base model or configuration mismatch")


def train_arrays(parent, examples, epochs=EPOCHS, batch_size=BATCH, recipe="legacy", epoch_offset=0):
    import torch
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)
    model = model_for(parent).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    losses = []
    q=quality_recipe(recipe)
    for epoch in range(1, epochs+1):
        if q:
            value=q.train_epoch(model,optimizer,examples,batch_size,epoch_offset+epoch)
            losses.append(value)
            continue
        total, count = 0., 0
        for batch in batches(examples, batch_size, epoch=epoch):
            optimizer.zero_grad(set_to_none=True)
            loss = ctc_loss(model, batch, "cpu")
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite local CTC objective")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
            total += float(loss) * len(batch)
            count += len(batch)
        if count != len(examples):
            raise ValueError("Incomplete local epoch")
        losses.append(total / count)
    weights = check_state(state(model), parent)
    if fingerprint(weights) == fingerprint(parent):
        raise ValueError("No local weight update")
    return weights, losses


def transport_roundtrip(weights):
    """Explicit half precision transport research; float32 compute unchanged."""
    result={k:v.astype("<f2").astype("<f4") for k,v in weights.items()}
    return check_state(result,weights)


def transport_bytes(weights):
    """Only encode exactly representable float32 parent; never silently round."""
    import io
    exact=transport_roundtrip(weights)
    if fingerprint(exact)!=fingerprint(weights):
        raise ValueError("Parent does not have an exact compact representation")
    out=io.BytesIO()
    np.savez_compressed(out,**{k:v.astype("<f2") for k,v in weights.items()})
    return out.getvalue()


def read_transport(path,template):
    if not 0<path.stat().st_size<=MAX_UPDATE:
        raise ValueError("Invalid compact checkpoint size")
    with zipfile.ZipFile(path) as z:
        names=[i.filename for i in z.infolist()]
        if set(names)!={k+".npy" for k in template} or len(names)!=len(template) or sum(i.file_size for i in z.infolist())>MAX_UPDATE:
            raise ValueError("Invalid compact checkpoint inventory")
    with np.load(path,allow_pickle=False) as z:
        if any(z[k].dtype!=np.dtype("<f2") for k in z.files):
            raise ValueError("Expected compact float16 transport")
        return check_state({k:z[k].astype("<f4") for k in z.files},template)


def preparer(recipe):
    q=quality_recipe(recipe)
    return q.prepare_features if q else prepare_features

def worker(data, identity, config, shard, parent, output):
    validate_plan(data, identity, config, parent)
    recipe=config.get("recipe","legacy")
    rows = split(read_jsonl(data/"manifests"/f"train-{config['stage']}.jsonl"))[shard]
    output.mkdir()
    # Only this manifest is passed to the trainer; never prepare dev features.
    manifest = output/"shard.jsonl"
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows))
    examples, counts = preparer(recipe)(manifest)
    manifest.unlink()
    start = time.time()
    t = time.monotonic()
    weights, losses = train_arrays(parent,examples,epochs=config["local_epochs"],recipe=recipe,
                                  epoch_offset=(config["round"]-1)*config["local_epochs"])
    elapsed = time.monotonic() - t
    end = time.time()
    np.savez(output/"update.npz", **weights)
    receipt = {"config": config, "shard": shard, "provider": config["shards"][shard]["provider"],
               "counts": counts, "losses": losses, "started_unix": start, "finished_unix": end,
               "training_seconds": elapsed, "weights_sha256": fingerprint(weights),
               "file_sha256": digest(output/"update.npz")}
    (output/"receipt.json").write_text(json.dumps(receipt, sort_keys=True, allow_nan=False))
    return receipt


def contribution(archive, output, config, shard, template):
    if not 0 < archive.stat().st_size <= MAX_UPDATE:
        raise ValueError("Invalid update archive size")
    safe_extract(archive, output, limit=MAX_UPDATE)
    if {p.name for p in output.iterdir()} != {"receipt.json", "update.npz"}:
        raise ValueError("Unexpected update bundle contents")
    rec = json.loads((output/"receipt.json").read_text())
    counts = rec["counts"]
    n = counts["clips"]
    excluded = counts["excluded_ctc_infeasible"]
    if (rec["config"] != config or rec["shard"] != shard
            or rec["provider"] != config["shards"][shard]["provider"]
            or type(n) is not int or type(excluded) is not int or n <= 0 or excluded < 0
            or n+excluded != config["shards"][shard]["clips"]
            or len(rec["losses"]) != config.get("local_epochs",EPOCHS) or any(not math.isfinite(v) or v < 0 for v in rec["losses"])
            or not all(math.isfinite(rec[k]) for k in ("training_seconds","started_unix","finished_unix"))
            or rec["training_seconds"] <= 0
            or abs(rec["finished_unix"]-rec["started_unix"]-rec["training_seconds"]) > 2):
        raise ValueError("Wrong, duplicate, stale or incomplete shard update")
    weights = read_state(output/"update.npz", template)
    if (fingerprint(weights) != rec["weights_sha256"] or rec["weights_sha256"] == config["parent_sha256"]
            or digest(output/"update.npz") != rec["file_sha256"]):
        raise ValueError("Unchanged or corrupt shard checkpoint")
    return weights, rec


def evaluate_pair(data, parent, candidate, recipe="legacy"):
    import torch
    configure_cpu(THREADS)
    torch.set_num_threads(THREADS)
    clips = list(cv_clips(data/"manifests/dev.jsonl"))
    q=quality_recipe(recipe)
    engine=q.QualityEngine if q else ScratchEngine
    result = {k: score(engine(model_for(v)), clips)
              for k, v in (("parent", parent), ("candidate", candidate))}
    if any(r["errors"] or not r["n"] or not math.isfinite(r["wer_pct"]) for r in result.values()):
        raise ValueError("Invalid dev benchmark")
    return result


def run_worker(portable, root, config, shard, parent, archive):
    identity = restore_input(portable, root/"data", config["stage"])
    receipt = worker(root/"data", identity, config, shard, parent, root/"update")
    make_zip(root/"update", archive)
    return {"bytes": archive.stat().st_size, "sha256": digest(archive),
            "training_seconds": receipt["training_seconds"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--shard", choices=SHARDS, required=True)
    a = p.parse_args()
    config = json.loads((a.root/"config.json").read_text())
    safe_extract(a.root/"input.zip", a.root/"input")
    parent = read_state(a.root/"parent.npz", initial(config.get("recipe","legacy")))
    rec = run_worker(a.root/"input", a.root, config, a.shard, parent, a.root/"result.zip")
    print("VOXBRIDGE_REMOTE:"+json.dumps(rec, allow_nan=False))


if __name__ == "__main__":
    main()
