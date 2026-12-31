"""TinyASR-only research: original FP32, official training recipe, native INT4 export."""
from __future__ import annotations

import argparse
import ast
import struct
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import wave

REPO = "TelegramMessenger/TinyASR"
REVISION = "0b8ad96c026b90e3d47e20fa2b3d7b0c87a68239"
ICEFALL = "b7d623af542d6100cbe0e982bf69ca36dbc5fe83"
PACK = "en-es-it-pt"
LANGS = "en,es,it,pt"
FP32 = "d1e1800a1db4a6ea9c4d1f019bc933efa05076c44087b348a7c77e1a2bc85532"
QUANT = "all=4g64,join=8,dec=8,embed=8"
STAGE = "8h"
DEV_N = 266
STEPS = (100, 500, 1500)
HEX = re.compile(r"[0-9a-f]{64}")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


def checked_run(command, *, cwd=None, env=None, timeout=7200, log=None):
    if log is None:
        return subprocess.run(command, cwd=cwd, env=env, timeout=timeout, check=True)
    with log.open("wb") as out:
        return subprocess.run(command, cwd=cwd, env=env, timeout=timeout, check=True,
                              stdout=out, stderr=out)


def download(root):
    from huggingface_hub import snapshot_download
    p = Path(snapshot_download(REPO, revision=REVISION,
        allow_patterns=["train/**", f"checkpoints/float32/{PACK}/**", "checkpoints/manifest.json", "LICENSE"],
        local_dir=root/"official"))
    base = p/"checkpoints"/"float32"/PACK
    if sha(base/"model.safetensors") != FP32:
        raise ValueError("Original training checkpoint checksum mismatch")
    if not all((base/"tokenizer"/lang/"tokenizer.model").exists() for lang in ("en","es","it")):
        raise ValueError("Original multilingual tokenizer missing")
    if "Apache License" not in (p/"LICENSE").read_text():
        raise ValueError("Expected pinned Apache-2.0 release")
    return p, base



def tensor_shapes(path):
    """Read only the validated Safetensors JSON header, without torch or CUDA."""
    with Path(path).open("rb") as f:
        n=struct.unpack("<Q",f.read(8))[0]
        if n>16*1024**2:raise ValueError("Unexpected safetensors header")
        tensors=json.loads(f.read(n))
    return {k:v["shape"] for k,v in tensors.items() if isinstance(v,dict) and "shape" in v}


def decoder_recipe(original, runtime, shapes):
    """The exact multilingual pack is stateless RNN-T, not the TDT/LSTM example."""
    vocab,dim=runtime["vocab"],runtime["decoder_dim"]
    if (shapes.get("decoder.embedding.weight")!=[vocab,dim] or
            shapes.get("joiner.output_linear.weight")!=[vocab,runtime["joiner_dim"]] or
            not shapes.get("decoder.conv.weight") or
            any(k.startswith(("decoder.lstm.","decoder.rnn.")) for k in shapes)):
        raise ValueError("Unexpected original stateless RNN-T tensors")
    original["args"].update({"lstm-hidden":0,"tdt-durations":"","tdt-simple-scale":0.0})
    return original

def recipe(upstream, base, dest):
    """Use the official recipe and the pack's exact architecture parameters.
    
    Never choose Zapformer or accept partial initialization of this original checkpoint.
    """
    import sentencepiece as spm
    config = json.loads((base/"config.json").read_text())
    original = json.loads((upstream/"train/recipes/zipformer_tdt.json").read_text())
    if original["recipe"] != "zipformer_v9a":
        raise ValueError("Unexpected official Zipformer recipe")
    models = list((base/"tokenizer").rglob("tokenizer.model"))
    sizes = {spm.SentencePieceProcessor(model_file=str(p)).get_piece_size() for p in models}
    if len(sizes) != 1:
        raise ValueError("Different tokenizer block sizes")
    original["tokenizer_size"] = sizes.pop()
    # Override matching native training parameters from the checkpoint config.
    # A strict model load by the trainer is the final shape/architecture check.
    params = config.get("params", config)
    if not isinstance(params, dict):
        raise ValueError("Unrecognized original model config")
    for key in original["args"]:
        src = key.replace("-", "_")
        if key in params or src in params:
            value = params.get(key, params.get(src))
            if type(value) is bool:
                value = int(value)
            elif isinstance(value, (tuple,list)):
                value = ",".join(map(str,value))
            if isinstance(value,(str,int,float)):
                original["args"][key] = value
    runtime=config.get("runtime_config",{})
    if runtime:
        if config.get("architecture")!="zipformer":
            raise ValueError("Wrong checkpoint architecture")
        if runtime["lang_size"]!=original["tokenizer_size"] or runtime["n_langs"]!=4:
            raise ValueError("Wrong original language/tokenizer layout")
        # The released pack has indexed encoder-stack settings in runtime_config.
        # The upstream trainer must explicitly advertise every architecture flag.
        trainer=(upstream/"train"/original["recipe"]/"train.py").read_text()
        flags={node.value for node in ast.walk(ast.parse(trainer))
               if isinstance(node,ast.Constant) and isinstance(node.value,str) and node.value.startswith("--")}
        for field in ("num_encoder_layers","downsampling_factor","feedforward_dim","num_heads",
                      "encoder_dim","query_head_dim","value_head_dim","pos_head_dim","cnn_module_kernel"):
            values=[runtime[f"{field}.{i}"] for i in range(runtime["n_stacks"])]
            opt=field.replace("_","-")
            if "--"+opt not in flags:
                raise ValueError("Upstream recipe does not expose original encoder dimension: "+opt)
            original["args"][opt]=",".join(map(str,values))
        for field,opt in (("pos_dim","pos-dim"),("decoder_dim","decoder-dim"),
                          ("joiner_dim","joiner-dim"),("context","context-size")):
            if "--"+opt not in flags:
                raise ValueError("Upstream recipe does not expose original dimension: "+opt)
            original["args"][opt]=runtime[field]
        decoder_recipe(original,runtime,tensor_shapes(base/"model.safetensors"))
    # NVIDIA T4 has no native BF16 support. The official recipe defaults
    # to BF16 on newer cards; disable it for this bounded T4 recipe.
    original["args"]["use-bf16"]=0
    write(dest, original)
    return original


def rows(data, stage):
    """Verify portable manifests and waveform identity, disjoint train/dev."""
    from rioplatense_scratch import verified_rows
    from train_rioplatense import read_jsonl
    verified_rows(data,stage)
    seen=set()
    outputs=[]
    for name in (f"train-{stage}", "dev"):
        result=[]
        for item in read_jsonl(data/"manifests"/(name+".jsonl")):
            audio=Path(item["audio"]).resolve()
            if not audio.is_relative_to(data.resolve()/"wav") or not HEX.fullmatch(audio.stem) or audio.stem in seen:
                raise ValueError("Unverified or repeated waveform")
            with wave.open(str(audio),"rb") as f:
                if (f.getframerate(),f.getnchannels(),f.getsampwidth(),f.getcomptype())!=(16000,1,2,"NONE"):
                    raise ValueError("Expected 16 kHz mono PCM16")
                n=f.getnframes()
                pcm=f.readframes(n)
            if not 8000 <= n <= 480000 or hashlib.sha256(pcm).hexdigest()!=audio.stem:
                raise ValueError("Invalid waveform duration or identity")
            if not isinstance(item["text"],str) or not item["text"].strip():
                raise ValueError("Empty reference")
            result.append({"audio":str(audio),"text":item["text"],"id":audio.stem,"duration":n/16000})
            seen.add(audio.stem)
        outputs.append(result)
    if len(outputs[1]) != DEV_N:
        raise ValueError("Unexpected dev clip count")
    return outputs


def launch(upstream, base, config, work, icefall, steps, init, *, dry=False):
    if steps not in STEPS:
        raise ValueError("Unapproved training budget")
    cmd=[sys.executable,str(upstream/"train/run.py"),"--config",str(config),
        "--exp-dir",str(work/"exp"),"--tok-dir",str(base/"tokenizer"),
        "--mix",str(work/"mix.json"),"--dev",str(work/"valid.jsonl.gz"),
        "--icefall-root",str(icefall),"--langs",LANGS,"--gpus","0",
        "--start-step","1","--end-step",str(steps+1),"--cooldown",str(max(20,steps//4)),
        "--save-every",str(max(20,steps//5)),"--lr-scale","0.05",
        "--max-duration","60","--init",str(init)]
    return cmd + (["--dry-run"] if dry else [])


def preflight(root):
    root.mkdir(parents=True,exist_ok=False)
    upstream,base=download(root)
    trainer=upstream/"train/zipformer_v9a/train.py"
    tensors=tensor_shapes(base/"model.safetensors")
    flags=[]
    for node in ast.walk(ast.parse(trainer.read_text())):
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=="add_argument":
            keys=[a.value for a in node.args if isinstance(a,ast.Constant) and isinstance(a.value,str)]
            if any(re.search(r"decoder|lstm|tdt|rnnt|transducer|encoder-dim|joiner|head-dim|downsampling|pos-dim|cnn-module",k) for k in keys):
                default=next((ast.unparse(kw.value) for kw in node.keywords if kw.arg=="default"),None)
                flags.append([keys,default])
    print(json.dumps({"public_decoder_and_joiner_shapes":{k:v for k,v in tensors.items()
                  if k.startswith(("decoder.","joiner.","simple_am_proj.","simple_lm_proj."))},
                "public_trainer_flags":flags},allow_nan=False),flush=True)
    config=recipe(upstream,base,root/"recipe.json")
    # Upstream dry-run does not read audio or initialize CUDA.
    checked_run(launch(upstream,base,root/"recipe.json",root,root/"icefall",100,
                       base/"model.safetensors",dry=True),timeout=60)
    # Public-only recipe report, never private data or checkpoint bytes.
    print(json.dumps({"status":"official-dry-run","revision":REVISION,"fp32_sha256":FP32,
          "recipe":config,"original_model_config":json.loads((base/"config.json").read_text()),"training_started":False},allow_nan=False))


def train(root, portable, icefall, steps, init=None, timeout=5400):
    import torch
    import k2
    from kaggle_rioplatense_data import safe_extract, restore_input
    from safetensors.torch import load_file
    import torchaudio
    if not torch.cuda.is_available() or not getattr(k2, "with_cuda", False):
        raise RuntimeError("Matching NVIDIA CUDA and CUDA-enabled k2 required")
    if torch.version.cuda != "12.4" or torch.__version__.split("+")[0] != "2.6.0":
        raise RuntimeError("Unexpected pinned CUDA stack")
    root.mkdir(parents=True,exist_ok=False)
    safe_extract(portable,root/"portable")
    identity=restore_input(root/"portable",root/"data",STAGE)
    train_rows,dev_rows=rows(root/"data",STAGE)
    upstream,base=download(root)
    config=root/"recipe.json"
    recipe(upstream,base,config)
    for name,records in (("train",train_rows),("valid",dev_rows)):
        p=root/(name+".jsonl")
        p.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records))
        command=[sys.executable,str(upstream/"train/prepare_cuts.py"),"--input",str(p),
                 "--lang","es","--out-cuts",str(root/(name+".jsonl.gz"))]
        if name=="train":
            command+=["--out-mix",str(root/"mix.json")]
        checked_run(command,log=root/(name+".log"),timeout=900)
    parent=init or base/"model.safetensors"
    cmd=launch(upstream,base,config,root,icefall,steps,parent)
    checked_run(cmd+["--dry-run"],log=root/"dry-run.log",timeout=60)
    started=time.monotonic()
    checked_run(cmd,log=root/"training.log",timeout=timeout)
    seconds=time.monotonic()-started
    # Refuse an incomplete or ambiguous budget. The launcher starts at step 1.
    final=root/"exp"/f"checkpoint-{steps+1}.pt"
    if not final.is_file():
        # Some trainers save at the last completed batch rather than the next.
        final=root/"exp"/f"checkpoint-{steps}.pt"
    if not final.is_file():
        raise RuntimeError("Requested final training step not saved")
    result=root/"result"
    result.mkdir()
    checkpoint=result/"training.pt"
    checked_run([sys.executable,str(upstream/"train/checkpoint.py"),str(final),
                 "--output",str(checkpoint),"--step",str(steps+1)],log=root/"checkpoint.log",timeout=300)
    actual=torch.load(checkpoint,map_location="cpu",weights_only=True)["model"]
    original=load_file(str(base/"model.safetensors")) if init is None else torch.load(parent,map_location="cpu",weights_only=True)["model"]
    common=[k for k in original if k in actual and original[k].shape==actual[k].shape and actual[k].is_floating_point()]
    if not common or not any(not torch.equal(original[k],actual[k]) for k in common):
        raise ValueError("No demonstrated parameter update")
    if any(not torch.isfinite(actual[k]).all().item() for k in common):
        raise ValueError("Non-finite trained parameters")
    env=dict(os.environ,V5_LANGS=LANGS)
    env["PYTHONPATH"]=os.pathsep.join([str(icefall),str(upstream/"train/support")])
    export=result/"en-es-it-pt.tzf"
    checked_run([sys.executable,str(upstream/"train/support/export_tzf2.py"),str(checkpoint),
                 str(base/"tokenizer"),str(export),QUANT],env=env,log=root/"export.log",timeout=900)
    if not 1_000_000 < export.stat().st_size <= 80*1024**2:
        raise ValueError("Unexpected quantized export size")
    receipt={"schema":1,"model":"tinyasr","revision":REVISION,"initial_fp32_sha256":FP32,
        "parent_sha256":sha(parent),"input_sha256":sha(portable),"dev_sha256":identity["dev_sha256"],
        "train_sha256":identity["stage_sha256"],"source":"original" if init is None else "warm-start",
        "steps_requested":steps,"last_checkpoint":final.name,"optimizer_resume":False,
        "training_seconds":seconds,"train_clips":len(train_rows),
        "train_audio_hours":sum(r["duration"] for r in train_rows)/3600,"dev_clips":len(dev_rows),
        "hardware":torch.cuda.get_device_name(0),"torch":torch.__version__,"torchaudio":torchaudio.__version__,
        "k2":k2.__version__,"recipe_sha256":sha(config),"quantization":QUANT,
        "files":{p.name:sha(p) for p in result.iterdir()},"not_a_deployment_approval":True}
    write(result/"receipt.json",receipt)
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",required=True,choices=("preflight","train"))
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--portable",type=Path)
    p.add_argument("--icefall",type=Path)
    p.add_argument("--steps",type=int,choices=STEPS,default=100)
    p.add_argument("--init",type=Path)
    a=p.parse_args()
    if a.mode=="preflight":
        preflight(a.root)
    else:
        if not a.portable or not a.icefall:
            p.error("Private portable input and pinned Icefall checkout required")
        r=train(a.root,a.portable,a.icefall,a.steps,a.init)
        print(json.dumps(r,allow_nan=False))


if __name__=="__main__":
    main()
