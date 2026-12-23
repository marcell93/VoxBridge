"""Integration smoke: authorized synthetic source -> corpus -> real Tiny/Small ES.

Uses only newly invented TTS phrases and a synthetic reserved corpus. Never
reads the real hold-out VoxBridge corpus. This checks wiring, not ASR quality.
"""
import csv
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import wave

from prepare_rioplatense import prepare_cv, write_wav
from prepare_rioplatense_continual import prepare
from rioplatense_drive import sha
from evaluate_rioplatense import export_runtime, score_runtime, cv_clips, configure_cpu


def generate(root):
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    # Synthetic 1,000-clip reserved corpus. These clips are never scored or
    # trained on; they exercise the same checksum/deduplication contract.
    bench = root/"synthetic-reserved"
    (bench/"audio").mkdir(parents=True)
    reserved=[]
    for i in range(1000):
        wav=bench/"audio"/f"reserved-{i}.wav"
        write_wav(wav,struct.pack("<h",i+1)*1600)
        reserved.append({"id":wav.stem,"sha256":sha(wav),"duration_ms":100,
                         "source":"es" if i<500 else "en","text":f"reservado artificial {i}"})
    (bench/"manifest.json").write_text(json.dumps(reserved))
    cv=root/"synthetic-cv"
    (cv/"clips").mkdir(parents=True)
    phrases={"train":["Hoy revisamos el tablero verde.","Tengo una llamada el próximo jueves.",
                      "Llevá la mochila naranja al escritorio."],
             "dev":["El informe llegó después de las nueve."],
             "test":["Compramos cuatro cuadernos nuevos."]}
    for split,sentences in phrases.items():
        with (cv/f"{split}.tsv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=["client_id","path","sentence","up_votes","down_votes"],delimiter="\t")
            writer.writeheader()
            for i,text in enumerate(sentences):
                name=f"{split}-{i}.wav"
                subprocess.run(["espeak-ng","-v","es","-w",str(cv/"clips"/name),text],check=True)
                writer.writerow({"client_id":f"synthetic-{split}-{i}","path":name,"sentence":text,"up_votes":2,"down_votes":0})
    prepared=root/"base-prepared"
    prepare_cv(cv,bench,prepared)
    external=root/"authorized-synthetic"
    external.mkdir()
    rows=[]
    for split,text in {"train":"La reunión se pasa al miércoles por la tarde.",
                       "dev":"El equipo prepara otro entrenamiento mañana.",
                       "test":"Confirmá que el micrófono está apagado."}.items():
        audio=external/f"{split}.wav"
        subprocess.run(["espeak-ng","-v","es","-w",str(audio),text],check=True)
        with wave.open(str(audio),"rb") as f:
            end=int(1000*f.getnframes()/f.getframerate())
        rows.append({"audio":audio.name,"audio_sha256":sha(audio),"start_ms":0,"end_ms":end,"text":text,
                     "source_id":f"synthetic-source-{split}","speaker":f"external-{split}","session":f"external-{split}",
                     "split":split,"license":"CC0-1.0","permission_reference":"original invented TTS for smoke",
                     "rights_confirmed":True,"transcript_verified":True})
    manifest=external/"sources.jsonl"
    manifest.write_text("".join(json.dumps(r)+"\n" for r in rows))
    data=root/"continual-prepared"
    report=prepare(prepared,bench,manifest,data,root/"media-cache",min_train_seconds=1,min_dev=1,min_test=1)
    assert report["stages"]["full"]["clips"]==4 and report["continual"]["selected_train"]["clips"]==1
    return data


def main(root, upstream, size="tiny"):
    from moonshine_voice import ModelArch, get_model_for_language
    root=root.resolve()
    data=generate(root)
    script = Path(__file__).with_name("train_rioplatense.py")
    out = root/"run"
    subprocess.run([sys.executable,str(script),"--data",str(data),"--output",str(out),
                    "--work",str(root/"cache"),"--size",size,"--stages","full","--batch","2",
                    "--max-steps","2","--eval-every","1","--device","cpu","--sites","both"],check=True)
    receipt=json.loads((out/"full/complete.json").read_text())
    assert receipt["summary"]["steps_run"] == 2
    assert receipt["train_clips"]==4 and receipt["dev_clips"]==1
    configure_cpu(2)
    requested = ModelArch.TINY_STREAMING if size == "tiny" else ModelArch.SMALL_STREAMING
    published, arch = get_model_for_language("es",requested)
    if arch != requested:
        raise ValueError("Wrong catalog architecture")
    model = export_runtime(out/"full/adapted",Path(published)/"tokenizer.bin",root/"runtime",upstream,root/"export-cache")
    for manifest,name in (("dev","smoke-replay"),("continual-dev","smoke-continual-replay")):
        result=score_runtime(model,size,list(cv_clips(data/"manifests"/(manifest+".jsonl"))),root/(name+".json"),2)
        assert result["n"]==1 and result["errors"]==0
    print("Integration smoke passed: authorized media ingested, real model trained/exported and replayed; not a quality result.")


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[2]=="--prepare-only":
        print(generate(Path(sys.argv[1])))
    else:
        main(Path(sys.argv[1]),Path(sys.argv[2]).resolve(),sys.argv[3] if len(sys.argv)>3 else "tiny")
