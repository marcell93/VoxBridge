"""Small integration smoke: real public Tiny ES weights, invented TTS phrases.

This only verifies training/export/runtime wiring. It is not a quality
experiment and never consumes samples from the held-out VoxBridge corpus.
"""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import wave

from prepare_rioplatense import decode_audio, write_wav
from train_rioplatense import stage_fingerprint
from evaluate_rioplatense import export_runtime, score_runtime, cv_clips, configure_cpu


def main(root, upstream):
    from moonshine_voice import ModelArch, get_model_for_language
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    manifests = root / "manifests"
    manifests.mkdir()
    prepared = []
    phrases = ["Hoy revisamos el tablero verde.", "Tengo una llamada el próximo jueves.",
               "Llevá la mochila naranja al escritorio.", "El informe llegó después de las nueve."]
    for i, text in enumerate(phrases):
        source = root / f"source-{i}.wav"
        subprocess.run(["espeak-ng", "-v", "es", "-w", str(source), text], check=True)
        pcm = decode_audio(source)
        dest = root / (hashlib.sha256(pcm).hexdigest()+".wav")
        write_wav(dest, pcm)
        prepared.append({"audio": str(dest), "text": text})
    ntrain = prepared[:3]
    dev = prepared[3:]
    for name, rows in (("train-full",ntrain),("dev",dev)):
        (manifests/f"{name}.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    (root/"data-report.json").write_text(json.dumps({"stages":{"full":{"sha256":stage_fingerprint(ntrain)}},
                                                  "splits":{"dev":{"sha256":stage_fingerprint(dev)}},
                                                  "benchmark_manifest_sha256":"not-a-benchmark-smoke"}))
    script = Path(__file__).with_name("train_rioplatense.py")
    out = root/"run"
    subprocess.run([sys.executable,str(script),"--data",str(root),"--output",str(out),
                    "--work",str(root/"cache"),"--size","tiny","--stages","full","--batch","2",
                    "--max-steps","2","--eval-every","1","--device","cpu","--sites","both"],check=True)
    receipt=json.loads((out/"full/complete.json").read_text())
    assert receipt["summary"]["steps_run"] == 2
    assert receipt["train_clips"]==3 and receipt["dev_clips"]==1
    configure_cpu(2)
    published, arch = get_model_for_language("es",ModelArch.TINY_STREAMING)
    if arch != ModelArch.TINY_STREAMING:
        raise ValueError("Wrong catalog architecture")
    model = export_runtime(out/"full/adapted",Path(published)/"tokenizer.bin",root/"runtime",upstream,root/"export-cache")
    result = score_runtime(model, "tiny", list(cv_clips(manifests/"dev.jsonl")),root/"smoke-replay.json",2)
    assert result["n"] == 1 and result["errors"] == 0
    print("Integration smoke passed: trained, exported and replayed; not a quality result.")


if __name__ == "__main__":
    main(Path(sys.argv[1]),Path(sys.argv[2]).resolve())
