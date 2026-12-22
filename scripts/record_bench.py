#!/usr/bin/env python3
"""Record the bundled Spanish prompts once using the default microphone."""
import csv
import sys
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    import sounddevice as sd

    folder = ROOT / "bench-local"
    folder.mkdir(exist_ok=True)
    print(f"Se guardan solo en tu equipo, en {folder}. Ctrl+C para salir.")
    with (ROOT / "benchmarks/es.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            path = folder / row["wav"]
            if path.exists():
                print(f"Ya existe {path.name}. Se conserva.")
                continue
            while True:
                input(f'\n{path.name}  {row["text"]}\nEnter para empezar ')
                # The ten-second limit bounds memory even if the user steps away.
                frames = []
                def capture(data, count, timing, status):
                    if len(frames) < 500:
                        frames.append(bytes(data))

                with sd.RawInputStream(samplerate=16000, channels=1, dtype="int16",
                                       blocksize=320, callback=capture):
                    input("Hablá y presioná Enter para terminar (máximo 10 s) ")
                if not frames:
                    print("No se recibió audio. Probá de nuevo.")
                    continue
                if input("Enter para guardar o R para repetir ").strip().lower() != "r":
                    break
            with path.open("xb") as out, wave.open(out, "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(b"".join(frames))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("Grabación detenida. Podés retomar las frases pendientes.")
