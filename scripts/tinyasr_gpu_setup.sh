#!/usr/bin/env bash
# Single bounded environment; no paid services or credentials.
set -euo pipefail
root="$1"
python -m venv "$root/venv"
py="$root/venv/bin/python"
"$py" -m pip install --upgrade pip wheel setuptools
"$py" -m pip install torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124
"$py" -m pip install --no-deps --find-links https://k2-fsa.github.io/k2/cuda.html 'k2==1.24.4.dev20261124+cuda12.4.torch2.6.0'
"$py" -m pip install 'numpy<2' safetensors sentencepiece soundfile lhotse tensorboard huggingface_hub httpx scipy kaldifst kaldilm kaldialign num2words kaldi-decoder typeguard dill packaging
git init "$root/icefall"
git -C "$root/icefall" remote add origin https://github.com/k2-fsa/icefall.git
git -C "$root/icefall" fetch --depth=1 origin b7d623af542d6100cbe0e982bf69ca36dbc5fe83
git -C "$root/icefall" checkout --detach FETCH_HEAD
test "$(git -C "$root/icefall" rev-parse HEAD)" = b7d623af542d6100cbe0e982bf69ca36dbc5fe83
"$py" -c 'import torch,torchaudio,k2; assert torch.cuda.is_available() and k2.with_cuda; print(torch.cuda.get_device_name(0))'
