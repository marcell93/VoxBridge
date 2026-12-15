# Start voice-clone TTS on :8083 using the D: XTTS venv (Python 3.12 + coqui-tts).
# Falls back to Piper :8081 if XTTS fails to load.
$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
$Script = Join-Path $Root "scripts\clone_tts_http_server.py"
$VenvPy = "D:\Dev\voxbridge-xtts-venv\Scripts\python.exe"
if (-not (Test-Path $VenvPy)) {
    Write-Error "Missing $VenvPy — create venv and pip install coqui-tts fastapi uvicorn requests"
}
$env:VOXBRIDGE_VOICE_REF = Join-Path $Root "voxbridge-voice-ref.wav"
$env:VOXBRIDGE_PIPER_TTS = "http://127.0.0.1:8081/v1/tts"
$env:VOXBRIDGE_CLONE_TTS_PORT = "8083"
$env:COQUI_TOS_AGREED = "1"
# Keep HF/torch caches on D: (C: is nearly full)
$env:HF_HOME = "D:\Dev\hf-cache"
$env:TORCH_HOME = "D:\Dev\torch-cache"
New-Item -ItemType Directory -Force -Path $env:HF_HOME, $env:TORCH_HOME | Out-Null
Write-Host "Starting clone TTS with $VenvPy …"
& $VenvPy $Script
