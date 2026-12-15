# Start Whisper STT on :8080 (default model: small — much better Spanish than base).
$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
$Py = if ($env:VOXBRIDGE_PYTHON) { $env:VOXBRIDGE_PYTHON } else {
    "C:\Users\PC\AppData\Local\Python\pythoncore-3.14-64\python.exe"
}
$env:VOXBRIDGE_WHISPER_MODEL = if ($env:VOXBRIDGE_WHISPER_MODEL) { $env:VOXBRIDGE_WHISPER_MODEL } else { "small" }
$env:VOXBRIDGE_WHISPER_CONTEXT = "0"
$env:HF_HOME = "D:\Dev\hf-cache"
$env:TORCH_HOME = "D:\Dev\torch-cache"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
New-Item -ItemType Directory -Force -Path $env:HF_HOME, $env:TORCH_HOME | Out-Null
Write-Host "Starting STT model=$($env:VOXBRIDGE_WHISPER_MODEL) …"
& $Py (Join-Path $Root "scripts\whisper_http_server.py")
