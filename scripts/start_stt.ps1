# Launch the local multilingual Whisper server. Reuse the caller's Python and cache.
$ErrorActionPreference = "Stop"
$Root = Split-Path $PSScriptRoot -Parent
$LocalPython = Join-Path $Root ".venv\Scripts\python.exe"
$Py = if ($env:VOXBRIDGE_PYTHON) {
    $env:VOXBRIDGE_PYTHON
} elseif (Test-Path -LiteralPath $LocalPython) {
    $LocalPython
} else {
    (Get-Command python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
}
if (-not $env:HF_HOME -and (Test-Path -LiteralPath "D:\Dev\hf-cache")) {
    # Reuse a previous VoxBridge installation without forcing a drive letter.
    $env:HF_HOME = "D:\Dev\hf-cache"
}
& $Py (Join-Path $Root "scripts\whisper_http_server.py")
if ($LASTEXITCODE -ne 0) { throw "STT server exited with code $LASTEXITCODE" }
