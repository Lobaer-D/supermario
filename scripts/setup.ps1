param([string]$Python = 'python', [switch]$CpuOnly)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
& $Python -c "import sys; assert sys.version_info[:2] == (3,13), 'Python 3.13 x64 is required'; assert sys.maxsize > 2**32"
if ($LASTEXITCODE -ne 0) { throw 'Select a Python 3.13 x64 interpreter.' }
if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    & $Python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Failed to create venv.' }
}
$ProjectPython = Join-Path (Get-Location) '.venv/Scripts/python.exe'
& $ProjectPython -m pip install pip==25.2
if ($LASTEXITCODE -ne 0) { throw 'Failed to install pip.' }
$TorchIndex = if ($CpuOnly) { 'https://download.pytorch.org/whl/cpu' } else { 'https://download.pytorch.org/whl/cu118' }
$TorchSpec = if ($CpuOnly) { 'torch==2.7.1+cpu' } else { 'torch==2.7.1+cu118' }
& $ProjectPython -m pip install $TorchSpec --index-url $TorchIndex
if ($LASTEXITCODE -ne 0) { throw 'Failed to install PyTorch. Check the network.' }
& $ProjectPython -m pip install -r requirements-lock.txt
if ($LASTEXITCODE -ne 0) { throw 'Failed to install dependencies.' }
& $ProjectPython -m pip install -e . --no-deps --no-build-isolation
if ($LASTEXITCODE -ne 0) { throw 'Failed to install this project.' }
& $ProjectPython -m mario_rl.doctor
if ($LASTEXITCODE -ne 0) { throw 'Environment validation failed.' }
if (-not $CpuOnly) {
    & $ProjectPython -c "import torch; assert torch.cuda.is_available(), 'CUDA is unavailable. Check the driver or use -CpuOnly.'"
    if ($LASTEXITCODE -ne 0) { throw 'CUDA validation failed.' }
}
