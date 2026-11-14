param([switch]$Cpu)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    python -m venv .venv
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}

$python = '.\.venv\Scripts\python.exe'
$wheelIndex = if ($Cpu) { 'cpu' } else { 'cu128' }
& $python -m pip install "torch==2.8.0+$wheelIndex" "torchvision==0.23.0+$wheelIndex" --index-url "https://download.pytorch.org/whl/$wheelIndex"
if ($LASTEXITCODE) { exit $LASTEXITCODE }
& $python -m pip install -r requirements.txt
if ($LASTEXITCODE) { exit $LASTEXITCODE }

if ($Cpu) {
    & $python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__); print(torch.ones(1).item())'
} else {
    & $python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.get_device_name()); print(torch.ones(1, device=''cuda'').item())'
}
exit $LASTEXITCODE
