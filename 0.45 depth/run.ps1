param(
    [string]$PythonPath = '',
    [string]$DataDir = '',
    [ValidateSet('cuda', 'cpu')][string]$Device = 'cuda',
    [switch]$Resume,
    [switch]$Smoke,
    [switch]$List
)

$ErrorActionPreference = 'Stop'
$repository = Split-Path -Parent $PSScriptRoot
if (-not $PythonPath) {
    $PythonPath = Join-Path $repository '.venv\Scripts\python.exe'
}
if (-not (Test-Path -LiteralPath $PythonPath -PathType Leaf)) {
    throw 'Python was not found. Run setup.ps1 or supply -PythonPath.'
}
$PythonPath = (Resolve-Path -LiteralPath $PythonPath).Path
if (-not $DataDir) {
    $DataDir = Join-Path $repository 'data'
}

$output = Join-Path $PSScriptRoot 'runs'
if ($Smoke) {
    $output = Join-Path $output 'smoke'
}
$trainingArguments = @(
    '-u', '-m', 'stochastic_depth.train',
    '--experiment', 'cifar10-d110-linear-p045',
    '--protocol', 'paper',
    '--device', $Device,
    '--seed', '1', '--split-seed', '1',
    '--batch-size', '128',
    '--data-dir', $DataDir,
    '--runs-dir', $output,
    '--download'
)
if ($Resume) { $trainingArguments += '--resume' }
if ($Smoke) { $trainingArguments += @('--smoke-steps', '4') }
if ($List) { $trainingArguments += '--list' }

Push-Location -LiteralPath $repository
try {
    & $PythonPath @trainingArguments
    $trainingExitCode = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $trainingExitCode
