param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('train', 'val')][string]$Split,
    [string]$DataDir = '.\data\imagenet',
    [ValidateRange(1, 128)][int]$Workers = 12,
    [int]$WaitForDownloadProcessId = 0
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$python = '.\.venv\Scripts\python.exe'
$archive = Join-Path $DataDir "ILSVRC2012_img_$Split.tar"
$extracted = Join-Path $DataDir $Split

if ($WaitForDownloadProcessId -and -not (Test-Path -LiteralPath $archive)) {
    $download = Get-Process -Id $WaitForDownloadProcessId -ErrorAction SilentlyContinue
    if ($download) {
        Write-Output "Waiting for the $Split archive download (PID $WaitForDownloadProcessId)."
        $download.WaitForExit()
    }
}

if (-not (Test-Path -LiteralPath $extracted) -and -not (Test-Path -LiteralPath $archive)) {
    for ($attempt = 1; $attempt -le 3; $attempt++) {
        & $python -u -m stochastic_depth.fetch_imagenet --split $Split --workers $Workers --data-dir $DataDir
        if ($LASTEXITCODE -eq 0) { break }
        if ($attempt -eq 3) { exit $LASTEXITCODE }
        Start-Sleep -Seconds 10
    }
}

& $python -u -m stochastic_depth.data prepare-imagenet --data-dir $DataDir --split $Split
exit $LASTEXITCODE
