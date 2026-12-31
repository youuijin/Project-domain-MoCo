param(
    [string]$Conda = 'C:/Users/euijin/anaconda3/Scripts/conda.exe',
    [switch]$WaitForCorpus
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
Set-Location $root
$env:CUDA_VISIBLE_DEVICES = '0'
$env:PROJECTION_MOCO_DEVICE = 'cuda'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '2'
$cache = Join-Path $root 'experiments/exp10_acquisition_motion_estimation/results/local_cache'
$env:CUPY_CACHE_DIR = $cache
$env:MPLCONFIGDIR = $cache
$env:TEMP = $cache
$env:TMP = $cache

function Invoke-Stage([string]$Environment, [string]$Module, [string[]]$Arguments) {
    Write-Host ("{0}  {1} {2}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Module, ($Arguments -join ' '))
    & $Conda run --no-capture-output -n $Environment python -u -m "experiments.V01_comparative_validation.$Module" @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Module failed with exit code $LASTEXITCODE" }
}

$marker = Join-Path $PSScriptRoot 'results/prepare_0_3070.json'
if ($WaitForCorpus) {
    while (!(Test-Path -LiteralPath $marker)) { Start-Sleep -Seconds 15 }
} elseif (!(Test-Path -LiteralPath $marker)) {
    Invoke-Stage 'moco' 'prepare'
}

Invoke-Stage 'brain' 'learn'
Invoke-Stage 'brain' 'evaluate' @('frozen')
Invoke-Stage 'moco' 'observed' @('pci')
Invoke-Stage 'moco' 'observed' @('exact')
Invoke-Stage 'brain' 'evaluate' @('dl')
Invoke-Stage 'brain' 'evaluate' @('score')
Invoke-Stage 'brain' 'report'
