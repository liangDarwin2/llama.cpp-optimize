param(
    [string]$ModelPath = 'C:\Users\liang\Downloads\gguf\Inkling-2-Mini-UD-Q2_K_XL.gguf',
    [ValidateSet('q8_0','q4_0','f16')][string]$KvType = 'q8_0',
    [ValidateRange(32,2048)][int]$UBatch = 1024,
    [ValidateRange(1,65535)][int]$Port = 18081,
    [switch]$PrintConfig
)
$ErrorActionPreference = 'Stop'
$resolvedModel = (Resolve-Path -LiteralPath $ModelPath).Path
$serverArguments = @('-m', $resolvedModel, '-a', 'inkling-2-mini', '-c', '65536', '-ctk', $KvType, '-ctv', $KvType,
    '-fa', 'on', '-b', '2048', '-ub', "$UBatch", '-np', '1', '-t', '8', '-tb', '8',
    '--cpu-mask', '5555', '--cpu-mask-batch', '5555', '--cpu-strict', '1', '--cpu-strict-batch', '1',
    '--load-mode', 'mmap', '--no-repack', '--cache-ram', '0', '--ctx-checkpoints', '2', '--jinja',
    '--temp', '1.0', '--top-p', '1.0', '--top-k', '0', '--min-p', '0', '--host', '0.0.0.0', '--port', "$Port")
# Do not pin n_gpu_layers or tensor overrides: fit must be free to place larger weights.
# Explicit -c and --fit-ctx both preserve 65536; fit may only change weight placement.
$serverArguments += @('--fit', 'on', '--fit-target', '1024', '--fit-ctx', '65536')
if ($PrintConfig) { $serverArguments | ConvertTo-Json; return }
$previousPath = $env:PATH
$previousTrim = $env:LLAMA_MMAP_TRIM_GPU
$previousBanded = $env:LLAMA_INKLING_BANDED
Push-Location $PSScriptRoot
try {
    $env:PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;' + $previousPath
    $env:LLAMA_MMAP_TRIM_GPU = '1'
    $env:LLAMA_INKLING_BANDED = '1'
    & (Join-Path $PSScriptRoot 'llama-server.exe') @serverArguments
    if ($LASTEXITCODE -ne 0) { throw "llama-server exited with code $LASTEXITCODE" }
} finally {
    $env:PATH = $previousPath
    $env:LLAMA_MMAP_TRIM_GPU = $previousTrim
    $env:LLAMA_INKLING_BANDED = $previousBanded
    Pop-Location
}
