param(
    [string]$ModelPath,
    [string]$Alias,
    [ValidateRange(512,1048576)][int]$Context = 65536,
    [ValidateSet('q8_0','q4_0','f16')][string]$KVType = 'q8_0',
    [ValidateRange(32,2048)][int]$UBatch = 1024,
    [ValidateRange(512,4096)][int]$ReserveMiB = 1024,
    [ValidateRange(1,65535)][int]$Port = 18081,
    [switch]$PrintConfig
)
$ErrorActionPreference = 'Stop'
$engineRoot = Split-Path -Parent $PSScriptRoot
if (-not $ModelPath) {
    $models = @(Get-ChildItem -LiteralPath 'C:\Users\liang\Downloads\gguf' -Filter '*.gguf' -File)
    if ($models.Count -eq 0) { throw 'No GGUF models found. Drag a GGUF onto start-moe.bat.' }
    for ($i = 0; $i -lt $models.Count; $i++) { Write-Host ('{0}: {1} ({2:N2} GiB)' -f ($i+1), $models[$i].Name, ($models[$i].Length/1GB)) }
    [int]$selection = 0
    if (-not [int]::TryParse((Read-Host 'Model number'), [ref]$selection) -or $selection -lt 1 -or $selection -gt $models.Count) { throw 'Invalid model number' }
    $ModelPath = $models[$selection-1].FullName
}
$model = Get-Item -LiteralPath $ModelPath
if ($model.PSIsContainer -or $model.Extension -ne '.gguf') { throw 'ModelPath must be a GGUF file' }
if ($model.BaseName -match '^gpt[-_]oss[-_]20b(?:[-_]|$)') {
    if (-not $PSBoundParameters.ContainsKey('Context')) { $Context = 65536 }
    if (-not $PSBoundParameters.ContainsKey('KVType')) { $KVType = 'q4_0' }
}
if (-not $Alias) { $Alias = $model.BaseName }
$serverArguments = @('-m', $model.FullName, '-a', $Alias, '-c', "$Context", '-np', '1',
    '--fit', 'on', '--fit-target', "$ReserveMiB", '--fit-ctx', "$Context",
    '-ctk', $KVType, '-ctv', $KVType, '-fa', 'on', '-b', '2048', '-ub', "$UBatch",
    '-t', '8', '-tb', '8', '--cpu-mask', '5555', '--cpu-mask-batch', '5555', '--cpu-strict', '1', '--cpu-strict-batch', '1',
    '--load-mode', 'mmap', '--no-host', '--no-repack', '--cache-ram', '0', '--ctx-checkpoints', '2', '--jinja',
    '--host', '0.0.0.0', '--port', "$Port")
if ($PrintConfig) { $serverArguments | ConvertTo-Json; return }
if (Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue) { throw "Port $Port is already in use. Close the other model server first." }
$previousPath = $env:PATH
$previousTrim = $env:LLAMA_MMAP_TRIM_GPU
Push-Location $engineRoot
try {
    $env:PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;' + $previousPath
    $env:LLAMA_MMAP_TRIM_GPU = '1'
    Write-Host "Model: $($model.Name); API: http://<this-PC-LAN-IP>:$Port/v1; alias: $Alias"
    Write-Host "Context stays $Context. CPU/GPU placement is automatic; model file mappings are read-only."
    & (Join-Path $engineRoot 'llama-server.exe') @serverArguments
    if ($LASTEXITCODE -ne 0) { throw "llama-server exited with code $LASTEXITCODE. No automatic context or precision reduction was applied." }
} finally {
    $env:PATH = $previousPath
    $env:LLAMA_MMAP_TRIM_GPU = $previousTrim
    Pop-Location
}
