# Standalone Inkling 2 Mini preset. All environment changes are scoped to this invocation.
[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Model,
    [ValidateSet('Server','Bench','Quality','Compare','ComparePrefill','Compare256K','Check','Plan')][string]$Action = 'Server',
    [ValidateSet('Original','FastDecode','FastPrefill')][string]$Layout = 'Original',
    [ValidateSet('full','decode','chunk','scan')][string]$Policy = 'full',
    [ValidateRange(0,32)][int]$Refresh = 0,
    [ValidateRange(1,65535)][int]$Port = 18081,
    [string]$Bin = (Join-Path $PSScriptRoot '..\..\build-puli-sm120\bin')
)
$ErrorActionPreference = 'Stop'
$Model = (Resolve-Path -LiteralPath $Model).Path
$Bin = (Resolve-Path -LiteralPath $Bin).Path
$fast = $Layout -ne 'Original'
if ($fast -and $Policy -ne 'full') { throw "$Layout requires full history. Use -Policy full." }
$layers = if ($fast) { '1' } else { '4' }
$pin = if ($fast) { '320' } else { '0' }
$ubatch = 1024
if ($Action -in 'Server','Bench','Plan') {
    if ($Layout -eq 'FastPrefill') {
        # This is calibrated for a single RTX 5060 and the Mini IQ2_XXS file.
        # The larger graph and SWA ring need about 395 MiB more than FastDecode.
        # Decide before creating the context. Never resize a live SWA ring.
        $freeMiB = 0
        $smi = Get-Command nvidia-smi.exe -CommandType Application -ErrorAction SilentlyContinue
        if ($smi) {
            $reading = @(& $smi.Source --query-gpu=memory.free --format=csv,noheader,nounits 2>$null)
            if ($LASTEXITCODE -eq 0 -and $reading.Count -eq 1) {
                [void][int]::TryParse($reading[0], [ref]$freeMiB)
            }
        }
        if ($freeMiB -ge 7168) {
            $ubatch = 2048
            Write-Host "HKV GPU free=$freeMiB MiB before model load"
        } else {
            Write-Warning "HKV cannot confirm 7168 MiB free on a single GPU (reading=$freeMiB MiB). Using FastDecode ubatch=1024."
        }
    }
    Write-Host "HKV requested=$Layout mode=ram-only policy=$Policy layers=$layers pin_mib=$pin batch=2048 ubatch=$ubatch"
    if ($Action -eq 'Plan') { return }
}
$settings = @{
    LLAMA_HKV_MODE = 'ram-only'
    LLAMA_HKV_LAYERS = $layers
    LLAMA_HKV_PIN_MIB = $pin
    LLAMA_HKV_RATES = '1'
    LLAMA_HKV_POLICY = $Policy
    LLAMA_HKV_REFRESH = "$Refresh"
    LLAMA_HKV_RAM_MIB = '1792'
    LLAMA_HKV_METER = '1'
    LLAMA_MMAP_TRIM_GPU = '1'
    LLAMA_INKLING_BANDED = '1'
    LLAMA_INKLING_BANDED_CAUSAL = '1'
    LLAMA_INKLING_BANDED_POS = '1'
    LLAMA_INKLING_FUSED_CLIP = '1'
    PATH = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64;$env:PATH"
}
$old = @{}
try {
    foreach ($key in $settings.Keys) {
        $old[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
        [Environment]::SetEnvironmentVariable($key, $settings[$key], 'Process')
    }
    # FastDecode trades GPU experts 13 and 14 for three more resident KV pairs.
    $experts = 'blk\.(0|1|2|3|4|5|15|16|17|18|19|20|21|22|23)\.ffn_(gate_up|down)_exps=CPU'
    if ($fast) {
        $experts = 'blk\.(0|1|2|3|4|5|13|14|15|16|17|18|19|20|21|22|23)\.ffn_(gate_up|down)_exps=CPU'
    }
    $base = @('-m', $Model, '-ngl', '99', '-ot', $experts, '-t', '8', '-ctk', 'q4_0', '-ctv', 'q4_0',
              '-fa', 'on', '-b', '2048', '-ub', "$ubatch", '-lm', 'mmap')
    switch ($Action) {
        'Bench' {
            & (Join-Path $Bin 'llama-bench.exe') @base --repack 0 -p 0 -n 0 -pg '262016,128' -r 1 --no-warmup
        }
        'Quality' {
            & (Join-Path $Bin 'test-hkv-inkling.exe') $Model q4_0
        }
        'Compare' {
            & (Join-Path $Bin 'test-hkv-inkling.exe') $Model q4_0 --compare-layouts
        }
        'ComparePrefill' {
            & (Join-Path $Bin 'test-hkv-inkling.exe') $Model q4_0 --compare-prefill
        }
        'Compare256K' {
            & (Join-Path $Bin 'test-hkv-inkling.exe') $Model q4_0 --compare-prefill-256k
        }
        'Check' {
            & (Join-Path $Bin 'test-hkv-lite.exe')
            if ($LASTEXITCODE -ne 0) { throw 'HKV index test failed' }
            & (Join-Path $Bin 'llama-server.exe') --help | Select-String -Pattern 'hkv-'
        }
        'Server' {
            & (Join-Path $Bin 'llama-server.exe') @base --no-repack --fit off -c 262144 -np 1 -tb 8 --jinja `
                --hkv-mode ram-only --hkv-layers $layers --hkv-ram-mib 1792 --hkv-pin-mib $pin --hkv-policy $Policy --hkv-refresh $Refresh `
                --cache-prompt --cache-ram 0 --ctx-checkpoints 2 --no-context-shift --host 127.0.0.1 --port $Port
        }
    }
    if ($LASTEXITCODE -ne 0) { throw "HKV $Action failed with exit code $LASTEXITCODE" }
} finally {
    foreach ($key in $old.Keys) { [Environment]::SetEnvironmentVariable($key, $old[$key], 'Process') }
}
