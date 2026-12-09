param(
    [Parameter(Mandatory)][string]$XnnpackSource,
    [Parameter(Mandatory)][string]$PthreadpoolSource,
    [Parameter(Mandatory)][string]$OutputDirectory
)

$ErrorActionPreference = 'Stop'
$include = Join-Path $XnnpackSource 'include'
$poolInclude = Join-Path $PthreadpoolSource 'include'
$probe = Join-Path $PSScriptRoot 'benchmark_cpu_qc2w.cc'
if (-not (Test-Path -LiteralPath (Join-Path $poolInclude 'pthreadpool.h') -PathType Leaf)) {
    throw 'Pass the pthreadpool source directory.'
}
if (-not (Get-Command clang -ErrorAction SilentlyContinue) -or
    -not (Get-Command clang++ -ErrorAction SilentlyContinue)) {
    throw 'The probe requires native LLVM-MinGW clang and clang++ on PATH.'
}
New-Item -ItemType Directory -Path $OutputDirectory -Force | Out-Null
$flags = @('-O3', '-mavx2', '-mfma', '-I', $XnnpackSource, '-I', $include,
           '-I', $poolInclude)
$variants = @(
    @{ Name = 'qd8-f32'; Symbol = 'xnn_qd8_f32_qc2w_gemm_minmax_ukernel_1x8c8__avx2_madd'; Mode = @() },
    @{ Name = 'qs8'; Symbol = 'xnn_qs8_qc2w_gemm_minmax_fp32_ukernel_1x8c8__avx2_madd'; Mode = @('-DQC2W_STATIC_QUANTIZATION') }
)
foreach ($variant in $variants) {
    $prefix = "$($variant.Name)-qc2w-gemm"
    $source = Join-Path $XnnpackSource "src/$prefix/gen/$prefix-1x8c8-minmax-avx2-madd.c"
    if (-not (Test-Path -LiteralPath $source -PathType Leaf) -or
        -not (Select-String -LiteralPath $source -Pattern 'LITERT_LM_COFFEELAKE_QC2W' -Quiet)) {
        throw 'Pass the XNNPACK source with coffeelake_qc2w.patch applied.'
    }
    $baseline = Join-Path $OutputDirectory "$prefix-original.o"
    $optimized = Join-Path $OutputDirectory "$prefix-coffeelake.o"
    $exe = Join-Path $OutputDirectory "$prefix-probe.exe"
    $mode = $variant.Mode
    $rename = "-D$($variant.Symbol)=litert_lm_coffeelake_qc2w_probe"
    clang -std=c11 -DNDEBUG @flags -c $source -o $baseline
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    clang -std=c11 -DNDEBUG @flags -DLITERT_LM_COFFEELAKE_QC2W $rename -c $source -o $optimized
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    clang++ -std=c++20 @flags @mode $probe $baseline $optimized -o $exe
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
    Write-Output $prefix
    & $exe
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
