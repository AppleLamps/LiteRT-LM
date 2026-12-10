# Copyright 2026 The ODML Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

<#
.SYNOPSIS
One-command A/B of the Coffee Lake kernel flags against the same tree without them.

.DESCRIPTION
Builds //c:litert-lm three times from this checkout: plain, with
--config=coffeelake_qc2w (the INT2 kernels), and with both
--config=coffeelake_qc2w and --config=coffeelake_qc4w (the INT2 and INT4
kernels), so the only differences between the DLLs are those flags. Then runs
interleaved fixed-count and greedy streaming trials. The report compares
throughput, request latency, time to first streamed text, and greedy outputs.

Needs Bazelisk, the Visual Studio C++ toolchain (see docs/coffeelake-cpu.md)
and Python 3.11 or newer. The first run creates a virtual environment with
litert-lm-api 0.20.1 under the output directory's parent.

.EXAMPLE
pwsh -NoProfile -File tools\coffeelake_ab.ps1 -Model D:\lab\models\gemma-4-E2B-it.litertlm

.EXAMPLE
# Reuse DLLs from an earlier run and only re-measure.
pwsh -NoProfile -File tools\coffeelake_ab.ps1 -Model D:\lab\models\gemma-4-E2B-it.litertlm `
    -BaseDll D:\lab\coffeelake-ab\20261209-1700\base.dll `
    -CandidateDll D:\lab\coffeelake-ab\20261209-1700\qc2w.dll `
    -CombinedDll D:\lab\coffeelake-ab\20261209-1700\qc2w_qc4w.dll
#>
param(
    [Parameter(Mandatory)][string]$Model,
    [string]$OutputRoot,
    [int[]]$Threads = @(2, 4, 6),
    [int]$Runs = 5,
    [int]$Decode = 128,
    [int]$ShortDecode = 0,
    [string]$Python = 'python',
    [string]$BaseDll,
    [string]$CandidateDll,
    [string]$CombinedDll
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
if ($ShortDecode -lt 0 -or ($ShortDecode -gt 0 -and $ShortDecode -ge $Decode)) {
    throw '-ShortDecode must be positive and less than -Decode when specified.'
}
if ($ShortDecode -eq 0 -and $Decode -gt 1) {
    $ShortDecode = [Math]::Min(32, [Math]::Floor($Decode / 2))
}

function Invoke-Checked {
    param([string]$What, [scriptblock]$Command)
    & $Command
    if ($LASTEXITCODE) { throw "$What failed with exit code $LASTEXITCODE" }
}

$Model = (Resolve-Path -LiteralPath $Model).Path
if (-not $OutputRoot) {
    $OutputRoot = Join-Path (Split-Path -Parent $Model) 'coffeelake-ab'
}
New-Item -ItemType Directory -Path $OutputRoot -Force | Out-Null
$OutputRoot = (Resolve-Path -LiteralPath $OutputRoot).ProviderPath
$out = Join-Path $OutputRoot (Get-Date -Format 'yyyyMMdd-HHmmss')
New-Item -ItemType Directory -Path $out | Out-Null
Write-Output "Results go to $out"

# 1. Build the DLLs from the same tree, or reuse existing DLLs.
if ($BaseDll -or $CandidateDll) {
    if (-not ($BaseDll -and $CandidateDll)) {
        throw 'Pass both -BaseDll and -CandidateDll (and optionally -CombinedDll), or none.'
    }
    $base = (Resolve-Path -LiteralPath $BaseDll).Path
    $candidate = (Resolve-Path -LiteralPath $CandidateDll).Path
    $combined = if ($CombinedDll) { (Resolve-Path -LiteralPath $CombinedDll).Path } else { $null }
} elseif ($CombinedDll) {
    throw 'Pass -CombinedDll together with -BaseDll and -CandidateDll.'
} else {
    if (-not (Get-Command bazelisk -ErrorAction SilentlyContinue)) {
        throw 'bazelisk is not on PATH. See docs/coffeelake-cpu.md for the build setup.'
    }
    $bazelStartup = @()
    if ($env:BAZEL_OUTPUT_BASE) {
        $bazelStartup += "--output_base=$env:BAZEL_OUTPUT_BASE"
    }
    $base = Join-Path $out 'base.dll'
    $candidate = Join-Path $out 'qc2w.dll'
    $combined = Join-Path $out 'qc2w_qc4w.dll'
    Push-Location -LiteralPath $repo
    try {
        Write-Output 'Building the baseline DLL'
        Invoke-Checked 'Baseline build' {
            bazelisk @bazelStartup build -c opt --config=windows_x86_64 //c:litert-lm
        }
        Copy-Item -LiteralPath 'bazel-bin/c/litert-lm.dll' -Destination $base
        Write-Output 'Building the coffeelake_qc2w DLL'
        Invoke-Checked 'Coffee Lake build' {
            bazelisk @bazelStartup build -c opt --config=windows_x86_64 --config=coffeelake_qc2w //c:litert-lm
        }
        Copy-Item -LiteralPath 'bazel-bin/c/litert-lm.dll' -Destination $candidate
        Write-Output 'Building the coffeelake_qc2w + coffeelake_qc4w DLL'
        Invoke-Checked 'Coffee Lake INT2 + INT4 build' {
            bazelisk @bazelStartup build -c opt --config=windows_x86_64 --config=coffeelake_qc2w --config=coffeelake_qc4w //c:litert-lm
        }
        Copy-Item -LiteralPath 'bazel-bin/c/litert-lm.dll' -Destination $combined
    } finally {
        Pop-Location
    }
}
$baseHash = (Get-FileHash -LiteralPath $base -Algorithm SHA256).Hash
$candidateHash = (Get-FileHash -LiteralPath $candidate -Algorithm SHA256).Hash
if ($baseHash -eq $candidateHash) {
    throw 'The base and qc2w DLLs are identical, so the coffeelake_qc2w flag had no effect.'
}
if ($combined) {
    $combinedHash = (Get-FileHash -LiteralPath $combined -Algorithm SHA256).Hash
    if ($combinedHash -eq $candidateHash) {
        throw 'The qc2w and qc2w_qc4w DLLs are identical, so the coffeelake_qc4w flag had no effect.'
    }
}

# 2. Python with the pinned bindings.
Invoke-Checked 'Python 3.11 check' {
    & $Python -c 'import sys; sys.exit(sys.version_info < (3, 11))'
}
$venv = Join-Path $OutputRoot '.venv'
$venvPython = Join-Path $venv 'Scripts/python.exe'
if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    Write-Output "Creating $venv"
    Invoke-Checked 'venv creation' { & $Python -m venv $venv }
}
# No double quotes inside: Windows PowerShell 5.1 drops them from native arguments.
$hasBindings = 'import importlib.metadata as m, sys; sys.exit(not any(' +
    '(d.metadata[''Name''] or '''').lower().replace(''_'', ''-'') == ''litert-lm-api'' ' +
    'and d.version == ''0.20.1'' for d in m.distributions()))'
& $venvPython -c $hasBindings
if ($LASTEXITCODE) {
    Invoke-Checked 'pip install' {
        & $venvPython -m pip install --disable-pip-version-check litert-lm-api==0.20.1
    }
}

$driver = Join-Path $repo 'tools/benchmark_cpu.py'
$libraries = @('--library', "base=$base", '--library', "qc2w=$candidate")
$candidates = @('--candidate', 'qc2w')
if ($combined) {
    $libraries += @('--library', "qc2w_qc4w=$combined")
    $candidates += @('--candidate', 'qc2w_qc4w')
}

# 3. Speed: synthetic 256-token prefill, then decode, interleaved trials.
$speed = Join-Path $out 'speed'
$weights = Join-Path $out 'weights'
Write-Output 'Measuring speed (this takes a while; keep other work off the machine)'
Invoke-Checked 'Speed run' {
    & $venvPython $driver --model $Model @libraries --threads @Threads `
        --case 1024:256 --decode $Decode --runs $Runs --cache-root $weights --out $speed
}

# 4. Stream the same greedy prompt at both reply lengths and all thread counts.
$prompt = Join-Path $out 'prompt.txt'
$text = "Explain in a few paragraphs how a CPU cache hierarchy affects the " +
        "speed of matrix-vector multiplication, with one concrete example.`n"
[System.IO.File]::WriteAllText($prompt, $text, (New-Object System.Text.UTF8Encoding $false))
$quality = Join-Path $out 'quality'
$replyLengths = @('--decode', $Decode)
if ($ShortDecode) { $replyLengths += @('--decode', $ShortDecode) }
Write-Output 'Measuring and comparing greedy streamed replies'
Invoke-Checked 'Streaming run' {
    & $venvPython $driver --model $Model @libraries --prompt-file $prompt --stream `
        --threads @Threads --case 1024:0 @replyLengths --runs $Runs --cache-root $weights --out $quality
}

# 5. Report.
$report = Join-Path $out 'report.txt'
& $venvPython -I (Join-Path $repo 'tools/coffeelake_ab_report.py') $speed $quality @candidates |
    Tee-Object -FilePath $report
$status = $LASTEXITCODE
Write-Output "Saved $report"
exit $status
