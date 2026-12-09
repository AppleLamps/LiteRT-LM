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
One-command A/B of --config=coffeelake_qc2w against the same tree without it.

.DESCRIPTION
Builds //c:litert-lm twice from this checkout, once plain and once with
--config=coffeelake_qc2w, so the only difference between the two DLLs is the
Coffee Lake kernel flag. Then runs tools/benchmark_cpu.py on both DLLs with
interleaved trials, runs a greedy fixed-prompt check, and prints the decode
change per thread count and whether the generated text matched.

Needs Bazelisk, the Visual Studio C++ toolchain (see docs/coffeelake-cpu.md)
and Python 3.11 or newer. The first run creates a virtual environment with
litert-lm-api 0.20.1 under the output directory's parent.

.EXAMPLE
pwsh -NoProfile -File tools\coffeelake_ab.ps1 -Model D:\lab\models\gemma-4-E2B-it.litertlm

.EXAMPLE
# Reuse DLLs from an earlier run and only re-measure.
pwsh -NoProfile -File tools\coffeelake_ab.ps1 -Model D:\lab\models\gemma-4-E2B-it.litertlm `
    -BaseDll D:\lab\coffeelake-ab\20261209-1700\base.dll `
    -CandidateDll D:\lab\coffeelake-ab\20261209-1700\qc2w.dll
#>
param(
    [Parameter(Mandatory)][string]$Model,
    [string]$OutputRoot,
    [int[]]$Threads = @(2, 4, 6),
    [int]$Runs = 5,
    [int]$Decode = 128,
    [string]$Python = 'python',
    [string]$BaseDll,
    [string]$CandidateDll
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot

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
$out = Join-Path $OutputRoot (Get-Date -Format 'yyyyMMdd-HHmmss')
New-Item -ItemType Directory -Path $out | Out-Null
Write-Output "Results go to $out"

# 1. Two DLLs from the same tree.
if ($BaseDll -or $CandidateDll) {
    if (-not ($BaseDll -and $CandidateDll)) {
        throw 'Pass both -BaseDll and -CandidateDll, or neither.'
    }
    $base = (Resolve-Path -LiteralPath $BaseDll).Path
    $candidate = (Resolve-Path -LiteralPath $CandidateDll).Path
} else {
    if (-not (Get-Command bazelisk -ErrorAction SilentlyContinue)) {
        throw 'bazelisk is not on PATH. See docs/coffeelake-cpu.md for the build setup.'
    }
    $base = Join-Path $out 'base.dll'
    $candidate = Join-Path $out 'qc2w.dll'
    Push-Location -LiteralPath $repo
    try {
        Write-Output 'Building the baseline DLL'
        Invoke-Checked 'Baseline build' {
            bazelisk build -c opt --config=windows_x86_64 //c:litert-lm
        }
        Copy-Item -LiteralPath 'bazel-bin/c/litert-lm.dll' -Destination $base
        Write-Output 'Building the coffeelake_qc2w DLL'
        Invoke-Checked 'Coffee Lake build' {
            bazelisk build -c opt --config=windows_x86_64 --config=coffeelake_qc2w //c:litert-lm
        }
        Copy-Item -LiteralPath 'bazel-bin/c/litert-lm.dll' -Destination $candidate
    } finally {
        Pop-Location
    }
}
$baseHash = (Get-FileHash -LiteralPath $base -Algorithm SHA256).Hash
$candidateHash = (Get-FileHash -LiteralPath $candidate -Algorithm SHA256).Hash
if ($baseHash -eq $candidateHash) {
    throw 'The two DLLs are identical, so the coffeelake_qc2w flag had no effect.'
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

# 3. Speed: synthetic 256-token prefill, then decode, interleaved trials.
$speed = Join-Path $out 'speed'
Write-Output 'Measuring speed (this takes a while; keep other work off the machine)'
Invoke-Checked 'Speed run' {
    & $venvPython $driver --model $Model @libraries --threads @Threads `
        --case 1024:256 --decode $Decode --runs $Runs --out $speed
}

# 4. Quality: greedy decode on a fixed prompt must give the same text.
$prompt = Join-Path $out 'prompt.txt'
$text = "Explain in a few paragraphs how a CPU cache hierarchy affects the " +
        "speed of matrix-vector multiplication, with one concrete example.`n"
[System.IO.File]::WriteAllText($prompt, $text, (New-Object System.Text.UTF8Encoding $false))
$quality = Join-Path $out 'quality'
Write-Output 'Checking that both builds generate the same text'
Invoke-Checked 'Quality run' {
    & $venvPython $driver --model $Model @libraries --prompt-file $prompt `
        --threads 4 --case 2048:0 --decode 64 --runs 1 --out $quality
}

# 5. Report.
$report = Join-Path $out 'report.txt'
& $venvPython -I (Join-Path $repo 'tools/coffeelake_ab_report.py') $speed $quality |
    Tee-Object -FilePath $report
$status = $LASTEXITCODE
Write-Output "Saved $report"
exit $status
