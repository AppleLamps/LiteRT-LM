# CPU inference on Coffee Lake

The target is single-user, batch-one text inference on an Intel Core i7-8700K
with six physical cores, 12 logical CPUs and a 12 MiB last-level cache. The
measurements below were made on that CPU with 24 GB of DDR4 and Windows 11 Pro
build 26300. Windows 10 22H2 and WSL2 are separate environments to validate.

## Source baseline and Windows build

Google's baseline is
`ee84e411228e884cc70b749a4c816b1b31da9f5a`, which also matches the fork's
starting point. The published Windows wheel benchmark uses LiteRT-LM 0.20.1,
whose source is `e88157cd09316fbc8d55956c9e46a05c61c31f42`.
[Google baseline](https://github.com/google-ai-edge/LiteRT-LM/tree/ee84e411228e884cc70b749a4c816b1b31da9f5a)
[Release v0.20.1](https://github.com/google-ai-edge/LiteRT-LM/releases/tag/v0.20.1)

Use Git with LFS, Bazelisk and the Visual Studio 2022 C++ toolchain with a
Windows SDK. Set `BAZEL_VC` to the Visual Studio `VC` directory if Bazel
cannot discover it. Set `BAZEL_SH` to Git for Windows' `usr/bin/bash.exe` for
Bazel's generation rules. Put the Git shell directory first on `PATH` so
TensorFlow's repository rules resolve the same `bash`. Use a short path on a
drive with room for several gigabytes of dependencies and build outputs.
A slow Bazel download can be supplied through
`--distdir` using the exact archive and checksum from `WORKSPACE`.
[Upstream Windows build instructions](getting-started/build-and-run.md)

From this branch, build the two native artifacts in the following order.
Use fresh directories for the copied DLLs so each benchmark has an immutable
artifact. Set `$lab` to an existing scratch directory.

```powershell
$revision = 'ee84e411228e884cc70b749a4c816b1b31da9f5a'
$baseline = Join-Path $lab 'baseline-source'
git worktree add --detach $baseline $revision
Push-Location -LiteralPath $baseline
bazelisk build -c opt --config=windows_x86_64 //c:litert-lm
if ($LASTEXITCODE) { throw 'Baseline build failed' }
Copy-Item -LiteralPath 'bazel-bin/c/litert-lm.dll' -Destination (Join-Path $lab 'baseline.dll')
Pop-Location
bazelisk build -c opt --config=windows_x86_64 --config=coffeelake_qc2w //c:litert-lm //runtime/engine:litert_lm_advanced_main
if ($LASTEXITCODE) { throw 'Coffee Lake build failed' }
Copy-Item -LiteralPath 'bazel-bin/c/litert-lm.dll' -Destination (Join-Path $lab 'coffeelake.dll')
```

The Coffee Lake build flag affects two existing AVX2 one-row, INT2-weight
XNNPACK microkernels. One has FP32 output with dynamic activation quantization.
The other uses statically quantized INT8 activations and INT8 output. Both
retain the delegate's CPU feature dispatch. The flag is supported by the Bazel
build in this branch.

## Benchmark procedure

The Python driver starts each trial in a new process, warms the configured
weight cache once per configuration, then interleaves the recorded repetitions
in a fixed randomized order. It saves a JSON record and log for each trial,
model and native-library SHA-256 hashes, and medians with observed minima and
maxima. The engine's prefill and decode rates are separate from the measured
request latency and model initialization time. CPU utilization is process CPU
time divided by request wall time and expressed in busy logical cores.
Working set and commit are process peaks, including initialization. A `--no-cache`
run measures a different cache policy. The procedure leaves filesystem caching
to Windows.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install litert-lm-api==0.20.1
$python = '.venv/Scripts/python.exe'
$models = @('--model', "$lab/models/gemma-4-E2B-it.litertlm",
            '--model', "$lab/models/gemma-4-E4B-it.litertlm",
            '--model', "$lab/models/qwen3_8b_mixed_int4.litertlm")
& $python tools/benchmark_cpu.py @models --threads 1 2 3 4 6 8 12 --case 1024:256 --case 4096:1024 --decode 128 --runs 5 --out "$lab/wheel-matrix"
& $python tools/benchmark_cpu.py @models --library "upstream=$lab/baseline.dll" --library "qc2w=$lab/coffeelake.dll" --threads 2 4 --case 1024:256 --case 4096:1024 --decode 128 --runs 5 --out "$lab/source-ab"
```

Use an isolated measurement period for the definitive comparison. Some runs in
this report overlap the initial native build. Capture per-op profiling in a
separate run because the profiler changes execution overhead.

```powershell
$main = 'bazel-bin/runtime/engine/litert_lm_advanced_main.exe'
& $main --backend=cpu --sampler_backend=cpu --model_path="$lab/models/gemma-4-E2B-it.litertlm" --num_cpu_threads=2 --max_num_tokens=1024 --benchmark --benchmark_prefill_tokens=256 --benchmark_decode_tokens=64 --speculative_decoding=off --enable_profiling
```

For output checks, put a fixed prompt and candidate continuation into separate
UTF-8 files. The driver records the greedy text SHA-256 and the per-token log
probabilities for the continuation. Compare token counts, hashes and score
deltas across builds. A small prompt set tests a small part of model behavior.

```powershell
& $python tools/benchmark_cpu.py --model "$lab/models/gemma-4-E2B-it.litertlm" --library "upstream=$lab/baseline.dll" --library "qc2w=$lab/coffeelake.dll" --prompt-file "$lab/prompt.txt" --score-file "$lab/score.txt" --threads 2 4 --case 512:0 --case 4096:0 --decode 32 --runs 3 --out "$lab/quality-ab"
```

### Models

| Model artifact | Hugging Face revision | SHA-256 |
| --- | --- | --- |
| [Gemma 4 E2B IT LiteRT-LM](https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/tree/2e12bfd869b2962984f97a1f2a26807316d534cc) | `2e12bfd869b2962984f97a1f2a26807316d534cc` | `181938105e0eefd105961417e8da75903eacda102c4fce9ce90f50b97139a63c` |
| [Gemma 4 E4B IT LiteRT-LM](https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm/tree/f254b5ba6e36f7d89cc7892e268e9877bc20f0a0) | `f254b5ba6e36f7d89cc7892e268e9877bc20f0a0` | `0b2a8980ce155fd97673d8e820b4d29d9c7d99b8fa6806f425d969b145bd52e0` |
| [Qwen3 8B mixed INT4 LiteRT-LM](https://huggingface.co/litert-community/Qwen3-8B/tree/0c83ba17db1e6dab41d400da0f3bd8e86a690e81) | `0c83ba17db1e6dab41d400da0f3bd8e86a690e81` | `cb4e6d0de4bbf6656d177812cf0c6a983967dedd17e7f88e84b901c3a9862a42` |
| [Gemma 4 E2B IT llama.cpp Q4_0](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF/tree/2a8538c2e2d4687953a86c422c7c623cfd022880) | `2a8538c2e2d4687953a86c422c7c623cfd022880` | `8e30dff3ac4c8434c49a7036fa15564bdbb6044e42bf04550bf1a096ad7e6a52` |

The GGUF comparison uses the same model family with different weight
quantization and runtime context allocation. It is a throughput reference.
Use the Windows CPU x64 archive from
[llama.cpp b13093](https://github.com/ggml-org/llama.cpp/releases/tag/b13093).

```powershell
$llama = "$lab/llama-b13093/llama-bench.exe"
& $llama -m "$lab/models/gemma-4-E2B-it-Q4_0.gguf" -dev none -ngl 0 -nkvo 1 -nopo 1 -t 4,6,8,12 -p 256 -n 64 -pg 256,64 -r 3 -o json
```

## Pipeline and pressure points

1. The engine loads the `.litertlm` container, tokenizer, metadata and model
   resources, sets the available context, and creates LiteRT compiled models.
   The Windows CPU backend delegates supported operations to XNNPACK and uses
   LiteRT CPU kernels for remaining operations.
   [Executor factory](../runtime/executor/llm_litert_compiled_model_executor_factory.cc)
   [CPU build configuration](../.bazelrc)
2. Prefill looks up token embeddings, runs a prefill signature for a block
   of prompt tokens and fills KV state. A projection can reuse its weights over
   multiple input rows. The measured E2B prefill responds positively to more CPU
   threads up to four in the small-pool sweep.
   [Session task implementation](../runtime/core/tasks.cc)
3. Plain decode reuses KV state, runs the batch-one decode signature, takes
   logits through the CPU sampler and feeds the next token back. Existing
   optimizations include mapped packed-weight caches, dynamically quantized
   GEMM, AVX2 INT2 and INT4 kernels, mutable tensor buffers and SIMD top-k
   sampling. The MTP path can use a drafter and a multi-row verify signature.
   [Executor](../runtime/executor/llm_litert_compiled_model_executor.cc)
   [CPU sampler](../runtime/components/sampling_cpu_util.cc)
   [Pinned XNNPACK dispatch](https://github.com/google/XNNPACK/blob/edecd8af5e45bde84a36fa8220c80d6878824de2/src/configs/gemm-config.c)

The E2B file is 2.59 GB. Its decode signature has 2,068 operators and directly
references 741.94 MiB of distinct constant buffers, including 366.00 MiB of INT2
and 335.25 MiB of INT4. Fully connected operators account for 740.62 MiB of those
references. Sixty INT2 fully connected nodes have static INT8 inputs and outputs
and one uses FP32 inputs and outputs. The counts describe the FlatBuffer before delegation and agree
with the native loader's signature counts. Some composite operators refer to
other subgraphs. At 19.52 tokens/s, streaming the direct constant bytes once per
decode step would correspond to about 15.2 GB/s. That calculation omits packing,
indirect subgraphs, activations and KV traffic.

A separate AVX2 sequential-read probe with a 256 MiB working set reached about
22 GB/s on this host. The larger-than-cache weights and the decode thread
sweep make bandwidth and scheduling plausible limits. Prefill has greater
arithmetic intensity because it operates on blocks of tokens. Attention and KV
updates have context-dependent traffic. WPR exposed cache counter names but
denied CPU profiling in the current user session. Per-operation timings,
inference DRAM bandwidth, cache misses and allocator costs need direct
instrumentation before assigning bottlenecks to individual operations.

## Results

### Released Windows baseline

Gemma 4 E2B IT, 1,024-token capacity, 256 synthetic prompt tokens and 48 decode
tokens. Each row contains three measured repetitions after warmup. Throughput
is tokens/s. Latencies are in seconds.

| Threads | Prefill median [min, max] | Decode median [min, max] | Estimated first token | Request | Load | Busy logical cores |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 90.67 [82.04, 93.42] | 12.01 [11.55, 12.44] | 2.90 | 6.90 | 0.73 | 0.95 |
| 2 | 168.61 [167.97, 169.99] | 19.52 [17.84, 19.85] | 1.57 | 3.97 | 0.42 | 1.90 |
| 3 | 208.01 [186.89, 233.94] | 17.09 [16.28, 17.51] | 1.29 | 4.04 | 0.54 | 2.48 |
| 4 | 287.31 [281.83, 296.63] | 14.99 [14.33, 15.45] | 0.96 | 4.07 | 0.35 | 2.89 |

Two threads raised decode throughput by 30.2% relative to four in this sweep.
Four threads processed the prompt faster. The total request improved by about
2.5% at two threads on this 48-token request. Peak process commit was about
2.34 GiB and peak working set was about 1.14 GiB in all four configurations.
The following command reproduces this sweep with the release wheel.

```powershell
& $python tools/benchmark_cpu.py --model "$lab/models/gemma-4-E2B-it.litertlm" --threads 1 2 3 4 --case 1024:256 --decode 48 --runs 3 --out "$lab/e2b-small-pools"
```

A separate 64-token run with the same context and prefill length measured
15.36, 12.07, 9.32 and 6.81 decode tokens/s at four, six, eight and twelve threads.
Average busy logical cores were 2.92, 3.09, 3.53 and 3.55 respectively.

### AVX2 INT2 experiment

The existing kernels widen each INT2 `maddubs` pair immediately. In the static
path, a single product is between -510 and 255 after subtracting the weight
zero point. In the dynamic path, it is between -384 and 381. In either path,
four pairs fit in a signed 16-bit lane. The candidate sums four pairs before
widening and prefetches 512 packed bytes ahead within the current tile. It
keeps the packed representation, integer sums, floating point scaling and
output formats.

The probe compares the original and candidate in randomized, partial-tile
and saturation-extreme cases. It passed 348,768 bitwise output comparisons
per kernel, or 697,536 total. Seven alternating measurements gave these
effective packed-byte rates while the build was active. The larger cases
exceed this CPU's LLC.

| Kernel | Working set | Original median [min, max] GB/s | Candidate median [min, max] GB/s |
| --- | ---: | ---: | ---: |
| Dynamic FP32 output | 4.06 MiB | 7.26 [5.16, 10.29] | 11.95 [6.62, 15.99] |
| Dynamic FP32 output | 65 MiB | 6.83 [3.14, 10.84] | 7.41 [6.03, 14.04] |
| Static INT8 output | 4.03 MiB | 8.20 [6.05, 11.44] | 9.54 [7.90, 14.72] |
| Static INT8 output | 64.5 MiB | 7.71 [3.40, 10.38] | 9.15 [5.68, 11.20] |

A prior probe compared accumulation alone and prefetch distances of 128,
256 and 512 bytes. At 65 MiB it measured medians of 11.08 GB/s for the
original, 12.12 GB/s for accumulation alone and 13.90 GB/s for 512-byte
prefetch with combined accumulation on the FP32-output kernel. A model
speedup requires a same-source engine A/B.

```powershell
pwsh -NoProfile -File tools/benchmark_cpu_qc2w.ps1 -XnnpackSource "$lab/external/XNNPACK" -PthreadpoolSource "$lab/external/pthreadpool" -OutputDirectory "$lab/qc2w-probe"
```

Pass the Bazel external repository paths from a configured build of this
branch. The probe uses native LLVM-MinGW and prints CSV after its correctness
check.

On Linux with AVX2 and clang, `tools/check_qc2w_kernels.sh` fetches the pinned
XNNPACK archive, applies the `WORKSPACE` patch list, checks that every
generated `MRx8c8-avxvnni` kernel matches the patched template, and runs the
bitwise comparison for the two INT2 and two INT4 kernels. Add `--bench` to print the timing CSV as well. The
`coffeelake-qc2w-check` workflow runs the same script on GitHub-hosted runners
when the XNNPACK pin or its patches change, and weekly.

For the same-source engine A/B, run one command from a configured checkout:

```powershell
pwsh -NoProfile -File tools/coffeelake_ab.ps1 -Model "$lab/models/gemma-4-E2B-it.litertlm"
```

It builds `//c:litert-lm` from this checkout three times: plain, with
`--config=coffeelake_qc2w`, and with `--config=coffeelake_qc2w
--config=coffeelake_qc4w`, so the DLLs differ only in the kernel flags. It
then runs `tools/benchmark_cpu.py` at two, four and six threads with five
interleaved repetitions. It measures fixed-count decode and streams greedy
replies with 32- and 128-token caps on the same fixed prompt. The report
compares each flagged build with the plain DLL, and isolates INT4 by comparing
the third and second builds. The streaming rows report request time and time
from the start of prefill to arrival of the first nonempty text chunk. The
native benchmark's `time_to_first_token_in_second` field is an estimate based
on phase timings. A change marked as
within run-to-run spread has overlapping minimum and maximum ranges. The
script exits nonzero if a planned run is missing, a decode rate is invalid, or
the greedy output hashes or token counts differ. It pairs configurations by
model SHA-256 and reads the expected runs from `machine.json`. Rerun benchmarks
from older summaries that do not include the plan. Pass `-BaseDll`,
`-CandidateDll` and optionally `-CombinedDll` to re-measure existing DLLs.

Set `BAZEL_OUTPUT_BASE` to a short, writable absolute path such as `C:/b` if
MSVC reports a missing object under `bazel-out`. The smoke and A/B scripts
pass this path to Bazel before the build command.

The `Coffee Lake Windows smoke test` workflow checks all three Bazel compile
configurations, runs a CPU decode with each DLL, and verifies all four
patched AVX2 paths with XNNPACK's fully connected operators in a trace build.
Its `coffeelake-windows-dlls` artifact preserves build and decode outputs,
including diagnostics if a step fails. Use all three DLLs from a successful
decode smoke step for the local A/B.

### AVX2 INT4 experiment

`--config=coffeelake_qc4w` applies the same idea to the one-row INT4 kernels
that XNNPACK picks on AVX2 (`qd8-f32-qc4w` and `qs8-qc4w`, `1x8c8` `madd`
with prefetch). After subtracting the zero point of 8, a weight is between -8
and 7 and an activation between 0 and 255, so one `maddubs` lane is between
-4,080 and 3,570 and four summed lanes stay between -16,320 and 14,280. The
candidate handles 32 k-values per step and widens to 32 bits once instead of
four times. It is independent of `coffeelake_qc2w`; the A/B script measures
it on top of the INT2 flag because that is how it would ship.

The probe, `tools/benchmark_cpu_qc4w.cc`, passed 1,262,208 bitwise output
comparisons per kernel. On a cloud Xeon the kernel-level gain was within
run-to-run spread (7 to 13% at 8 MiB, 1 to 4% at 64 MiB).

### Same-source Gemma 4 E2B IT A/B on Coffee Lake

The three Windows DLLs from `4f2da26e` ran on an i7-8700K with Gemma 4 E2B IT
(`18193810` SHA-256 prefix) on CPU. `tools/coffeelake_ab.ps1` used `-Threads
2,4 -Runs 5 -ShortDecode 24 -Decode 128`, a single greedy prompt, and a
1,024-token context. Each setting had five interleaved measured runs after
warmup. The DLLs came from the same build source. [Windows DLL artifact](https://github.com/AppleLamps/LiteRT-LM/actions/runs/48465328918/artifacts/16367257201)

Each cell shows median decode tokens/s, seconds from prefill start to first
streamed text, and total request seconds after model initialization.

| Reply tokens | Threads | Plain | INT2 | INT2 + INT4 |
| ---: | ---: | ---: | ---: | ---: |
| 24 | 2 | 18.70 / 0.958 / 1.995 | 15.74 / 1.112 / 2.317 | 17.04 / 1.025 / 2.191 |
| 24 | 4 | 16.34 / 0.666 / 1.934 | 15.59 / 0.701 / 2.010 | 15.68 / 0.693 / 2.006 |
| 128 | 2 | 19.72 / 0.971 / 7.202 | 18.99 / 1.091 / 7.672 | 19.89 / 0.975 / 7.158 |
| 128 | 4 | 15.06 / 0.707 / 8.978 | 15.55 / 0.672 / 8.842 | 14.83 / 0.772 / 9.129 |

At each reply cap, all variants and thread counts matched the greedy output
SHA-256 and produced exactly the capped token count. All candidate decode
ranges overlapped the corresponding plain ranges. Across the four settings,
median decode rates had geometric means 5.5% lower for INT2 and 3.5% lower
for INT2 + INT4 than plain. The measured workload gave no repeatable speedup.
Both kernel flags remain opt-in.

### Worker wait policy

For short parallel dispatches, a probe using the pinned pthreadpool with
Windows condition variables found that bounded spinning increased overhead at
six, eight and twelve threads. At six threads the median dispatch was 2.62 µs
with spinning and 1.69 µs with the sleeping policy. Its streaming read
throughput was similar. The branch uses the original delegate wait policy.

A second prototype mapped the pinned pthreadpool's futex-style wait and wake
operations onto the Windows `WaitOnAddress` and `WakeByAddress` APIs. It used
the same checked dispatch and 256 MiB streaming workload. With six threads
and spinning disabled, the seven-trial dispatch median was 0.92 µs. Both
probes passed their work-count and checksum checks. These measurements used
separate binaries and were taken while unrelated work was active. The address
wait prototype needs same-session, interleaved timing and a model-level test.

### Multi-token verification

The release wheel rejected the E2B model's MTP graph at a 512-token capacity.
`DYNAMIC_UPDATE_SLICE` node 1164 failed the tensor preparation check that the
update extent fit inside the operand. At a 4,096-token capacity, the four-thread
warmups ran both ways. They produced the same 32-token greedy text and the same
10 continuation token scores. Plain decode measured 9.44 tokens/s and MTP
measured 5.31 tokens/s in those warmups. The two warmups are insufficient for a
throughput comparison. The benchmark can record the short-context failure and
continue with valid configurations using `--keep-going`.
