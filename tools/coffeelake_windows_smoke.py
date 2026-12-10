#!/usr/bin/env python3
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

"""Check the Windows DLL builds and execute the four patched XNNPACK paths."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


REPO = Path(__file__).resolve().parent.parent
KERNEL_SOURCE = re.compile(
    r"(?:^|[/\\])((?:qd8-f32|qs8)-(?:qc2w-gemm-1x8c8-minmax-avx2-madd"
    r"|qc4w-gemm-1x8c8-minmax-avx2-madd-prfm)[.]c)$")
KERNELS = {
    "qd8-f32-qc2w-gemm-1x8c8-minmax-avx2-madd.c": "QC2W",
    "qs8-qc2w-gemm-1x8c8-minmax-avx2-madd.c": "QC2W",
    "qd8-f32-qc4w-gemm-1x8c8-minmax-avx2-madd-prfm.c": "QC4W",
    "qs8-qc4w-gemm-1x8c8-minmax-avx2-madd-prfm.c": "QC4W",
}
BUILDS = {
    "base": (),
    "qc2w": ("QC2W",),
    "qc2w_qc4w": ("QC2W", "QC4W"),
}
DISPATCH_TESTS = {
    "Qs8Qc2w": "qs8_qc2w",
    "Qd8F32Qc2w": "qd8_f32_qc2w",
    "Qs8Qc4w": "qs8_qc4w",
    "Qdu8F32Qc4w": "qd8_f32_qc4w",
}


def run_bazel(command, *args, capture=False):
  # A .cmd shim reparses the aquery expression through cmd.exe.
  executable = shutil.which("bazelisk.exe") or shutil.which("bazel.exe")
  if executable is None:
    raise RuntimeError("Install the native Bazelisk executable before running the smoke test")
  output_base = os.environ.get("BAZEL_OUTPUT_BASE")
  startup = [f"--output_base={output_base}"] if output_base else []
  result = subprocess.run(
      [executable, *startup, *command, "-c", "opt", "--config=windows_x86_64", *args],
      cwd=REPO, check=True, text=True,
      stdout=subprocess.PIPE if capture else None,
  )
  return result.stdout


def check_compile_actions(enabled, graph):
  seen = set()
  for action in graph.get("actions", []):
    args = []
    for argument in action.get("arguments", []):
      argument = argument.strip('"')
      if argument.startswith("@"):
        # MSVC compile actions hold their arguments in an on-disk response file.
        # Bazel 7.6 does not include this file's contents in the aquery graph.
        args.extend((REPO / argument[1:]).read_text(encoding="utf-8").splitlines())
      else:
        args.append(argument)
    sources = {match[1] for arg in args
               if (match := KERNEL_SOURCE.search(arg.strip('"')))}
    if not sources:
      continue
    if len(sources) != 1:
      raise RuntimeError(f"Expected one XNNPACK source in a compile action: {sources}")
    source = sources.pop()
    seen.add(source)
    macro = KERNELS[source]
    expected = {macro} if macro in enabled else set()
    actual = {kind for kind in ("QC2W", "QC4W") if any(
        arg.strip('"').removeprefix("/").removeprefix("-").split("=", 1)[0]
        == f"DLITERT_LM_COFFEELAKE_{kind}" for arg in args)}
    if actual != expected:
      raise RuntimeError(f"{source}: expected {expected}, found {actual}")
  if seen != KERNELS.keys():
    raise RuntimeError(f"Bazel compile actions missing: {sorted(KERNELS.keys() - seen)}")


def smoke_dlls(output):
  libraries = []
  filenames = "|".join(name.replace(".", "[.]") for name in KERNELS)
  # aquery matches the entire execution path, including the external repo.
  query = f'inputs(".*({filenames})$", mnemonic("CppCompile", deps(//c:litert-lm)))'
  for label, enabled in BUILDS.items():
    print(f"Checking {label} Windows DLL", flush=True)
    configs = [f"--config=coffeelake_{kind.lower()}" for kind in enabled]
    graph = run_bazel(("aquery",), *configs, "--output=jsonproto", query, capture=True)
    run_bazel(("build",), *configs, "--materialize_param_files", "//c:litert-lm")
    check_compile_actions(enabled, json.loads(graph))
    print(f"{label}: expected defines verified for all four sources", flush=True)
    target = output / f"{label}.dll"
    shutil.copyfile(REPO / "bazel-bin/c/litert-lm.dll", target)
    libraries.extend(("--library", f"{label}={target}"))

  subprocess.run([
      sys.executable, str(REPO / "tools/benchmark_cpu.py"),
      "--model", str(REPO / "runtime/testdata/test_lm.litertlm"),
      *libraries, "--threads", "2", "--case", "128:4", "--decode", "4",
      "--runs", "1", "--no-cache", "--out", str(output / "decode"),
  ], cwd=REPO, check=True)


def smoke_dispatch():
  # The test fixture limits XNNPACK to the runner's detected AVX2-era ISAs.
  run_bazel(
      ("build",), "--config=coffeelake_qc2w", "--config=coffeelake_qc4w",
      "--per_file_copt=(fully-connected-nc[.]cc|"
      "qc[24]w-gemm-1x8c8-minmax-avx2-madd(-prfm)?[.]c)$"
      "@-DLITERT_LM_COFFEELAKE_TRACE",
      "@XNNPACK//test/operators:fully_connected_nc_test",
  )
  # The Bazel Windows test log ended mid-suite while reporting a pass. Capture
  # the process output and exit status directly, then check each test and trace.
  test = REPO / "bazel-bin/external/XNNPACK/test/operators/fully_connected_nc_test.exe"
  result = subprocess.run(
      [test, "--gtest_filter=CoffeeLakeDispatch.*"], cwd=REPO, text=True,
      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=60,
  )
  print(result.stdout, flush=True)
  if result.returncode:
    raise RuntimeError(f"XNNPACK dispatch test exited with 0x{result.returncode:08X}")
  passed = set(re.findall(r"^\[ +OK +\] CoffeeLakeDispatch\.(\w+)",
                          result.stdout, re.MULTILINE))
  traced = set(re.findall(r"coffeelake-dispatch: (\w+)", result.stdout))
  missing = {test for test, marker in DISPATCH_TESTS.items()
             if test not in passed or marker not in traced}
  if missing:
    raise RuntimeError(f"Missing a pass or trace for {sorted(missing)}")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, help="Directory for DLLs and decode logs")
  parser.add_argument("--check", choices=("all", "dlls", "dispatch"), default="all")
  args = parser.parse_args()
  if os.name != "nt":
    raise SystemExit("The DLL smoke test requires Windows x64")
  try:
    if args.check in ("all", "dlls"):
      # Keep Bazel and DLL paths short on Windows.
      output = args.output or Path(tempfile.mkdtemp(prefix="litert-smoke-"))
      output.mkdir(parents=True, exist_ok=True)
      print(f"DLL smoke logs: {output}", flush=True)
      smoke_dlls(output)
    if args.check in ("all", "dispatch"):
      smoke_dispatch()
  except subprocess.CalledProcessError as error:
    if error.stdout:
      print(error.stdout, file=sys.stderr)
    raise


if __name__ == "__main__":
  main()
