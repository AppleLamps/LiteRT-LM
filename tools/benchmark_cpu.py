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

"""Run interleaved CPU-only LiteRT-LM benchmarks in fresh processes."""

import argparse
import ctypes
import dataclasses
import hashlib
import importlib.metadata
import itertools
import json
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time


def digest(path):
  with path.open("rb") as source:
    return hashlib.file_digest(source, "sha256").hexdigest()


def memory_peak():
  if os.name == "nt":
    from ctypes import wintypes

    class Counters(ctypes.Structure):
      _fields_ = [
          ("cb", wintypes.DWORD),
          ("page_faults", wintypes.DWORD),
      ] + [
          (name, ctypes.c_size_t)
          for name in (
              "peak_working_set", "working_set", "peak_paged_pool",
              "paged_pool", "peak_nonpaged_pool", "nonpaged_pool",
              "commit", "peak_commit",
          )
      ]

    counter = Counters()
    counter.cb = ctypes.sizeof(counter)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    get_memory = kernel.K32GetProcessMemoryInfo
    get_memory.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD
    ]
    get_memory.restype = wintypes.BOOL
    if not get_memory(
        kernel.GetCurrentProcess(), ctypes.byref(counter), counter.cb
    ):
      raise ctypes.WinError(ctypes.get_last_error())
    return {
        "peak_working_set_bytes": counter.peak_working_set,
        "peak_commit_bytes": counter.peak_commit,
        "process_page_faults": counter.page_faults,
    }

  import resource

  peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
  if sys.platform != "darwin":
    peak *= 1024
  return {"peak_working_set_bytes": peak}


def run_worker(path, work):
  from litert_lm import Backend
  from litert_lm import Benchmark
  from litert_lm import Engine
  from litert_lm import SamplerConfig
  from litert_lm import SpeculativeDecodingConfig
  from litert_lm import SpeculativeDecodingMode
  from litert_lm import _ffi

  if work.get("affinity") is not None:
    set_affinity(work["affinity"])
  if work["library"]:
    _ffi._register_windows_dll_dir(work["library"])
    _ffi._LIB = ctypes.CDLL(work["library"])
    _ffi._setup_lib_signatures(_ffi._LIB)

  settings = dict(
      model_path=work["model"],
      backend=Backend.CPU(thread_count=work["threads"]),
      max_num_tokens=work["context"],
      cache_dir=work["cache"],
  )
  score = None
  first_text_s = None
  # Fixed-count mode uses the native benchmark's deterministic synthetic request.
  if not work["prompt_file"]:
    benchmark = Benchmark(
        **settings,
        prefill_tokens=work["prefill"],
        decode_tokens=work["decode"],
        speculative_decoding_config=SpeculativeDecodingConfig(
            mode=SpeculativeDecodingMode.OFF),
    )
    with benchmark:
      load_start = time.perf_counter()
      benchmark._get_or_create_engine()
      model_load_s = time.perf_counter() - load_start
      cpu_start, start = time.process_time(), time.perf_counter()
      info = benchmark.run()
      elapsed = time.perf_counter() - start
      cpu = time.process_time() - cpu_start
      peak = memory_peak()
    if (info.last_prefill_token_count, info.last_decode_token_count) != (
        work["prefill"], work["decode"]
    ):
      raise RuntimeError(f"Fixed token counts did not match: {info}")
    output_sha256 = None
  else:
    prompt = Path(work["prompt_file"]).read_bytes().decode("utf-8")
    load_start = time.perf_counter()
    with Engine(**settings, enable_benchmark=True) as engine:
      model_load_s = time.perf_counter() - load_start
      with engine.create_session(
          apply_prompt_template=False,
          sampler_config=SamplerConfig(top_k=1, top_p=1.0, temperature=0.0, seed=1),
          max_output_tokens=work["decode"],
          speculative_decoding_config=SpeculativeDecodingConfig(
              mode=SpeculativeDecodingMode[work["speculation"].upper()]),
      ) as session:
        cpu_start, start = time.process_time(), time.perf_counter()
        session.run_prefill([prompt])
        if work.get("stream"):
          texts = []
          for chunk in session.run_decode_async():
            if first_text_s is None:
              first_text_s = time.perf_counter() - start
            texts.extend(chunk.texts)
          texts = ["".join(texts)] if texts else []
        else:
          texts = session.run_decode().texts
        elapsed = time.perf_counter() - start
        cpu = time.process_time() - cpu_start
        info = session.get_benchmark_info()
        peak = memory_peak()
      if len(texts) != 1 or not info.last_decode_token_count:
        raise RuntimeError("The session did not produce a response")
      output_sha256 = hashlib.sha256(texts[0].encode()).hexdigest()
      if work.get("score_file"):
        target = Path(work["score_file"]).read_bytes().decode("utf-8")
        with engine.create_session(apply_prompt_template=False) as session:
          session.run_prefill([prompt])
          scoring = session.run_text_scoring(
              [target], store_token_lengths=True
          )
          score = {
              "token_scores": scoring.token_scores,
              "token_lengths": scoring.token_lengths,
              "scores": scoring.scores,
          }

  result = dict(
      **work, **dataclasses.asdict(info), **peak, model_load_s=model_load_s,
      generation_s=elapsed, cpu_s=cpu, average_busy_logical_cores=cpu / elapsed,
      output_sha256=output_sha256, score=score,
  )
  if first_text_s is not None:
    result["time_to_first_text_s"] = first_text_s
  path.write_text(json.dumps(result, allow_nan=False), encoding="utf-8")


def set_affinity(mask):
  from ctypes import wintypes

  kernel = ctypes.WinDLL("kernel32", use_last_error=True)
  kernel.GetCurrentProcess.restype = wintypes.HANDLE
  set_mask = kernel.SetProcessAffinityMask
  set_mask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
  set_mask.restype = wintypes.BOOL
  if not set_mask(kernel.GetCurrentProcess(), mask):
    raise ctypes.WinError(ctypes.get_last_error())


def summarize(trials):
  metrics = (
      "last_prefill_tokens_per_second", "last_decode_tokens_per_second",
      "time_to_first_token_in_second", "time_to_first_text_s", "model_load_s", "generation_s",
      "peak_working_set_bytes", "peak_commit_bytes", "average_busy_logical_cores",
  )
  return {
      key: {
          "median": statistics.median(values),
          "min": min(values),
          "max": max(values),
      }
      for key in metrics
      if (values := [trial[key] for trial in trials if key in trial])
  }


def parse_case(value):
  try:
    context, prefill = map(int, value.split(":"))
  except ValueError as exc:
    raise argparse.ArgumentTypeError("Expected CONTEXT:PREFILL") from exc
  if context < 1 or not 0 <= prefill < context:
    raise argparse.ArgumentTypeError("Require 0 <= PREFILL < CONTEXT")
  return context, prefill


def parse_library(value):
  if value == "wheel":
    return value, None
  name, separator, path = value.partition("=")
  if not separator or not name or not Path(path).is_file():
    raise argparse.ArgumentTypeError("Expected wheel or NAME=PATH_TO_NATIVE_LIBRARY")
  return name, str(Path(path).resolve())


def configuration_settings(config):
  model_info, library_info, (context, prefill), threads, affinity, speculation, decode = config
  model, model_hash = model_info
  label, _ = library_info
  return dict(model=str(model), model_sha256=model_hash, label=label,
              context=context, prefill=prefill, decode=decode, threads=threads,
              affinity=affinity or 0, speculation=speculation)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--model", type=Path, action="append", required=True)
  parser.add_argument("--library", type=parse_library, action="append")
  parser.add_argument("--threads", type=int, nargs="+", default=[4, 6, 8, 12])
  parser.add_argument("--case", type=parse_case, action="append")
  parser.add_argument("--decode", type=int, action="append",
                      help="Maximum decode tokens (default: 128), repeat to interleave lengths")
  parser.add_argument("--runs", type=int, default=3)
  parser.add_argument("--timeout", type=int, default=900)
  parser.add_argument("--keep-going", action="store_true",
                      help="Record failed configurations and finish other trials")
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--prompt-file", type=Path)
  parser.add_argument("--stream", action="store_true",
                      help="Measure latency to the first streamed text from --prompt-file")
  parser.add_argument("--score-file", type=Path)
  parser.add_argument("--speculation", choices=("off", "on", "adaptive"),
                      action="append")
  cache_options = parser.add_mutually_exclusive_group()
  cache_options.add_argument("--no-cache", action="store_true")
  cache_options.add_argument("--cache-root", type=Path)
  parser.add_argument("--affinity-mask", type=lambda value: int(value, 0),
                      action="append", help="Windows processor mask, or 0 for OS default")
  args = parser.parse_args()
  cases = args.case or ([(4096, 0)] if args.prompt_file else [(1024, 256), (4096, 1024)])
  libraries = args.library or [parse_library("wheel")]
  if len({label for label, _ in libraries}) != len(libraries):
    parser.error("Use unique library labels")
  affinity_masks = [mask or None for mask in args.affinity_mask or [0]]
  speculation_modes = args.speculation or ["off"]
  decode_lengths = args.decode or [128]
  if any(mask is not None and (os.name != "nt" or mask < 0) for mask in affinity_masks):
    parser.error("A nonzero affinity mask must be positive and requires Windows")
  if min(args.runs, args.timeout, *decode_lengths, *args.threads) <= 0:
    parser.error("Run counts, timeout, token count and thread counts must be positive")
  if (speculation_modes != ["off"] or args.score_file or args.stream) and not args.prompt_file:
    parser.error("Speculative decoding, text scoring and streaming require --prompt-file")
  for context, prefill in cases:
    if bool(prefill) == bool(args.prompt_file) or context < prefill + max(decode_lengths):
      parser.error("Provide a positive prefill count without a prompt, or zero with a prompt")
  paths = args.model + [path for path in (args.prompt_file, args.score_file) if path]
  if any(not path.is_file() for path in paths):
    parser.error("Every model, prompt and score path must be an existing file")
  axes = (cases, args.threads, affinity_masks, speculation_modes, decode_lengths)
  if any(len(axis) != len(set(axis)) for axis in axes):
    parser.error("Cases, thread counts, affinity masks, speculation modes and decode lengths must be unique")
  args.out.mkdir(parents=True)
  out = args.out.resolve()
  cache = args.cache_root.resolve() if args.cache_root else out / "weights"
  api_version = importlib.metadata.version("litert-lm-api")
  creationflags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
  samples = {}
  failures = []
  failed_configs = set()
  models = []
  for model in args.model:
    model = model.resolve()
    print(f"Hashing {model.name}", flush=True)
    models.append((model, digest(model)))
  if len({model_hash for _, model_hash in models}) != len(models):
    parser.error("Use one path per distinct model SHA-256")
  digests = {path: digest(Path(path)) for path in {path for _, path in libraries if path}}
  configurations = list(itertools.product(models, libraries, *axes))
  metadata = dict(
      system=platform.platform(), processor=platform.processor(),
      logical_cpus=os.cpu_count(), python=sys.version,
      api_version=api_version,
      prompt_sha256=digest(args.prompt_file) if args.prompt_file else None,
      score_sha256=digest(args.score_file) if args.score_file else None,
      expected_runs=args.runs,
      stream=args.stream,
      configurations=[configuration_settings(config) for config in configurations],
      libraries=[
          dict(label=name, path=path, sha256=digests.get(path))
          for name, path in libraries
      ],
  )
  (out / "machine.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
  order = random.Random(8700)
  for iteration in range(args.runs + 1):
    order.shuffle(configurations)
    for index, config in enumerate(configurations):
      if config in failed_configs:
        continue
      model_info, library_info, (context, prefill), threads, affinity, speculation, decode = config
      model, model_hash = model_info
      label, library = library_info
      name = f"r{iteration}-{index}"
      path = out / f"{name}.json"
      binary = digests[library] if library else f"wheel-{api_version}"
      weight_cache = cache / hashlib.sha256(
          f"{binary}/{model_hash}/{context}".encode()).hexdigest()[:24]
      if not args.no_cache:
        weight_cache.mkdir(parents=True, exist_ok=True)
      work = dict(
          model=str(model), model_sha256=model_hash, label=label, library=library,
          threads=threads, context=context, prefill=prefill, decode=decode,
          affinity=affinity, speculation=speculation,
          stream=args.stream,
          prompt_file=str(args.prompt_file.resolve()) if args.prompt_file else None,
          score_file=str(args.score_file.resolve()) if args.score_file else None,
          cache=":nocache" if args.no_cache else str(weight_cache),
          warmup=iteration == 0,
      )
      log_path = out / f"{name}.log"
      try:
        with log_path.open("wb") as log:
          subprocess.run(
              [sys.executable, str(Path(__file__).resolve()), "--worker", str(path),
               json.dumps(work)],
              stdout=log,
              stderr=subprocess.STDOUT,
              check=True,
              timeout=args.timeout,
              creationflags=creationflags,
          )
      except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        message = f"Trial {name} failed. See {log_path}"
        if not args.keep_going:
          raise RuntimeError(message) from exc
        print(message, file=sys.stderr, flush=True)
        failures.append(dict(trial=name, settings=work, log=log_path.name))
        failed_configs.add(config)
        (out / "failures.json").write_text(
            json.dumps(failures, indent=2), encoding="utf-8"
        )
        continue
      row = json.loads(path.read_text(encoding="utf-8"))
      print(f"{name} {label} {model.name} {context}/{prefill}/{decode} {threads}t "
            f"affinity={affinity} speculation={speculation} "
            f"{row['last_decode_tokens_per_second']:.2f} decode tok/s", flush=True)
      if iteration:
        samples.setdefault(config, []).append(row)

  summaries = []
  for config, rows in samples.items():
    outputs = [row for row in rows if row["output_sha256"]]
    summaries.append(dict(
        **configuration_settings(config), runs=len(rows),
        output_hashes=sorted({row["output_sha256"] for row in outputs}),
        output_token_counts=sorted({row["last_decode_token_count"] for row in outputs}),
        metrics=summarize(rows)))
  summaries.sort(key=lambda row: (row["model"], row["label"], row["context"],
                                  row["prefill"], row["threads"], row["affinity"],
                                  row["speculation"], row["decode"]))
  (out / "summary.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
  if failures:
    sys.exit(1)


if __name__ == "__main__":
  if len(sys.argv) == 4 and sys.argv[1] == "--worker":
    run_worker(Path(sys.argv[2]), json.loads(sys.argv[3]))
  else:
    main()
