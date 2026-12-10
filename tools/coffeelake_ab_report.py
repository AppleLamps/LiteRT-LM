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

"""Compare native libraries in benchmark_cpu.py summary.json files.

For each candidate, prints one line per model, case and thread count with its
median decode and prefill rates against the baseline's. With more than one
candidate, also compares each candidate with the one before it, so the gain of
each added flag shows on its own. Checks that every candidate's greedy output
hashes match the baseline's. Exits with status 1 when any output differs or a
configuration is missing for one of the libraries.
"""

import argparse
import json
import math
from pathlib import Path
import sys

DECODE = "last_decode_tokens_per_second"
PREFILL = "last_prefill_tokens_per_second"
FIRST_TEXT = "time_to_first_text_s"
REQUEST = "generation_s"


def configuration_key(row):
  return (row["model_sha256"], row["context"], row["prefill"], row["decode"],
          row["threads"], row["affinity"], row["speculation"])


def describe(row):
  model = Path(row["model"]).name
  text = (f"{model} [{row['model_sha256'][:8]}] "
          f"{row['context']}/{row['prefill']}/{row['decode']} {row['threads']}t")
  if row["affinity"]:
    text += f" mask={row['affinity']:#x}"
  if row["speculation"] != "off":
    text += f" speculation={row['speculation']}"
  return text


def index_rows(rows, labels):
  indexed = {label: {} for label in labels}
  for row in rows:
    label = row["label"]
    if label not in indexed:
      continue
    key = configuration_key(row)
    if key in indexed[label]:
      raise ValueError(f"{label}: duplicate configuration for {describe(row)}")
    indexed[label][key] = row
  return indexed


def load(directory, labels):
  machine = json.loads((directory / "machine.json").read_text(encoding="utf-8"))
  if "configurations" not in machine or "expected_runs" not in machine:
    raise ValueError(f"{directory}: missing benchmark plan. Rerun with the updated driver.")
  expected = index_rows(machine["configurations"], labels)
  rows = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
  actual = index_rows(rows, labels)
  runs = machine["expected_runs"]
  if type(runs) is not int or runs < 1:
    raise ValueError(f"{directory}: invalid planned run count {runs!r}")
  base = labels[0]
  for label in labels:
    if not expected[label]:
      raise ValueError(f"{directory}: no configurations planned for {label}")
    if actual[label].keys() != expected[label].keys():
      missing = sorted(expected[label].keys() - actual[label].keys())
      if missing:
        raise ValueError(f"{directory}: {label} is missing {describe(expected[label][missing[0]])}")
      extra = min(actual[label].keys() - expected[label].keys())
      raise ValueError(f"{directory}: {label} has an unplanned result for {describe(actual[label][extra])}")
    if expected[label].keys() != expected[base].keys():
      raise ValueError(f"{directory}: {label} and {base} have different planned workloads")
    for row in actual[label].values():
      if row["runs"] != runs:
        raise ValueError(f"{directory}: {label} has {row['runs']} of {runs} runs for {describe(row)}")
      if machine.get("stream"):
        read_metric(row, FIRST_TEXT)
        read_metric(row, REQUEST)
  return actual


def pair_up(rows, base, candidate):
  for key, row in sorted(rows[base].items()):
    yield row, rows[candidate][key]


def read_metric(row, metric):
  values = row["metrics"].get(metric, {})
  ordered = [values.get(stat, 0) for stat in ("min", "median", "max")]
  if (not all(math.isfinite(value) and value > 0 for value in ordered)
      or ordered != sorted(ordered)):
    raise ValueError(f"{row['label']}: invalid {metric} for {describe(row)}")
  return values


def compare_metric(base_row, candidate_row, metric):
  old = read_metric(base_row, metric)
  new = read_metric(candidate_row, metric)
  ratio = new["median"] / old["median"]
  overlap = new["min"] <= old["max"] and old["min"] <= new["max"]
  return ratio, overlap, old["median"], new["median"]


def speed_report(rows, base, candidate):
  lines, ratios = [], []
  for old_row, new_row in pair_up(rows, base, candidate):
    parts = []
    for metric, name, unit in (
        (DECODE, "decode", "tok/s"), (PREFILL, "prefill", "tok/s"),
        (FIRST_TEXT, "first text", "s"), (REQUEST, "request", "s")):
      if (metric != DECODE and metric not in old_row["metrics"]
          and metric not in new_row["metrics"]):
        continue
      ratio, overlap, old, new = compare_metric(old_row, new_row, metric)
      if metric == DECODE:
        ratios.append(ratio)
      note = " (within run-to-run spread)" if overlap else ""
      parts.append(f"{name} {old:.2f} -> {new:.2f} {unit} "
                   f"({(ratio - 1) * 100:+.1f}%){note}")
    lines.append(f"{describe(old_row)}: " + "; ".join(parts))
  if ratios:
    mean = math.exp(sum(map(math.log, ratios)) / len(ratios))
    lines.append(f"Decode geometric mean: {(mean - 1) * 100:+.1f}% "
                 f"for {candidate} over {base} across {len(ratios)} settings")
  return lines


def quality_report(rows, base, candidate):
  lines, problems = [], []
  for old, new in pair_up(rows, base, candidate):
    settings = describe(old)
    for row in (old, new):
      hashes, counts = row["output_hashes"], row["output_token_counts"]
      if len(hashes) != 1 or not hashes[0] or len(counts) != 1 or counts[0] < 1:
        problems.append(f"{settings}: {row['label']} has missing or inconsistent greedy output")
        break
    else:
      if (old["output_hashes"] == new["output_hashes"] and
          old["output_token_counts"] == new["output_token_counts"]):
        lines.append(f"{settings}: greedy output and token count match "
                     f"({old['output_token_counts'][0]} tokens)")
      else:
        problems.append(f"{settings}: greedy output or token count differs for {candidate}")
  return lines, problems


def main(argv=None):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("speed", type=Path,
                      help="benchmark_cpu.py --out directory for the speed run")
  parser.add_argument("quality", type=Path, nargs="?",
                      help="--out directory for the --prompt-file run")
  parser.add_argument("--base", default="base")
  parser.add_argument("--candidate", action="append",
                      help="Library label to compare; repeat for several "
                      "(default: qc2w)")
  args = parser.parse_args(argv)

  candidates = args.candidate or ["qc2w"]
  labels = [args.base, *candidates]
  if len(set(labels)) != len(labels):
    parser.error("Use distinct baseline and candidate labels")
  comparisons = [(args.base, name) for name in candidates]
  comparisons += list(zip(candidates, candidates[1:]))
  lines, problems = [], []
  try:
    speed_rows = load(args.speed, labels)
    for old, new in comparisons:
      if len(comparisons) > 1:
        lines.append(f"== {new} against {old} ==")
      lines += speed_report(speed_rows, old, new)
    if args.quality:
      quality_rows = load(args.quality, labels)
      for name in candidates:
        if len(candidates) > 1:
          lines.append(f"== Greedy requests for {name} against {args.base} ==")
        lines += speed_report(quality_rows, args.base, name)
        quality_lines, quality_problems = quality_report(
            quality_rows, args.base, name)
        lines += quality_lines
        problems += quality_problems
  except (KeyError, OSError, TypeError, ValueError) as error:
    print(f"PROBLEM: {error}", file=sys.stderr)
    return 1
  for line in lines:
    print(line)
  for problem in problems:
    print(f"PROBLEM: {problem}")
  return 1 if problems else 0


if __name__ == "__main__":
  sys.exit(main())
