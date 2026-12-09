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


def load(directory):
  path = Path(directory) / "summary.json"
  if not path.is_file():
    raise SystemExit(f"{path} does not exist. Did the benchmark finish?")
  return json.loads(path.read_text(encoding="utf-8"))


def pair_up(rows, base, candidate):
  pairs = {}
  for row in rows:
    if row["label"] not in (base, candidate):
      continue
    key = (Path(row["model"]).name, row["context"], row["prefill"],
           row["threads"], row.get("affinity") or 0,
           row.get("speculation") or "off")
    pairs.setdefault(key, {})[row["label"]] = row
  return dict(sorted(pairs.items()))


def describe(key):
  model, context, prefill, threads, affinity, speculation = key
  text = f"{model} {context}/{prefill} {threads}t"
  if affinity:
    text += f" mask={affinity:#x}"
  if speculation != "off":
    text += f" speculation={speculation}"
  return text


def compare_metric(base_row, candidate_row, metric):
  old = base_row["metrics"].get(metric)
  new = candidate_row["metrics"].get(metric)
  if not old or not new or old["median"] <= 0:
    return None
  ratio = new["median"] / old["median"]
  overlap = new["min"] <= old["max"] and old["min"] <= new["max"]
  return ratio, overlap, old["median"], new["median"]


def speed_report(rows, base, candidate):
  lines, ratios, problems = [], [], []
  for key, entry in pair_up(rows, base, candidate).items():
    if len(entry) != 2:
      problems.append(f"{describe(key)}: only {', '.join(entry)} ran")
      continue
    parts = []
    for metric, name in ((DECODE, "decode"), (PREFILL, "prefill")):
      result = compare_metric(entry[base], entry[candidate], metric)
      if result is None:
        continue
      ratio, overlap, old, new = result
      if metric == DECODE:
        ratios.append(ratio)
      note = " (within run-to-run spread)" if overlap else ""
      parts.append(f"{name} {old:.2f} -> {new:.2f} tok/s "
                   f"({(ratio - 1) * 100:+.1f}%){note}")
    lines.append(f"{describe(key)}: " + "; ".join(parts))
  if ratios:
    mean = math.exp(sum(map(math.log, ratios)) / len(ratios))
    lines.append(f"Decode geometric mean: {(mean - 1) * 100:+.1f}% "
                 f"for {candidate} over {base} across {len(ratios)} settings")
  return lines, problems


def quality_report(rows, base, candidate):
  lines, problems = [], []
  for key, entry in pair_up(rows, base, candidate).items():
    if len(entry) != 2:
      problems.append(f"{describe(key)}: only {', '.join(entry)} ran")
      continue
    old = entry[base]["output_hashes"]
    new = entry[candidate]["output_hashes"]
    if not old or not new:
      problems.append(f"{describe(key)}: no output hash was recorded")
    elif old == new:
      lines.append(f"{describe(key)}: greedy output identical")
    else:
      problems.append(f"{describe(key)}: greedy output differs "
                      f"({base} {old}, {candidate} {new})")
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
  comparisons = [(args.base, name) for name in candidates]
  comparisons += list(zip(candidates, candidates[1:]))
  speed_rows = load(args.speed)
  lines, problems = [], []
  for old, new in comparisons:
    if len(comparisons) > 1:
      lines.append(f"== {new} against {old} ==")
    section, section_problems = speed_report(speed_rows, old, new)
    lines += section
    problems += section_problems
  if args.quality:
    quality_rows = load(args.quality)
    for name in candidates:
      if len(candidates) > 1:
        lines.append(f"== Greedy output of {name} against {args.base} ==")
      quality_lines, quality_problems = quality_report(
          quality_rows, args.base, name)
      lines += quality_lines
      problems += quality_problems
  if not any(not line.startswith("==") for line in lines) and not problems:
    problems.append(f"No results labelled {args.base} or "
                    f"{', '.join(candidates)}")
  for line in lines:
    print(line)
  for problem in problems:
    print(f"PROBLEM: {problem}")
  return 1 if problems else 0


if __name__ == "__main__":
  sys.exit(main())
