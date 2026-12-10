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

"""Regressions for misleading Coffee Lake A/B reports."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import coffeelake_ab_report as report


def result(label, thread_count=2, model_hash="a" * 64):
  return dict(label=label, model=f"{label}/gemma.litertlm", model_sha256=model_hash,
              threads=thread_count, context=1024, prefill=256, decode=64,
              affinity=0, speculation="off", runs=2,
              metrics={report.DECODE: dict(min=18, median=20, max=22)},
              output_hashes=["b" * 64], output_token_counts=[64])


class ReportTest(unittest.TestCase):

  def setUp(self):
    self.tmp = self.enterContext(tempfile.TemporaryDirectory())
    self.rows = [result("base"), result("qc2w")]
    self.write_results("speed", self.rows)
    self.write_results("quality", self.rows)

  def write_results(self, name, rows, planned=None, stream=False):
    directory = Path(self.tmp) / name
    directory.mkdir(exist_ok=True)
    (directory / "machine.json").write_text(json.dumps({
        "expected_runs": 2,
        "configurations": self.rows if planned is None else planned,
        "stream": stream,
    }), encoding="utf-8")
    (directory / "summary.json").write_text(json.dumps(rows), encoding="utf-8")

  def run_report(self):
    output = io.StringIO()
    speed = Path(self.tmp) / "speed"
    quality = Path(self.tmp) / "quality"
    with redirect_stdout(output), redirect_stderr(output):
      status = report.main([str(speed), str(quality)])
    return status, output.getvalue()

  def assert_failure(self, message):
    status, output = self.run_report()
    self.assertEqual(status, 1, output)
    self.assertIn(message, output)

  def test_pairs_identical_model_content_from_different_paths(self):
    status, output = self.run_report()
    self.assertEqual(status, 0, output)
    self.assertIn("greedy output and token count match", output)

  def test_rejects_same_filename_with_different_model_content(self):
    rows = [self.rows[0], result("qc2w", model_hash="c" * 64)]
    self.write_results("speed", rows, planned=rows)
    self.assert_failure("different planned workloads")

  def test_rejects_duplicate_result(self):
    self.write_results("speed", self.rows + [self.rows[1]])
    self.assert_failure("duplicate configuration")

  def test_rejects_workload_missing_from_both_builds(self):
    planned = self.rows + [result("base", 4), result("qc2w", 4)]
    self.write_results("speed", self.rows, planned=planned)
    self.assert_failure("base is missing")

  def test_rejects_partial_repetitions(self):
    self.write_results("speed", [self.rows[0], dict(self.rows[1], runs=1)])
    self.assert_failure("has 1 of 2 runs")

  def test_rejects_empty_quality(self):
    self.write_results("quality", [])
    self.assert_failure("base is missing")

  def test_stream_reports_require_measured_latencies(self):
    self.write_results("quality", self.rows, stream=True)
    self.assert_failure(f"invalid {report.FIRST_TEXT}")
    rows = [dict(row, metrics={
        **row["metrics"],
        report.FIRST_TEXT: dict(min=0.5, median=0.6, max=0.7),
        report.REQUEST: dict(min=1.1, median=1.2, max=1.3),
    }) for row in self.rows]
    self.write_results("quality", rows, stream=True)
    status, output = self.run_report()
    self.assertEqual(status, 0, output)
    self.assertIn("first text 0.60 -> 0.60 s", output)
    self.assertIn("request 1.20 -> 1.20 s", output)

  def test_rejects_missing_zero_or_nonfinite_decode_rate(self):
    for metrics in ({}, {report.DECODE: dict(min=0, median=0, max=0)},
                    {report.DECODE: dict(min=1, median=float("inf"), max=2)}):
      with self.subTest(metrics=metrics):
        self.write_results("speed", [self.rows[0], dict(self.rows[1], metrics=metrics)])
        self.assert_failure(f"invalid {report.DECODE}")

  def test_rejects_matching_text_with_different_token_counts(self):
    self.write_results("quality", [
        self.rows[0], dict(self.rows[1], output_token_counts=[63]),
    ])
    self.assert_failure("greedy output or token count differs")


if __name__ == "__main__":
  unittest.main()
