# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Peer runner regression tests with deterministic worker samples."""

import contextlib
import csv
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


RUNNER = (Path(__file__).resolve().parents[2] /
          "bindings/cpu/peer-consumer/compare.py")
SPEC = importlib.util.spec_from_file_location("zynum_peer_compare", RUNNER)
compare = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = compare
SPEC.loader.exec_module(compare)


class ParityTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.output = self.root / "reports"
        self.common_args = [
            "--peer-backend", "openblas", "--cpu", "0", "--output", str(self.output),
            "--worker", str(self.root / "worker"),
            "--sdk-library", str(self.root / "sdk.so"),
            "--peer-library", str(self.root / "peer.so"),
            "--group", "gemm:12", "--pairs", "4", "--samples", "3",
        ]
        self.timing_args = [
            "--measure",
            "--quiet-check", str(self.root / "quiet.py"),
            "--source-manifest", str(self.root / "manifest"),
            "--compiler", str(self.root / "compiler"),
        ]
        for name in ("worker", "sdk.so", "peer.so", "quiet.py", "manifest", "compiler"):
            path = self.root / name
            path.write_text(name, encoding="utf-8")
        (self.root / "worker").chmod(0o700)

    def args(self, *extra):
        return compare.arguments([*self.common_args, *extra])

    def assert_cli_error(self, message, *extra):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit) as result:
            self.args(*extra)
        self.assertEqual(result.exception.code, 2)
        self.assertIn(message, stderr.getvalue())
        self.assertFalse(self.output.exists())

    def test_parity_requires_measurement(self):
        for flags in ((), ("--verify-only",)):
            with self.subTest(flags=flags):
                self.assert_cli_error("--require-parity requires --measure", *flags, "--require-parity")

    def test_parity_disallows_narrowing(self):
        self.assert_cli_error("omit --case", *self.timing_args, "--require-parity", "--case", "gemm:0")
        group_index = self.common_args.index("gemm:12")
        for group, count in (("gemm", 12), ("eigen", 12), ("spectral", 14),
                             ("spectral-native", 14), ("poisson", 7)):
            self.common_args[self.common_args.index("--peer-backend") + 1] = compare.PEER_BACKENDS[group]
            for wrong_count in (1, count - 1, count + 1):
                self.common_args[group_index] = f"{group}:{wrong_count}"
                self.assert_cli_error(f"--group {group}:{count}", *self.timing_args, "--require-parity")
        self.common_args[self.common_args.index("--peer-backend") + 1] = "fftw"
        self.common_args[group_index] = "fourier:5"
        self.assert_cli_error("--group fourier:6", *self.timing_args, "--require-parity")
        self.common_args[group_index] = "fourier:6"
        self.assert_cli_error("omit --case", *self.timing_args, "--require-parity", "--case", "fourier:0")
        options = self.args(*self.timing_args, "--require-parity")
        self.assertEqual(options.cases, tuple(("fourier", i) for i in range(6)))
        self.assertEqual(compare.parse_worker("case,fourier,fftw,4,reused-power-of-two,32,32,32\npass\n",
                                              ("fourier", 4), "fftw", 0),
                         (("reused-power-of-two", 32, 32, 32), []))

    def run_comparison(self, opts, timings, *, quiet=True):
        def worker(_opts, _taskset, _env, _prefix, case, backend, count):
            geometry = "square", case[1] + 1, case[1] + 1, case[1] + 1
            samples = [compare.Sample(i, elapsed, 1, 0)
                       for i, elapsed in enumerate(timings[case[1]][backend][:count])] if count else []
            return geometry, samples

        self.enterContext(mock.patch.object(compare.os, "sched_getaffinity", return_value={0}, create=True))
        self.enterContext(mock.patch.object(compare.shutil, "which", return_value="/usr/bin/taskset"))
        self.enterContext(mock.patch.object(compare, "library_bindings", return_value=[]))
        self.enterContext(mock.patch.object(compare, "worker", side_effect=worker))
        self.enterContext(mock.patch.object(compare, "capture", return_value="compiler version"))
        self.enterContext(mock.patch.object(compare, "quiet_check",
                                            side_effect=None if quiet else ValueError("quiet check denied")))
        self.stdout = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.stderr = self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        return compare.run(opts)

    def receipt(self):
        return json.loads((self.output / "aggregate" / "receipt.json").read_text(encoding="utf-8"))

    def parity_rows(self):
        with (self.output / "aggregate" / "parity.csv").open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def test_gate_reports_every_case_and_preserves_valid_samples_on_failure(self):
        timings = [
            {"zynum": [1, 1, 1], "openblas": [110, 110, 110]},
            {"zynum": [20, 20, 20], "openblas": [20, 20, 20]},
            {"zynum": [1, 1, 100], "openblas": [30, 30, 30]},
            {"zynum": [40, 40, 50], "openblas": [30, 30, 100]},
            {"zynum": [40, 40, 40], "openblas": [30, 30, 30]},
        ] + [{"zynum": [1, 1, 1], "openblas": [2, 2, 2]}] * 7
        self.assertEqual(self.run_comparison(self.args(*self.timing_args, "--require-parity"), timings), 3)
        report = self.receipt()
        self.assertEqual(report["status"], "parity-failed")
        self.assertEqual(report["parity"]["status"], "fail")
        self.assertEqual(report["parity"]["peer_backend"], "openblas")
        self.assertEqual(report["parity"]["measured_cases"], 12)
        self.assertEqual(report["parity"]["failed_cases"], 3)
        self.assertEqual(len(report["requested_cases"]), 12)
        self.assertIn("3 of 12 measured cases", self.stderr.getvalue())
        self.assertFalse((self.output / "failure.json").exists())
        aggregate = self.output / "aggregate"
        for name in ("raw-samples.csv", "summary.csv", "paired-ratios.csv", "verified-cases.csv"):
            self.assertTrue((aggregate / name).is_file(), name)
        statuses = [(row["case_index"], row["median_pass"], row["p95_pass"], row["status"])
                    for row in self.parity_rows()]
        self.assertEqual(statuses, [
            ("0", "True", "True", "pass"),
            ("1", "True", "True", "pass"),
            ("2", "True", "False", "fail"),
            ("3", "False", "True", "fail"),
            ("4", "False", "False", "fail"),
        ] + [(str(i), "True", "True", "pass") for i in range(5, 12)])

    def test_gate_accepts_ties_and_faster_cases(self):
        timings = [{"zynum": [1, 2, 3], "openblas": [2, 2, 4]}] * 12
        self.assertEqual(self.run_comparison(self.args(*self.timing_args, "--require-parity"), timings), 0)
        report = self.receipt()
        self.assertEqual(report["status"], "pass")
        self.assertEqual(report["parity"]["status"], "pass")
        self.assertEqual(report["parity"]["failed_cases"], 0)
        self.assertEqual([row["status"] for row in self.parity_rows()], ["pass"] * 12)

    def test_ungated_measurement_retains_default_reports_and_subset_support(self):
        opts = self.args(*self.timing_args, "--case", "gemm:0")
        self.assertEqual(self.run_comparison(opts, [{"zynum": [2, 2, 2], "openblas": [1, 1, 1]}]), 0)
        self.assertEqual(self.receipt()["status"], "pass")
        self.assertEqual(self.receipt()["scope"], "subset")
        self.assertNotIn("parity", self.receipt())
        self.assertFalse((self.output / "aggregate" / "parity.csv").exists())

    def test_invalid_measurement_produces_failure_without_parity_result(self):
        with self.assertRaisesRegex(ValueError, "quiet check denied"):
            self.run_comparison(self.args(*self.timing_args, "--require-parity"), [], quiet=False)
        self.assertFalse((self.output / "aggregate").exists())
        report = json.loads((self.output / "failure.json").read_text(encoding="utf-8"))
        self.assertEqual(report["status"], "failed")
        self.assertIn("quiet check denied", report["error"])


if __name__ == "__main__":
    unittest.main()
