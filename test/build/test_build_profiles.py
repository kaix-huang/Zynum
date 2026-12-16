# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Build-graph configuration tests for mutually exclusive experimental profiles."""

from __future__ import annotations

import itertools
import shutil
import subprocess
import unittest
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
PROFILE_FLAGS = (
    "structured-object-candidates",
    "structured-object-baseline",
    "level1-sve-candidates",
    "level1-fixed-candidates",
    "level2-fixed-candidates",
    "level2-width-candidates",
)
STRUCTURED_CONFLICT = (
    "structured-object-candidates and structured-object-baseline are mutually exclusive"
)
PROFILE_CONFLICT = "experimental profile flags are mutually exclusive"


@unittest.skipUnless(shutil.which("zig"), "Zig is required for build graph checks")
class BuildProfileTests(unittest.TestCase):
    def _configure(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        zig = shutil.which("zig")
        assert zig is not None
        # --help evaluates build.zig without compiling or installing artifacts.
        return subprocess.run(
            [zig, "build", "--help", *arguments],
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )

    def _assert_configures(self, *arguments: str) -> None:
        result = self._configure(*arguments)
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertIn("install-libraries", result.stdout)

    def test_default_and_explicitly_disabled_profiles(self) -> None:
        self._assert_configures()
        self._assert_configures(*(f"-D{flag}=false" for flag in PROFILE_FLAGS))
        for arguments in (
            ("-Dcpu=baseline",),
            ("-Ddispatch=dynamic",),
            ("-Ddispatch=dynamic", "-Dcpu=native"),
            ("-Ddispatch=specialized",),
            ("-Ddispatch=specialized", "-Dcpu=baseline"),
            ("-Doptimize=safe",),
        ):
            with self.subTest(arguments=arguments):
                self._assert_configures(*arguments)

    def test_explicit_profile_does_not_publish_compatibility_steps(self) -> None:
        result = self._configure("-Dcompatibility=false")
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        for step in ("test-bench-modules", "example-patterns", "bench-sequence"):
            self.assertIn(step, result.stdout)
        for step in ("install-libraries", "test-bench-cpu", "test-public-blas-edge"):
            self.assertNotIn(step, result.stdout)
        for flag in (*PROFILE_FLAGS, "level2-compact-triangular-baseline"):
            with self.subTest(flag=flag):
                result = self._configure("-Dcompatibility=false", f"-D{flag}=true")
                self.assertNotEqual(0, result.returncode)
                self.assertIn("require -Dcompatibility=true", result.stderr)

    def test_width_probes_are_selected_by_target_and_profile(self) -> None:
        for flag in ("false", "true"):
            with self.subTest(width=flag):
                result = self._configure(
                    "-Dtarget=x86_64-linux-gnu", f"-Dlevel2-width-candidates={flag}"
                )
                self.assertEqual(0, result.returncode, result.stdout + result.stderr)
                self.assertIn("test-structured-object", result.stdout)
                self.assertIn("test-level1-stride2-isolated", result.stdout)
                for variant in ("default", "enabled"):
                    self.assertIn(f"test-level2-width-{variant}-artifact", result.stdout)

        result = self._configure("-Dtarget=aarch64-linux-gnu")
        self.assertEqual(0, result.returncode, result.stdout + result.stderr)
        self.assertNotIn("test-level2-width-", result.stdout)
        self.assertNotIn("test-level1-stride2-isolated", result.stdout)

    def test_each_single_profile(self) -> None:
        for selected in PROFILE_FLAGS:
            with self.subTest(profile=selected, others="omitted"):
                self._assert_configures(f"-D{selected}=true")
            with self.subTest(profile=selected, others="false"):
                self._assert_configures(
                    *(f"-D{flag}={'true' if flag == selected else 'false'}"
                      for flag in PROFILE_FLAGS)
                )

    def test_all_conflicting_combinations(self) -> None:
        for size in range(2, len(PROFILE_FLAGS) + 1):
            for flags in itertools.combinations(PROFILE_FLAGS, size):
                with self.subTest(profiles=flags):
                    result = self._configure(*(f"-D{flag}=true" for flag in flags))
                    output = result.stdout + result.stderr
                    self.assertNotEqual(0, result.returncode, output)
                    expected = (
                        STRUCTURED_CONFLICT
                        if set(PROFILE_FLAGS[:2]).issubset(flags)
                        else PROFILE_CONFLICT
                    )
                    self.assertIn(expected, output)
                    for flag in flags:
                        if expected == PROFILE_CONFLICT:
                            self.assertIn(f"-D{flag}", output)

    def test_non_profile_controls_remain_composable(self) -> None:
        for selected in (None, *PROFILE_FLAGS):
            with self.subTest(profile=selected):
                arguments = [
                    "-Dtarget=aarch64-macos",
                    "-Dapple-amx=true",
                    "-Dlevel2-compact-triangular-baseline=true",
                ]
                if selected is not None:
                    arguments.append(f"-D{selected}=true")
                self._assert_configures(*arguments)


if __name__ == "__main__":
    unittest.main()
