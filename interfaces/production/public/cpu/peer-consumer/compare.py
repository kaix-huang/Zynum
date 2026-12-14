#!/usr/bin/env python3
# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Compare two installed CPU implementations in fresh, pinned Linux processes."""

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections import namedtuple
from dataclasses import dataclass


DIMENSIONS = {
    "gemm": ("m", "n", "k"),
    "eigen": ("rows", "columns", None),
    "poisson": ("nx", "ny", "nz"),
    "fourier": ("nx", "ny", "nz"),
    "spectral": ("rows", "width", "orders"),
    "spectral-native": ("rows", "width", "orders"),
}
PEER_BACKENDS = {
    "gemm": "openblas", "eigen": "openblas", "poisson": "fftw", "fourier": "fftw", "spectral": "openblas",
    "spectral-native": "openblas",
}
CASE_COUNTS = {"gemm": 12, "eigen": 12, "poisson": 7, "fourier": 6, "spectral": 14, "spectral-native": 14}
LIBRARY_NAMES = {
    "zynum": re.compile(r"libzynum_cpu\.so\.1"),
    "openblas": re.compile(r"libopenblas[^/\s]*\.so(?:\.[^/\s]+)?"),
    "fftw": re.compile(r"libfftw3\.so(?:\.[^/\s]+)?"),
}
THREAD_CAPS = dict.fromkeys(
    ("OPENBLAS_NUM_THREADS", "OPENBLAS_DEFAULT_NUM_THREADS", "OMP_NUM_THREADS", "GOTO_NUM_THREADS",
     "ZYNUM_MAXIMUM_THREADS"),
    "1",
)
CASE_FIELDS = ("workload", "case_index", "variant", "dimensions")
Summary = namedtuple("Summary", (*CASE_FIELDS, "peer_backend", "fresh_pairs", "samples_per_backend",
                                 "zynum_median_ns", "zynum_p95_ns", "peer_median_ns", "peer_p95_ns",
                                 "median_matched_sample_ratio", "median_process_pair_ratio", "pairs_zynum_faster",
                                 "zynum_caller_workspace_bytes", "peer_caller_workspace_bytes"))
PARITY_NOT_MET = 3


def indexed_option(value):
    group, sep, index = value.partition(":")
    if not sep or group not in DIMENSIONS or not index.isascii() or not index.isdecimal() or len(index) > 3:
        raise argparse.ArgumentTypeError("expected WORKLOAD:NUMBER")
    return group, int(index)


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true", help="default; pass samples=0 to every worker")
    mode.add_argument("--measure", action="store_true", help="enable clocks and require quiet evidence around each pair")
    parser.add_argument("--require-parity", action="store_true",
                        help="with --measure, require Zynum's median and p95 to meet the peer on every registered case")
    for name in ("worker", "sdk-library", "peer-library", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--peer-backend", choices=("openblas", "fftw"), required=True)
    parser.add_argument("--group", action="append", type=indexed_option, required=True, metavar="WORKLOAD:COUNT",
                        help="register every contiguous case for a workload")
    parser.add_argument("--cpu", type=int, required=True, help="one CPU from the current Linux process affinity mask")
    parser.add_argument("--quiet-check", type=Path, help="Python script; stdout JSON with quiet=true and exit 0")
    parser.add_argument("--source-manifest", type=Path, help="required with --measure")
    parser.add_argument("--compiler", type=Path, help="actual compiler executable; required with --measure")
    parser.add_argument("--build-input", action="append", type=Path, default=[],
                        help="additional build receipt or input to hash; repeatable")
    parser.add_argument("--case", action="append", type=indexed_option, metavar="WORKLOAD:INDEX",
                        help="repeat to narrow the run; measurement still preflights all cases")
    parser.add_argument("--pairs", type=int, choices=(4, 6), default=6,
                        help="independent backend pairs per case (default: 6)")
    parser.add_argument("--samples", type=int, default=5, help="samples per fresh measured process (default: 5)")
    parser.add_argument("--timeout", type=float, default=120, help="seconds to wait for a worker or quiet checker")
    opts = parser.parse_args(argv)
    if not 1 <= opts.samples <= 64:
        parser.error("--samples must be in [1, 64]")
    if not math.isfinite(opts.timeout) or opts.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    if opts.measure and not all((opts.quiet_check, opts.source_manifest, opts.compiler)):
        parser.error("--measure requires --quiet-check, --source-manifest and --compiler")
    if opts.require_parity and not opts.measure:
        parser.error("--require-parity requires --measure")
    if opts.require_parity and opts.case is not None:
        parser.error("--require-parity requires every registered case; omit --case")
    if opts.case is not None and len(set(opts.case)) != len(opts.case):
        parser.error("duplicate --case")
    if any(count == 0 for _, count in opts.group) or len(dict(opts.group)) != len(opts.group):
        parser.error("each workload needs one positive case count")
    if any(PEER_BACKENDS[group] != opts.peer_backend for group, _ in opts.group):
        parser.error("GEMM, eigen and spectral cases use OpenBLAS. Poisson and Fourier cases use FFTW.")
    if "fourier" in dict(opts.group) and opts.group != [("fourier", CASE_COUNTS["fourier"])]:
        parser.error(f"the Fourier worker requires its own --group fourier:{CASE_COUNTS['fourier']}")
    if "spectral-native" in dict(opts.group) and len(opts.group) != 1:
        parser.error("the native spectral worker requires its own --group spectral-native:14")
    if opts.require_parity:
        for group, count in opts.group:
            if count != CASE_COUNTS[group]:
                parser.error(f"--require-parity requires the complete --group {group}:{CASE_COUNTS[group]}")
    opts.cases = tuple((group, index) for group, count in opts.group for index in range(count))
    if opts.case is not None and any(case not in opts.cases for case in opts.case):
        parser.error("--case is outside the registered workloads and case counts")
    opts.backends = ("zynum", opts.peer_backend)
    return opts


def file_digest(path):
    digest = hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
            count += len(block)
    return {"path": str(path), "bytes": count, "sha256": digest.hexdigest()}


def identities(inputs):
    return {name: file_digest(path) for name, path in inputs.items()}


def json_file(path, body):
    path.write_text(json.dumps(body, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(rows)


def sdk_package_inputs(library):
    prefix = library.parent.parent
    receipt = prefix / "SOURCE.json"
    if not receipt.is_file():
        return {}
    return {"sdk_receipt": receipt, "sdk_checksums": prefix / "SHA256SUMS"}


def verify_sdk_receipt(inputs, before):
    if "sdk_receipt" not in inputs:
        return "unverified"
    receipt = json.loads(inputs["sdk_receipt"].read_text(encoding="utf-8"),
                         object_pairs_hook=json_object, parse_constant=invalid_json_constant)
    if (not isinstance(receipt, dict) or type(receipt.get("abi_revision")) is not int
            or receipt["abi_revision"] != 1 or receipt.get("target") != "x86_64-linux-gnu"):
        raise ValueError("the packaged SDK must supply x86-64 GNU/Linux ABI revision 1")
    prefix = inputs["sdk_receipt"].parent
    expected = {inputs[name].relative_to(prefix).as_posix(): before[name]["sha256"]
                for name in ("sdk_receipt", "sdk_library")}
    checksums = {}
    for row in inputs["sdk_checksums"].read_text(encoding="utf-8").splitlines():
        digest, separator, name = row.partition("  ")
        if separator and name in expected:
            if name in checksums or digest != expected[name]:
                raise ValueError(f"the packaged SDK checksum does not match {name}")
            checksums[name] = digest
    if checksums != expected:
        raise ValueError("the packaged SDK is missing a library or source receipt checksum")
    source = before.get("source_manifest")
    if source is not None and receipt.get("build_input_manifest_sha256") != source["sha256"]:
        raise ValueError("the packaged SDK does not match --source-manifest")
    return "package-manifest" if source is not None else "package-checksums"


def capture(command, env, prefix, timeout):
    prefix.parent.mkdir(parents=True, exist_ok=True)
    rc = None
    stdout, stderr = b"", b""
    error = None
    try:
        result = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=timeout, check=False)
        rc, stdout, stderr = result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired as exc:
        stdout, stderr = exc.stdout or b"", exc.stderr or b""
        error = f"subprocess timeout after {timeout:g} s"
    except OSError as exc:
        error = str(exc)
    prefix.with_suffix(".stdout").write_bytes(stdout)
    prefix.with_suffix(".stderr").write_bytes(stderr)
    json_file(prefix.with_suffix(".json"), {"command": command, "exit": rc, "error": error})
    if error is not None or rc != 0:
        raise ValueError(f"{prefix.name}: {error or f'exit {rc}'}; see {prefix.parent}")
    return stdout.decode("utf-8", errors="strict")


def unsigned(value):
    if not value.isascii() or not value.isdecimal():
        raise ValueError(f"invalid unsigned integer: {value!r}")
    return int(value)


@dataclass(frozen=True)
class Sample:
    ordinal: int
    elapsed_ns: int
    calls: int
    workspace_bytes: int

    @property
    def ns_per_call(self):
        return self.elapsed_ns / self.calls


def parse_worker(text, case, backend, count):
    rows = list(csv.reader(io.StringIO(text), strict=True))
    if len(rows) != count + 2 or rows[-1] != ["pass"]:
        raise ValueError(f"{case} {backend}: expected case, {count} samples, and pass")
    header = rows[0]
    if len(header) != 8 or header[:4] != ["case", case[0], backend, str(case[1])] or not header[4].strip():
        raise ValueError(f"{case} {backend}: invalid case header {header!r}")
    geometry = (header[4], *(unsigned(value) for value in header[5:]))
    if any((dimension is None and size != 0) or (dimension is not None and size == 0)
           for dimension, size in zip(DIMENSIONS[case[0]], geometry[1:], strict=True)):
        raise ValueError(f"{case} {backend}: invalid dimensions {geometry[1:]}")
    samples = []
    for ordinal, row in enumerate(rows[1:-1]):
        if len(row) != 5 or row[0] != "sample":
            raise ValueError(f"{case} {backend}: invalid sample row {row!r}")
        sample = Sample(*(unsigned(value) for value in row[1:]))
        if sample.ordinal != ordinal or sample.elapsed_ns == 0 or sample.calls == 0:
            raise ValueError(f"{case} {backend}: invalid sample {sample}")
        samples.append(sample)
    return geometry, samples


def json_object(items):
    value = dict(items)
    if len(value) != len(items):
        raise ValueError("duplicate JSON key in quiet evidence")
    return value


def invalid_json_constant(value):
    raise ValueError(f"nonstandard JSON constant {value} in quiet evidence")


def quiet_check(opts, env, prefix):
    data = capture([sys.executable, str(opts.quiet_check)], env, prefix, opts.timeout)
    evidence = json.loads(data, object_pairs_hook=json_object, parse_constant=invalid_json_constant)
    if not isinstance(evidence, dict) or evidence.get("quiet") is not True:
        raise ValueError(f"quiet check denied the pair; see {prefix.with_suffix('.stdout')}")


def worker(opts, taskset, env, prefix, case, backend, count):
    command = [taskset, "-c", str(opts.cpu), str(opts.worker), case[0], backend, str(case[1]), str(count)]
    return parse_worker(capture(command, env, prefix, opts.timeout), case, backend, count)


def library_bindings(opts, env, prefix):
    """Require the requested SDK and peer in their respective loader entries."""
    ldd = shutil.which("ldd")
    if ldd is None:
        raise ValueError("ldd is required to confirm the two linked libraries")
    output = capture([ldd, str(opts.worker)], env, prefix, opts.timeout)
    links = []
    for line in output.splitlines():
        label, arrow, target = line.strip().partition(" => ")
        if arrow and target.endswith(")") and " (" in target:
            path = Path(target.rsplit(" (", 1)[0])
            if path.is_absolute() and path.is_file():
                links.append((label, path.resolve(strict=True)))
    expected = {"zynum": [opts.sdk_library], opts.peer_backend: [opts.peer_library]}
    for role, pattern in LIBRARY_NAMES.items():
        loaded = [path for label, path in links if pattern.fullmatch(label)]
        if loaded != expected.get(role, []):
            raise ValueError(f"worker startup has unexpected {role} bindings; see {prefix.parent}")
    return sorted((label, str(path)) for label, path in links)


def percentile95(series):
    ordered = sorted(series)
    return ordered[math.ceil(0.95 * len(ordered)) - 1]


def measure(opts, case_list, geometry, taskset, env, raw):
    measurements = {}
    zynum, peer = opts.backends
    for block in range(opts.pairs):
        for case in case_list:
            group, index = case
            first = (block + opts.cases.index(case)) % 2
            order = (opts.backends[first], opts.backends[1 - first])
            prefix = raw / "measured" / f"{block:02d}-{group}-{index:02d}"
            quiet_check(opts, env, prefix / "quiet-before")
            block_error = None
            try:
                record = {}
                for backend in order:
                    actual, samples = worker(opts, taskset, env, prefix / backend, case, backend, opts.samples)
                    if actual != geometry[case]:
                        raise ValueError(f"{case} {backend}: geometry differs from verification preflight")
                    record[backend] = samples
                for left, right in zip(record[zynum], record[peer], strict=True):
                    if left.calls != right.calls:
                        raise ValueError(f"{case} block {block}: unmatched timed call counts")
            except (OSError, ValueError, csv.Error) as exc:
                block_error = exc
            try:
                quiet_check(opts, env, prefix / "quiet-after")
            except (OSError, ValueError) as exc:
                if block_error is not None:
                    raise ValueError(f"{block_error}; post-pair quiet check also failed: {exc}") from exc
                raise
            if block_error is not None:
                raise block_error
            measurements[case, block] = order, record
    return measurements


def case_fields(case, geometry):
    variant, *dimensions = geometry[case]
    named_shape = {name: value for name, value in zip(DIMENSIONS[case[0]], dimensions, strict=True)
                   if name is not None}
    return *case, variant, json.dumps(named_shape, separators=(",", ":"))


def summarize(case_list, geometry, data, pairs, samples, backends):
    summary, raw_rows, ratio_rows = [], [], []
    zynum, peer = backends
    for case in case_list:
        key = case_fields(case, geometry)
        rates = {backend: [] for backend in backends}
        workspaces = {backend: set() for backend in backends}
        batch_sizes = set()
        ratios, block_ratios = [], []
        for block in range(pairs):
            order, block_data = data[case, block]
            for position, backend in enumerate(order):
                for sample in block_data[backend]:
                    rates[backend].append(sample.ns_per_call)
                    workspaces[backend].add(sample.workspace_bytes)
                    batch_sizes.add(sample.calls)
                    raw_rows.append((*key, block, position, backend, sample.ordinal, sample.elapsed_ns,
                                     sample.calls, sample.workspace_bytes, sample.ns_per_call))
            block_ratios.append(statistics.median(s.ns_per_call for s in block_data[peer]) /
                                statistics.median(s.ns_per_call for s in block_data[zynum]))
            for left, right in zip(block_data[zynum], block_data[peer], strict=True):
                ratio = right.ns_per_call / left.ns_per_call
                ratios.append(ratio)
                ratio_rows.append((*key, block, left.ordinal, left.calls, ratio))
        if any(len(values) != 1 for values in workspaces.values()):
            raise ValueError(f"{case}: caller workspace bytes changed across samples")
        if len(batch_sizes) != 1:
            raise ValueError(f"{case}: calls per sample changed across processes")
        summary.append(Summary(*key, peer, pairs, pairs * samples,
                               statistics.median(rates[zynum]), percentile95(rates[zynum]),
                               statistics.median(rates[peer]), percentile95(rates[peer]),
                               statistics.median(ratios), statistics.median(block_ratios),
                               sum(ratio > 1 for ratio in block_ratios),
                               min(workspaces[zynum]), min(workspaces[peer])))
    return summary, raw_rows, ratio_rows


def write_parity(path, summary):
    rows = []
    failures = 0
    for case in summary:
        median_pass = case.zynum_median_ns <= case.peer_median_ns
        p95_pass = case.zynum_p95_ns <= case.peer_p95_ns
        passed = median_pass and p95_pass
        failures += not passed
        rows.append((case.workload, case.case_index, case.variant, case.dimensions, case.peer_backend,
                     case.zynum_median_ns, case.zynum_p95_ns, case.peer_median_ns, case.peer_p95_ns,
                     median_pass, p95_pass, "pass" if passed else "fail"))
    write_csv(path, (*CASE_FIELDS, "peer_backend", "zynum_median_ns", "zynum_p95_ns",
                     "peer_median_ns", "peer_p95_ns", "median_pass", "p95_pass", "status"), rows)
    return failures


def run(opts):
    if not hasattr(os, "sched_getaffinity") or opts.cpu not in os.sched_getaffinity(0):
        raise ValueError("--cpu must be in the current Linux affinity mask")
    taskset = shutil.which("taskset")
    if taskset is None:
        raise ValueError("taskset is required")
    inputs = {"runner": Path(__file__).resolve(strict=True)}
    for attr in ("worker", "sdk_library", "peer_library", "quiet_check", "source_manifest", "compiler"):
        path = getattr(opts, attr)
        if path is not None:
            path = path.resolve(strict=True)
            if not path.is_file():
                raise ValueError(f"--{attr.replace('_', '-')} must be a file")
            setattr(opts, attr, path)
            inputs[attr] = path
    if not os.access(opts.worker, os.X_OK):
        raise ValueError("--worker must be executable")
    if opts.sdk_library == opts.peer_library:
        raise ValueError("SDK and peer library paths must be different")
    for index, path in enumerate(opts.build_input):
        inputs[f"build_input_{index}"] = path.resolve(strict=True)
    inputs.update(sdk_package_inputs(opts.sdk_library))
    before = identities(inputs)
    sdk_source_binding = verify_sdk_receipt(inputs, before)

    env = os.environ.copy()
    sanitized = ("LD_PRELOAD", "LD_AUDIT", "LD_PROFILE", "ZYNUM_MAX_ISA", "OPENBLAS_CORETYPE")
    for key in sanitized:
        env.pop(key, None)
    env.update(THREAD_CAPS)
    env["LC_ALL"] = "C"
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        dict.fromkeys(str(path.parent) for path in (opts.sdk_library, opts.peer_library))
    )
    selections = set(opts.case or opts.cases)
    case_list = tuple(case for case in opts.cases if case in selections)
    preflight = opts.cases if opts.measure else case_list
    out = opts.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    raw = out / "raw"
    parity_failures = 0
    try:
        compiler_version = None
        if opts.compiler is not None:
            compiler_version = capture([str(opts.compiler), "--version"], env, raw / "compiler", opts.timeout)
        info = {
            "mode": "measure" if opts.measure else "verify-only",
            "status": "running",
            "cpu": opts.cpu,
            "affinity": sorted(os.sched_getaffinity(0)),
            "kernel": os.uname().release,
            "architecture": os.uname().machine,
            "thread_caps": THREAD_CAPS,
            "backends": opts.backends,
            "environment_overrides_removed": sanitized,
            "compiler_version": compiler_version,
            "sdk_source_binding": sdk_source_binding,
            "inputs_before": before,
            "requested_cases": case_list,
            "scope": "full" if case_list == opts.cases else "subset",
            "preflight_cases": preflight,
            "pairs": opts.pairs if opts.measure else 0,
            "samples_per_fresh_measured_process": opts.samples if opts.measure else 0,
            "units": "nanoseconds per worker call",
            "p95": "nearest rank ceil(0.95 * sample count)",
            "paired_ratio": f"{opts.peer_backend} ns/call divided by Zynum ns/call",
        }
        if opts.require_parity:
            info["parity"] = {
                "status": "pending",
                "scope": "all registered cases",
                "peer_backend": opts.peer_backend,
                "rule": "Zynum median <= peer median and Zynum p95 <= peer p95 for every case",
            }
        json_file(out / "plan.json", info)
        bindings = library_bindings(opts, env, raw / "start-loader")
        info["loaded_startup_dependencies"] = bindings
        geometry = {}
        for case in preflight:
            group, index = case
            for backend in opts.backends:
                header, _ = worker(opts, taskset, env, raw / "verify" / f"{group}-{index:02d}-{backend}",
                                   case, backend, 0)
                if geometry.setdefault(case, header) != header:
                    raise ValueError(f"{case}: backends report different case geometry")
        data = measure(opts, case_list, geometry, taskset, env, raw) if opts.measure else None
        if set(library_bindings(opts, env, raw / "finish-loader")) != set(bindings):
            raise ValueError("worker startup library bindings changed during the run")
        after = identities(inputs)
        if after != before:
            changed = ", ".join(name for name in before if before[name] != after[name])
            raise ValueError(f"inputs changed during run: {changed}")
        info.update(status="pass", inputs_after=after)

        with tempfile.TemporaryDirectory(prefix=".aggregate-", dir=out) as temp:
            stage = Path(temp) / "complete"
            stage.mkdir()
            write_csv(stage / "verified-cases.csv", CASE_FIELDS, (case_fields(case, geometry) for case in preflight))
            if data is not None:
                summary, raw_rows, ratio_rows = summarize(case_list, geometry, data, opts.pairs, opts.samples, opts.backends)
                write_csv(stage / "raw-samples.csv", (*CASE_FIELDS, "block", "position", "backend", "ordinal",
                          "elapsed_ns", "calls", "caller_workspace_bytes", "ns_per_call"), raw_rows)
                write_csv(stage / "paired-ratios.csv", (*CASE_FIELDS, "block", "ordinal", "calls",
                          "peer_over_zynum"), ratio_rows)
                write_csv(stage / "summary.csv", Summary._fields, summary)
                if opts.require_parity:
                    parity_failures = write_parity(stage / "parity.csv", summary)
                    info["parity"].update(status="fail" if parity_failures else "pass",
                                          measured_cases=len(summary), failed_cases=parity_failures)
                    if parity_failures:
                        info["status"] = "parity-failed"
            json_file(stage / "receipt.json", info)
            stage.rename(out / "aggregate")
    except (OSError, ValueError, csv.Error, KeyboardInterrupt) as exc:
        json_file(out / "failure.json", {"status": "failed", "error": str(exc) or type(exc).__name__})
        raise
    if parity_failures:
        print(f"parity unmet against {opts.peer_backend}: {parity_failures} of {len(case_list)} measured cases; "
              f"see {out / 'aggregate' / 'parity.csv'}", file=sys.stderr)
        return PARITY_NOT_MET
    print(f"{info['mode']} passed; scope={info['scope']}, verified_cases={len(geometry)}, receipt={out / 'aggregate'}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(run(arguments()))
    except (OSError, ValueError, csv.Error, KeyboardInterrupt) as error:
        sys.exit(f"paired runner failed: {error or type(error).__name__}")
