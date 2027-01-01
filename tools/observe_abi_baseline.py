#!/usr/bin/env python3
# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Deterministically observe source, projection, artifact, and consumer ABI facts.

This program is deliberately read-only except for the path passed to ``--output``.
It describes evidence; it does not declare or approve a public ABI.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


_REPOSITORY_GIT_PATH = Path(__file__).with_name("repository_git.py")
_REPOSITORY_GIT_SPEC = importlib.util.spec_from_file_location(
    "_zynum_abi_repository_git", _REPOSITORY_GIT_PATH
)
if _REPOSITORY_GIT_SPEC is None or _REPOSITORY_GIT_SPEC.loader is None:
    raise RuntimeError("unable to load the repository Git policy")
repository_git = importlib.util.module_from_spec(_REPOSITORY_GIT_SPEC)
sys.modules[_REPOSITORY_GIT_SPEC.name] = repository_git
_REPOSITORY_GIT_SPEC.loader.exec_module(repository_git)


SCHEMA_NAME = "zynum.abi-baseline-observation"
SCHEMA_VERSION = 3
OBSERVER_ID = "tools/observe_abi_baseline.py"
MAX_CAPTURE_BYTES = 65536
MAX_ARTIFACT_OUTPUT_BYTES = 16 * 1024 * 1024
MAX_ARTIFACT_ARCHIVE_MEMBERS = 4096
DEFAULT_TIMEOUT_SECONDS = 20.0
PROCESS_CLEANUP_GRACE_SECONDS = 1.0
MAX_ARCHIVE_MEMBERS = 20000
MAX_ARCHIVE_FILE_BYTES = 64 * 1024 * 1024
MAX_ARCHIVE_TOTAL_BYTES = 512 * 1024 * 1024
MAX_ARCHIVE_COMPRESSION_RATIO = 200
WINDOWS_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
MACHO_FAT_MAGICS = frozenset(
    (
        b"\xca\xfe\xba\xbe",
        b"\xbe\xba\xfe\xca",
        b"\xca\xfe\xba\xbf",
        b"\xbf\xba\xfe\xca",
    )
)
DARWIN_RUNTIME_SANDBOX = "sandbox-exec"
ARTIFACT_BUILD_CONFIGURATION: dict[str, Any] = {
    "configuration_id": "aarch64-macos-releasefast-v1",
    "command_template": [
        "zig",
        "build",
        "install",
        "-j1",
        "-Dtarget=aarch64-macos",
        "--release=fast",
        "--prefix",
        "<temporary-install-prefix>",
        "--cache-dir",
        "<isolated-local-cache>",
        "--global-cache-dir",
        "<isolated-global-cache>",
        "--summary",
        "failures",
    ],
    "declared_target": "aarch64-macos",
    "resolved": {
        "optimize": "ReleaseFast",
        "cpu": "apple_m1",
        "cpu_resolution": "Zig 0.16.0 explicit-target default",
        "strip_debug_info": False,
        "minimum_platform": "13.0",
        "artifact_sdk": "26.4",
        "zig_version": "0.16.0",
    },
    "resolved_build_inputs": {
        "generated_builtin_zig_sha256": {
            "dynamic_library": "87a6d1418ffc4acad526edf9f21836a937a0456a868ed521cee9c264d5f30c78",
            "static_library": "9c61cd4da525518fd5660ac7b84c3750781ad2ef5ad2e93d364b04421bcf9498",
        },
        "matched_across_two_independent_cache_roots": True,
        "installed_artifact_provenance_binding": {
            "cache_presence_sufficient": False,
            "dynamic_library": {
                "binding_chain": [
                    {
                        "from": "installed_dylib",
                        "via": "unique_N_OSO",
                        "to": "cache_object",
                    },
                    {
                        "from": "cache_object",
                        "via": "DWARF_v4_line_directory",
                        "to": "generated_builtin_zig",
                    },
                ],
                "expected_sha256_field": "generated_builtin_zig_sha256.dynamic_library",
                "match_required": True,
            },
            "static_library": {
                "binding_chain": [
                    {
                        "from": "installed_archive",
                        "via": "unique_ZCU_member",
                        "to": "ZCU_object",
                    },
                    {
                        "from": "ZCU_object",
                        "via": "DWARF_v4_line_directory",
                        "to": "generated_builtin_zig",
                    },
                ],
                "expected_sha256_field": "generated_builtin_zig_sha256.static_library",
                "match_required": True,
            },
        },
        "verification_boundary": {
            "independent_parser": "tools/abi_artifact_parity.py",
            "build_and_verify_cli": "tools/verify_abi_artifact_parity.py",
            "local_receipt_cross_check": True,
        },
    },
    "raw_artifacts": {
        "sha256_retained": True,
        "cross_cache_raw_byte_equality_claimed": False,
        "allowed_volatility_classes": [
            "Mach-O LC_UUID",
            "N_OSO cache path/object mtime",
            "derived adhoc signature",
            "static-object DWARF global-cache path",
        ],
    },
    "fresh_rebuild_parity": {
        "required_parity_axes": [
            "artifact_metadata",
            "archive_structure",
            "symbol_sets",
            "source_symbol_accounting",
            "generated_build_input_provenance",
        ],
        "required_artifact_fields": [
            "format",
            "architecture",
            "platform",
            "minimum_platform",
            "sdk",
            "install_name",
            "dependencies",
            "rpaths",
        ],
        "required_archive_fields": [
            "members",
            "index",
            "normalized_metadata",
        ],
        "required_symbol_sets": [
            {
                "scope": "external",
                "definition": "defined",
                "fields": ["name", "type"],
            },
            {
                "scope": "external",
                "definition": "undefined",
                "fields": ["name", "type"],
            },
            {
                "scope": "local",
                "exclude": "STABS",
                "fields": ["name", "type"],
            },
        ],
        "required_source_symbol_accounting": ["public", "hidden"],
    },
}

LEVEL1 = frozenset(
    "swap copy axpy axpby dot dotu dotc dotu_sub dotc_sub sdsdot dsdot nrm2 asum "
    "amax rotg rot rotm rotmg scal iamax iamax_sub".split()
)
LEVEL2 = frozenset(
    "gemv gbmv hemv hbmv hpmv symv sbmv spmv trmv tbmv tpmv trsv tbsv tpsv "
    "ger geru gerc her hpr her2 hpr2 syr spr syr2 spr2".split()
)
LEVEL3 = frozenset("gemm gemmtr symm hemm syrk herk syr2k her2k trmm trsm".split())
RETAINED = frozenset("axpby iamax_sub".split())
UTILITY = frozenset(("lsame", "xerbla", "xerbla_array", "scabs1", "dcabs1"))
RUNTIME = frozenset(("zynum_blas_shutdown",))
PLATFORMS = (
    "aarch64-macos",
    "x86_64-linux-gnu",
    "aarch64-linux-gnu",
    "x86_64-windows-gnu",
)
TARGET_BINDINGS = {
    "aarch64-macos": {
        "format": "Mach-O",
        "architectures": {"arm64"},
        "platform": "macOS",
    },
    "x86_64-linux-gnu": {"format": "ELF", "architectures": {"x86_64"}},
    "aarch64-linux-gnu": {"format": "ELF", "architectures": {"arm64"}},
    "x86_64-windows-gnu": {"format": "PE/COFF", "architectures": {"x86_64"}},
}
CONSUMER_SOURCE_PATHS = (
    "examples/cblas/dgemm.c",
    "examples/fortran/dgemm.f90",
    "test/abi/baseline/consumers/cpp_main.cpp",
)
PACKAGE_REPRODUCTION_PATHS = (
    "build.zig",
    "build.zig.zon",
    "tools/check_package_paths.py",
)


class ObservationError(RuntimeError):
    """Raised when the observer schema or an invariant is invalid."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        + "\n"
    ).encode("utf-8")


def relative_display(path: Path, root: Path) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return "<external>/" + path.name


def normalized_arg(arg: str, root: Path, transient_roots: Sequence[Path] = ()) -> str:
    normalized = arg
    replacements = [(str(root), "<root>"), (str(root.resolve()), "<root>")]
    replacements.extend(
        replacement
        for item in transient_roots
        for replacement in (
            (str(item), "<temporary>"),
            (str(item.resolve()), "<temporary>"),
        )
    )
    for original, replacement in sorted(
        set(replacements), key=lambda item: len(item[0]), reverse=True
    ):
        normalized = normalized.replace(original, replacement)
    if normalized != arg:
        return normalized.replace(os.sep, "/")
    candidate = Path(arg)
    if not candidate.is_absolute():
        return arg.replace(os.sep, "/")
    resolved = candidate.resolve()
    for item in transient_roots:
        try:
            suffix = resolved.relative_to(item.resolve()).as_posix()
            return "<temporary>" + ("/" + suffix if suffix != "." else "")
        except ValueError:
            pass
    return relative_display(resolved, root)


def not_observed(reason: str) -> dict[str, str]:
    if not reason:
        raise ObservationError("not_observed requires a reason")
    return {"status": "not_observed", "reason": reason}


@dataclasses.dataclass(frozen=True)
class CommandResult:
    argv: tuple[str, ...]
    status: str
    exit_code: Optional[int]
    signal_number: Optional[int]
    stdout: bytes
    stderr: bytes
    stdout_truncated: bool
    stderr_truncated: bool
    reason: Optional[str] = None

    def observation(
        self, root: Path, transient_roots: Sequence[Path] = ()
    ) -> dict[str, Any]:
        def output(data: bytes, truncated: bool) -> dict[str, Any]:
            excerpt = data.decode("utf-8", "replace")
            replacements = [(str(root), "<root>"), (str(root.resolve()), "<root>")]
            replacements.extend(
                replacement
                for item in transient_roots
                for replacement in (
                    (str(item), "<temporary>"),
                    (str(item.resolve()), "<temporary>"),
                )
            )
            for arg in self.argv:
                candidate = Path(arg)
                if candidate.is_absolute():
                    replacements.append(
                        (str(candidate), normalized_arg(arg, root, transient_roots))
                    )
            for original, replacement in sorted(
                set(replacements), key=lambda item: len(item[0]), reverse=True
            ):
                excerpt = excerpt.replace(original, replacement)
            excerpt = re.sub(r"\b0x[0-9A-Fa-f]+\b", "<address>", excerpt)
            excerpt = re.sub(r"\b(dyld|sandbox-exec)\[\d+\]", r"\1[<pid>]", excerpt)
            return {
                "sha256": sha256_bytes(excerpt.encode("utf-8")),
                "excerpt": excerpt,
                "truncated": truncated,
            }

        value: dict[str, Any] = {
            "argv": [normalized_arg(arg, root, transient_roots) for arg in self.argv],
            "exit_code": self.exit_code,
            "signal": self.signal_number,
            "status": self.status,
            "stdout": output(self.stdout, self.stdout_truncated),
            "stderr": output(self.stderr, self.stderr_truncated),
        }
        if self.reason is not None:
            value["reason"] = self.reason
        return value


def command_succeeded(result: CommandResult) -> bool:
    return result.status == "exited" and result.exit_code == 0


def command_observed(result: CommandResult) -> bool:
    return (
        command_succeeded(result)
        and not result.stdout_truncated
        and not result.stderr_truncated
    )


def command_failed(result: CommandResult) -> bool:
    return not command_observed(result) or b"error:" in result.stderr.lower()


def _windows_supervisor_argv(argv: Sequence[str]) -> tuple[str, ...]:
    """Wrap an untrusted Windows command in a trusted start-gated supervisor."""
    return (
        sys.executable,
        str(Path(__file__).resolve()),
        "--internal-windows-supervisor",
        *argv,
    )


class _WindowsJob:
    """Windows Job Object that kills the complete assigned process tree."""

    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        import ctypes
        from ctypes import wintypes

        class BasicLimitInformation(ctypes.Structure):
            _fields_ = (
                ("per_process_user_time_limit", ctypes.c_longlong),
                ("per_job_user_time_limit", ctypes.c_longlong),
                ("limit_flags", wintypes.DWORD),
                ("minimum_working_set_size", ctypes.c_size_t),
                ("maximum_working_set_size", ctypes.c_size_t),
                ("active_process_limit", wintypes.DWORD),
                ("affinity", ctypes.c_size_t),
                ("priority_class", wintypes.DWORD),
                ("scheduling_class", wintypes.DWORD),
            )

        class IoCounters(ctypes.Structure):
            _fields_ = tuple(
                (name, ctypes.c_ulonglong)
                for name in (
                    "read_operation_count",
                    "write_operation_count",
                    "other_operation_count",
                    "read_transfer_count",
                    "write_transfer_count",
                    "other_transfer_count",
                )
            )

        class ExtendedLimitInformation(ctypes.Structure):
            _fields_ = (
                ("basic_limit_information", BasicLimitInformation),
                ("io_info", IoCounters),
                ("process_memory_limit", ctypes.c_size_t),
                ("job_memory_limit", ctypes.c_size_t),
                ("peak_process_memory_used", ctypes.c_size_t),
                ("peak_job_memory_used", ctypes.c_size_t),
            )

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        kernel32.TerminateJobObject.restype = wintypes.BOOL
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle = kernel32.CreateJobObjectW(None, None)
        if not handle:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")
        information = ExtendedLimitInformation()
        information.basic_limit_information.limit_flags = (
            WINDOWS_JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        if not kernel32.SetInformationJobObject(
            handle,
            9,
            ctypes.byref(information),
            ctypes.sizeof(information),
        ):
            error = ctypes.get_last_error()
            kernel32.CloseHandle(handle)
            raise OSError(error, "SetInformationJobObject failed")
        if not kernel32.AssignProcessToJobObject(
            handle, wintypes.HANDLE(int(process._handle))
        ):
            error = ctypes.get_last_error()
            kernel32.CloseHandle(handle)
            raise OSError(error, "AssignProcessToJobObject failed")
        self._kernel32 = kernel32
        self._handle = handle

    def terminate(self) -> bool:
        return bool(self._kernel32.TerminateJobObject(self._handle, 1))

    def close(self) -> bool:
        if self._handle is None:
            return True
        result = bool(self._kernel32.CloseHandle(self._handle))
        self._handle = None
        return result


def _bind_and_release_windows_supervisor(
    process: subprocess.Popen[bytes],
) -> _WindowsJob:
    """Bind the trusted supervisor before allowing it to launch the target."""
    job = _WindowsJob(process)
    assert process.stdin is not None
    try:
        process.stdin.write(b"1")
        process.stdin.flush()
    except OSError:
        job.terminate()
        job.close()
        raise
    finally:
        process.stdin.close()
    return job


def run_command(
    argv: Sequence[str],
    *,
    cwd: Path,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    max_output: int = MAX_CAPTURE_BYTES,
    env: Optional[Mapping[str, str]] = None,
    inherit_env: bool = True,
) -> CommandResult:
    """Run a trusted tool with bounded time/output and same-session cleanup."""
    if not argv or any(not isinstance(part, str) or not part for part in argv):
        raise ObservationError("command argv must contain non-empty strings")
    if max_output <= 0:
        raise ObservationError("max_output must be greater than zero")
    executable = argv[0]
    if os.sep not in executable and shutil.which(executable) is None:
        return CommandResult(
            tuple(argv), "tool_missing", None, None, b"", b"", False, False, executable
        )
    started = time.monotonic()
    try:
        process_env = dict(os.environ) if inherit_env else {}
        if env is not None:
            process_env.update(env)
        process_env.update({"LANG": "C", "LC_ALL": "C", "TZ": "UTC"})
        launch_argv = _windows_supervisor_argv(argv) if os.name == "nt" else tuple(argv)
        process = subprocess.Popen(
            launch_argv,
            cwd=str(cwd),
            env=process_env,
            stdin=subprocess.PIPE if os.name == "nt" else subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
            start_new_session=os.name != "nt",
            creationflags=(
                subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
            ),
        )
    except FileNotFoundError:
        return CommandResult(
            tuple(argv), "tool_missing", None, None, b"", b"", False, False, executable
        )
    except OSError as exc:
        return CommandResult(
            tuple(argv),
            "launch_error",
            None,
            None,
            b"",
            b"",
            False,
            False,
            exc.__class__.__name__,
        )
    windows_job: Optional[_WindowsJob] = None
    if os.name == "nt":
        try:
            windows_job = _bind_and_release_windows_supervisor(process)
        except OSError as exc:
            try:
                process.kill()
            except OSError:
                pass
            try:
                process.wait(timeout=PROCESS_CLEANUP_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                return CommandResult(
                    tuple(argv),
                    "cleanup_error",
                    None,
                    None,
                    b"",
                    b"",
                    False,
                    False,
                    "trusted Windows supervisor did not terminate after launch failure",
                )
            return CommandResult(
                tuple(argv),
                "launch_error",
                None,
                None,
                b"",
                b"",
                False,
                False,
                exc.__class__.__name__,
            )
    assert process.stdout is not None
    assert process.stderr is not None

    captures: dict[str, tuple[bytes, bool]] = {}
    reader_errors: list[str] = []

    def drain(name: str, stream: Any) -> None:
        captured = bytearray()
        truncated = False
        try:
            while True:
                chunk = stream.read(8192)
                if not chunk:
                    break
                remaining = max_output - len(captured)
                if remaining > 0:
                    captured.extend(chunk[:remaining])
                if len(chunk) > remaining:
                    truncated = True
        except OSError as exc:
            reader_errors.append(exc.__class__.__name__)
        finally:
            stream.close()
            captures[name] = (bytes(captured), truncated)

    readers = [
        threading.Thread(target=drain, args=("stdout", process.stdout), daemon=True),
        threading.Thread(target=drain, args=("stderr", process.stderr), daemon=True),
    ]
    for reader in readers:
        reader.start()

    timed_out = False
    cleanup_ok = True
    try:
        remaining = max(0.0, started + timeout - time.monotonic())
        code = process.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        timed_out = True
        code = None
    try:
        if os.name == "nt":
            assert windows_job is not None
            cleanup_ok = windows_job.terminate() and cleanup_ok
        else:
            os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except OSError:
        cleanup_ok = False
    finally:
        if windows_job is not None:
            cleanup_ok = windows_job.close() and cleanup_ok
    if process.poll() is None:
        try:
            code = process.wait(timeout=PROCESS_CLEANUP_GRACE_SECONDS)
        except subprocess.TimeoutExpired:
            process.kill()
            cleanup_ok = False
            try:
                code = process.wait(timeout=PROCESS_CLEANUP_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                code = process.returncode
    elif code is None:
        code = process.returncode
    cleanup_deadline = time.monotonic() + PROCESS_CLEANUP_GRACE_SECONDS
    for reader in readers:
        reader.join(timeout=max(0.0, cleanup_deadline - time.monotonic()))
    if any(reader.is_alive() for reader in readers):
        cleanup_ok = False
        process.stdout.close()
        process.stderr.close()
    stdout, stdout_truncated = captures.get("stdout", (b"", False))
    stderr, stderr_truncated = captures.get("stderr", (b"", False))
    if not cleanup_ok or reader_errors or code is None:
        return CommandResult(
            tuple(argv),
            "cleanup_error",
            code if code is not None and code >= 0 else None,
            -code if code is not None and code < 0 else None,
            stdout,
            stderr,
            stdout_truncated,
            stderr_truncated,
            "process-tree cleanup did not complete",
        )
    if timed_out:
        return CommandResult(
            tuple(argv),
            "timeout",
            None,
            -code if code < 0 else None,
            stdout,
            stderr,
            stdout_truncated,
            stderr_truncated,
            f"timeout after {timeout:g} seconds",
        )
    return CommandResult(
        tuple(argv),
        "exited" if code >= 0 else "signaled",
        code if code >= 0 else None,
        -code if code < 0 else None,
        stdout,
        stderr,
        stdout_truncated,
        stderr_truncated,
    )


def _sandbox_path(path: Path, *, resolve: bool = True) -> str:
    value = path.resolve() if resolve else path
    return str(value).replace("\\", "\\\\").replace('"', '\\"')


def _darwin_runtime_sandbox_profile(
    cwd: Path,
    argv: Sequence[str],
    read_roots: Sequence[Path],
    *,
    observation_root: Optional[Path] = None,
    observation_transient_roots: Sequence[Path] = (),
) -> str:
    allowed_subpaths = {
        "/System",
        "/usr/lib",
        "/usr/share",
        "/Library/Apple",
        "/private/preboot/Cryptexes",
        "/private/var/db/dyld",
        "/private/var/run/dyld",
        _sandbox_path(cwd),
        _sandbox_path(cwd, resolve=False),
        *(_sandbox_path(path) for path in read_roots),
        *(_sandbox_path(path, resolve=False) for path in read_roots),
    }
    allowed_literals = {"/", "/dev/null", "/dev/urandom"}
    executable = Path(argv[0])
    if executable.is_absolute():
        allowed_literals.update(
            (
                _sandbox_path(executable),
                _sandbox_path(executable, resolve=False),
            )
        )
        allowed_subpaths.update(
            (
                _sandbox_path(executable.parent),
                _sandbox_path(executable.parent, resolve=False),
            )
        )

    def evidence_sort_key(clause: str) -> tuple[str, str]:
        evidence = (
            normalized_arg(clause, observation_root, observation_transient_roots)
            if observation_root is not None
            else clause
        )
        return evidence, clause

    subpath_filters = {f'(subpath "{path}")' for path in allowed_subpaths}
    literal_filters = {f'(literal "{path}")' for path in allowed_literals}
    read_filters = "".join(sorted(subpath_filters, key=evidence_sort_key)) + "".join(
        sorted(literal_filters, key=evidence_sort_key)
    )
    return (
        "(version 1)"
        '(import "dyld-support.sb")'
        "(allow default)"
        "(deny process-fork)"
        "(deny network*)"
        "(deny file-write*)"
        f"(deny file-read-data (require-not (require-any {read_filters})))"
    )


def run_candidate_executable(
    argv: Sequence[str],
    *,
    cwd: Path,
    timeout: float,
    max_output: int = MAX_CAPTURE_BYTES,
    read_roots: Sequence[Path] = (),
    observation_root: Optional[Path] = None,
    observation_transient_roots: Sequence[Path] = (),
) -> CommandResult:
    """Execute candidate code only under a strict platform runtime boundary."""
    if os.name == "nt":
        return CommandResult(
            tuple(argv),
            "containment_unavailable",
            None,
            None,
            b"",
            b"",
            False,
            False,
            "strict candidate runtime containment is unavailable on Windows",
        )
    if sys.platform == "darwin":
        sandbox = shutil.which(DARWIN_RUNTIME_SANDBOX)
        if sandbox is None:
            return CommandResult(
                tuple(argv),
                "containment_unavailable",
                None,
                None,
                b"",
                b"",
                False,
                False,
                "the Darwin runtime sandbox is unavailable",
            )
        return run_command(
            (
                sandbox,
                "-p",
                _darwin_runtime_sandbox_profile(
                    cwd,
                    argv,
                    read_roots,
                    observation_root=observation_root,
                    observation_transient_roots=observation_transient_roots,
                ),
                *argv,
            ),
            cwd=cwd,
            timeout=timeout,
            max_output=max_output,
            inherit_env=False,
        )
    return CommandResult(
        tuple(argv),
        "containment_unavailable",
        None,
        None,
        b"",
        b"",
        False,
        False,
        "strict candidate runtime containment is unavailable on this platform",
    )


def _balanced(text: str, start: int, opening: str = "(", closing: str = ")") -> int:
    depth = 0
    quote: Optional[str] = None
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in ('"', "'"):
            quote = char
        elif char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return index
    raise ObservationError(f"unbalanced {opening}{closing} expression")


def _line_number(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def _routine_family(name: str) -> str:
    base = name.lower()
    if base.startswith("cblas_"):
        base = base[6:]
    base = base.rstrip("_")
    if base in UTILITY or base in RUNTIME:
        return base
    for prefix in (
        "is",
        "id",
        "ic",
        "iz",
        "sc",
        "dz",
        "ss",
        "sd",
        "ds",
        "cs",
        "zd",
        "ch",
        "zh",
    ):
        if (
            base.startswith(prefix)
            and base[len(prefix) :] in LEVEL1 | LEVEL2 | LEVEL3 | RETAINED
        ):
            return base[len(prefix) :]
    if base and base[0] in "sdcz" and base[1:] in LEVEL1 | LEVEL2 | LEVEL3 | RETAINED:
        return base[1:]
    return base


CHECKED_SOURCE_EXPORTS = {
    "src/checked/exports.zig": frozenset({
        "zynum_checked_csr_spmv_f32_u32", "zynum_checked_csr_spmv_f32_u64",
        "zynum_checked_csr_spmv_f64_u32", "zynum_checked_csr_spmv_f64_u64",
    }),
    "interfaces/production/public/c/cholesky/real_exports.zig": frozenset({
        "zynum_checked_cholesky_factor_f32", "zynum_checked_cholesky_solve_f32",
        "zynum_checked_cholesky_factor_f64", "zynum_checked_cholesky_solve_f64",
    }),
    "interfaces/production/public/c/cholesky/complex_exports.zig": frozenset(
        f"zynum_checked_cholesky_{operation}_complex_{precision}"
        for operation in ("factor", "solve") for precision in ("f32", "f64")
    ),
    "src/checked/sparse_exports.zig": frozenset(
        f"zynum_checked_csr_{operation}_{scalar}_{offset}_{column}"
        for operation in ("spmv", "spmm")
        for scalar in ("f32", "f64", "complex_f32", "complex_f64")
        for offset in ("i32", "u32", "i64", "u64")
        for column in ("i32", "u32", "i64", "u64")
    ),
}
CPU_SOURCE_EXPORTS = {
    "src/cpu.zig": frozenset({
        "zynum_dense_gemm_f64_nn_v1", "zynum_dense_gemm_f64_tn_v1",
        "zynum_dense_gemm_f64_nt_v1", "zynum_dense_gemm_c128_tn_v1",
        "zynum_dense_gemm_c128_nc_v1", "zynum_grid_periodic_laplacian_f64_v1",
        "zynum_grid_periodic_poisson_requirements_f64_v1",
        "zynum_grid_periodic_poisson_f64_v1",
        "zynum_grid_periodic_poisson_with_initial_f64_v1",
        "zynum_dense_generalized_eigen_requirements_f64_v1",
        "zynum_dense_generalized_eigen_requirements_c128_v1",
        "zynum_dense_generalized_eigen_f64_v1",
        "zynum_dense_generalized_eigen_c128_v1",
        "zynum_spectral_chebyshev_requirements_f64_v1",
        "zynum_spectral_chebyshev_series_f64_v1",
        "zynum_spectral_chebyshev_moments_f64_v1",
        "zynum_spectral_chebyshev_series_native_f64_v1",
        "zynum_spectral_chebyshev_moments_native_f64_v1",
    }),
    "src/cpu_sparse.zig": frozenset(
        f"zynum_csr_{operation}_{scalar}_v1"
        for operation in ("spmv", "spmm")
        for scalar in ("f32", "f64", "c128")
    ),
    "src/cpu_fourier.zig": frozenset({
        "zynum_fft_requirements_v1", "zynum_fft_init_v1", "zynum_fft_execute_v1",
        "zynum_grid_fourier_requirements_f64_v1",
        "zynum_grid_fourier_init_f64_v1",
        "zynum_grid_fourier_poisson_f64_v1",
    }),
}
_GEMM_PLAN_SOURCE = "src/gpu/plan/gemm.zig"
_GEMM_SPLIT_PLAN_SOURCE = "src/gpu/plan/gemm_split.zig"
_GEMM_TN_SOURCE = "src/gpu/kernels/blas/gemm_tn.zig"
_GEMM_NT_SOURCE = "src/gpu/kernels/blas/gemm_nt.zig"
_GEMM_SPLIT_SOURCE = "src/gpu/kernels/blas/gemm_nt_split.zig"
_DEVICE_PLANNER_DIR = "interfaces/production/adapters/numerics/cuda"
_DEVICE_PLANNER_ROOT = f"{_DEVICE_PLANNER_DIR}/root.zig"
_DEVICE_PLANNER_ABI = f"{_DEVICE_PLANNER_DIR}/abi.zig"
_CSR_PLANNER_SOURCE = f"{_DEVICE_PLANNER_DIR}/csr.zig"
_GEMM_PLANNER_SOURCE = f"{_DEVICE_PLANNER_DIR}/gemm.zig"
_PANEL_PLANNER_SOURCE = f"{_DEVICE_PLANNER_DIR}/panel.zig"
_PRODUCTS_PLANNER_SOURCE = f"{_DEVICE_PLANNER_DIR}/products.zig"
_VECTOR_PLANNER_SOURCE = f"{_DEVICE_PLANNER_DIR}/vector.zig"
_STENCIL_PLANNER_SOURCE = f"{_DEVICE_PLANNER_DIR}/stencil.zig"
_DEVICE_PLANNER_HEADER = "include/zynum_device.h"
_CSR_PLANNER_HEADER = "include/zynum_device_csr.h"
_GEMM_PLANNER_HEADER = "include/zynum_device_gemm.h"
_PANEL_PLANNER_HEADER = "include/zynum_device_panel.h"
_PRODUCTS_PLANNER_HEADER = "include/zynum_device_products.h"
_VECTOR_PLANNER_HEADER = "include/zynum_device_vector.h"
_STENCIL_PLANNER_HEADER = "include/zynum_device_stencil.h"
_DEVICE_PLANNER_SOURCES = (
    _DEVICE_PLANNER_ROOT, _DEVICE_PLANNER_ABI, _CSR_PLANNER_SOURCE,
    _GEMM_PLANNER_SOURCE, _PANEL_PLANNER_SOURCE, _PRODUCTS_PLANNER_SOURCE, _VECTOR_PLANNER_SOURCE, _STENCIL_PLANNER_SOURCE,
)
_DEVICE_PLANNER_HEADERS = (
    _DEVICE_PLANNER_HEADER, _CSR_PLANNER_HEADER, _GEMM_PLANNER_HEADER,
    _PANEL_PLANNER_HEADER, _PRODUCTS_PLANNER_HEADER, _VECTOR_PLANNER_HEADER, _STENCIL_PLANNER_HEADER,
)
_CSR_SOURCE = "src/gpu/kernels/sparse/csr.zig"
_CSR_PLAN_SOURCE = "src/gpu/plan/csr.zig"
_CSR_PLANNER_SYMBOL = "zynum_device_csr_f64_v1"
_PANEL_SOURCE = "src/gpu/kernels/blas/panel.zig"
_PANEL_PLAN_SOURCE = "src/gpu/plan/panel.zig"
_PANEL_PLANNER_SYMBOL = "zynum_device_panel_f64_v1"
_RADEMACHER_PLANNER_SYMBOL = "zynum_device_rademacher_f64_v1"
_MIX_PLANNER_SYMBOL = "zynum_device_mix_f64_v1"
_PRODUCTS_SOURCE = "src/gpu/kernels/blas/column_products.zig"
_PRODUCTS_PLAN_SOURCE = "src/gpu/plan/column_products.zig"
_PRODUCTS_PLANNER_SYMBOL = "zynum_device_products_f64_v1"
_VECTOR_SOURCE = "src/gpu/kernels/device_vector.zig"
_VECTOR_PLAN_SOURCE = "src/gpu/plan/device_vector.zig"
_VECTOR_PLANNER_SYMBOL = "zynum_device_vector_f64_v1"
_STENCIL_SOURCE = "src/gpu/kernels/periodic_stencil.zig"
_STENCIL_PLAN_SOURCE = "src/gpu/plan/periodic_stencil.zig"
_SCALAR_PLAN_SOURCE = "src/gpu/plan/scalar.zig"
_STENCIL_PLANNER_SYMBOL = "zynum_device_stencil_f64_v1"
_STENCIL_BLOCK8_PLANNER_SYMBOL = "zynum_device_stencil_block8_f64_v1"
_GEMM_ORDERS = (("f32", "nn"), ("f64", "nn"), ("f64", "tn"), ("f64", "nt"))
_GEMM_SPLIT_PLANNER_SYMBOL = "zynum_device_gemm_nt_split_f64_v1"
_GEMM_TN_TILES = {16: (8, 64), 24: (8, 64), 32: (16, 128),
                  40: (8, 64), 48: (8, 64), 64: (16, 128)}
_GEMM_SPLIT_NAMES = {16: "zynum_nt_partials_f64", **{
    width: f"zynum_nt_partials_f64_{width}" for width in (32, 48, 64)
}}


def _planner_symbol(scalar: str, layout: str) -> str:
    prefix = "" if layout == "nn" else f"{layout}_"
    return f"zynum_device_gemm_{prefix}{scalar}_v1"


# Reviewed source sites in the independently built device image. Values are
# (target expression, name expression) pairs, not compiled kernel names.
DEVICE_EXPORT_SITES = {
    "src/gpu/kernels/lapack/cholesky.zig": {
        ("&Kernel(T, lanes).entry", "name(T, lanes)"),
    },
    "src/gpu/kernels/lapack/cholesky_solve.zig": {
        ("&Kernel(T, tile).entry", "tile.name(T)"),
    },
    _CSR_SOURCE: {
        ("&module.entry", "v.name(T)"),
        ("&M.product", "k.name()"),
        ("&M.withAux", "k.name()"),
        ("&M.recurrence", "k.name()"),
        ("&M.cooperativeProduct", "k.name()"),
        ("&M.cooperativeScaled", "k.name()"),
    },
    "src/gpu/kernels/fft/fft.zig": {
        ("&Module(T, n).entry", "fft.kernel(T, n, .base).name"),
    },
    "src/gpu/kernels/fft/fft_block.zig": {
        ("&Transform(T, n, threads).entry", "fft.kernel(T, n, .block).name"),
        ("&Transform(f32, 512, narrow_threads).entry", "fft.kernel(f32, 512, .narrow).name"),
    },
    "src/gpu/kernels/fft/fft_register.zig": {
        ("&Kernel(T, n).entry", "fft.kernel(T, n, .registers).name"),
    },
    "src/gpu/kernels/blas/gemm.zig": {
        ('&zynum_gemm_nn_f32', '"zynum_gemm_nn_f32"'),
        ('&zynum_gemm_nn_f64', '"zynum_gemm_nn_f64"'),
    },
    _GEMM_TN_SOURCE: {("&Kernel(variant).entry", "variant.kernel().name")},
    _GEMM_NT_SOURCE: {('&zynum_gemm_nt_f64', '"zynum_gemm_nt_f64"')},
    _GEMM_SPLIT_SOURCE: {
        ("&Kernel(width).entry", "width.name()"),
        ("&zynum_nt_merge_f64", "Split.merge"),
    },
    "src/gpu/kernels/blas/gemm_aligned.zig": {
        ("&Float.entry", "plan.Variant.f32_aligned.kernel().name"),
        ("&Double.entry", "plan.Variant.f64_aligned.kernel().name"),
    },
    "src/gpu/kernels/blas/mma_warp.zig": {
        ("&Kernel(tile.rows).entry", "kernel.name"),
    },
    "src/gpu/kernels/blas/gemv.zig": {
        ('&tiled.entry', 'name(T, .n_tile)'),
        ('&narrow.entry', 'name(T, .n_tile32)'),
        ('&vectorized.entry', 'name(T, .n_packed)'),
        ('&RegisterN(T, tree).entry', 'tree.symbol(T)'),
        ('&partials.partial', 'plan.partial'),
        ('&FinishSplitN(T, parts).entry', 'plan.finish'),
        ('&BlockTranspose(T).entry', 'name(T, .t_block)'),
        ('&kernels.scale', 'name(T, .scale)'),
        ('&kernels.ordered(false).entry', 'name(T, .n)'),
        ('&kernels.ordered(true).entry', 'name(T, .t)'),
        ('&kernels.warpTranspose', 'name(T, .t_warp)'),
    },
    "src/gpu/kernels/fft/radix4.zig": {
        ("&Module(T, n).entry", "fft.kernel(T, n, .radix4).name"),
    },
    "src/gpu/kernels/blas/mma.zig": {
        ("&Kernel(variant).entry", "variant.kernel().name"),
    },
    "src/gpu/kernels/blas/mma_aligned.zig": {
        ('&Small.entry', '"zynum_gemm_nn_f64_mma_32_16"'),
        ('&Medium.entry', '"zynum_gemm_nn_f64_mma_32_32"'),
        ('&Large.entry', '"zynum_gemm_nn_f64_mma_64_64"'),
    },
    _PANEL_SOURCE: {
        ("&M.entry", "operation.name()"),
        ("&rademacher", "policy.rademacher_name"),
        *{(f"&K.entry{count}", "variant.name()") for count in range(1, 5)},
        *{(f"&K.entry4x{count}", "variant.name()") for count in range(1, 5)},
        ("&mixSquare", "variant.name()"),
        ("&mixAddNormsq", "variant.name()"),
        ("&M.fusedEntry", "operation.fusedName()"),
        *{(f"&K.entry{count}", "variant.fusedName()") for count in range(1, 5)},
        *{(f"&K.entry4x{count}", "variant.fusedName()") for count in range(1, 5)},
    },
    _PRODUCTS_SOURCE: {
        ("&partial", "policy.partial"), ("&finish", "policy.finish"),
        ("&contiguous", "policy.contiguous"), ("&hermitian", "policy.hermitian"),
    },
    _VECTOR_SOURCE: {
        ("&subtractScaled", "policy.Operation.subtract_scaled.name()"),
        ("&divide", "policy.Operation.divide.name()"),
    },
    _STENCIL_SOURCE: {
        ("&Stencil(k).entry", "k.name()"),
        ("&Block8(kernel).run", "kernel.name()"),
    },
    "src/gpu/kernels/elementwise.zig": {
        ('&@field(Module(T), name)', '"zynum_gpu_" ++ name ++ "_" ++ @typeName(T)'),
    },
}
# Plain export fn is outside the legacy declaration count. Check these
# separately so a newly added plain device export still requires review.
DEVICE_PLAIN_EXPORTS = {
    "src/gpu/kernels/lapack/eigen.zig": {
        "zynum_gpu_syev_f32", "zynum_gpu_syev_f64",
        "zynum_gpu_syev_small_f32", "zynum_gpu_syev_small_f64",
    },
    "src/gpu/image.zig": {"zynum_gpu_module_v1"},
}
NON_BLAS_ARTIFACT_CATEGORIES = frozenset({
    "separate_checked_interface", "separate_cpu_interface",
    "separate_device_interface", "test_probe",
})


def classify_symbol(name: str, source_path: str, visibility: str) -> str:
    # These exact source declarations belong to separate checked packages or a
    # test executable. They remain observed, without entering the legacy BLAS
    # artifact's required symbol set or granting any checked-ABI readiness.
    if name in CPU_SOURCE_EXPORTS.get(source_path, ()):
        return "separate_cpu_interface" if visibility == "default" else "unclassified"
    if name in CHECKED_SOURCE_EXPORTS.get(source_path, ()):
        return "separate_checked_interface"
    if source_path == "src/blas/runtime_lifecycle_probe.zig" and name == "main":
        return "test_probe"
    family = _routine_family(name)
    if name.startswith("zynum_internal_") or visibility == "hidden":
        return "internal_bridge"
    if "kernels/arch/" in source_path or name.startswith("zynum_blas_amx_"):
        return "architecture_extension"
    if family in UTILITY:
        return "utility_error"
    if family in RUNTIME:
        return "runtime_control"
    if family in RETAINED:
        return "retained_extension"
    if family in LEVEL1:
        return "standard_level1"
    if family in LEVEL2:
        return "standard_level2"
    if family in LEVEL3:
        return "standard_level3"
    return "unclassified"


def artifact_source_symbol_sets(
    declarations: list[dict[str, Any]],
) -> tuple[set[str], set[str]]:
    scoped = [entry for entry in declarations if entry["category"] not in NON_BLAS_ARTIFACT_CATEGORIES]
    public = {entry["exported_name"] for entry in scoped
              if entry["exported_name"] != "not_observed" and entry["visibility"] != "hidden"}
    hidden = {entry["exported_name"] for entry in scoped
              if entry["exported_name"] != "not_observed" and entry["visibility"] == "hidden"}
    return public, hidden


# Explicit production declaration ownership; do not scan arbitrary interface/test
# trees or silently lose declarations relocated out of the mathematical src tree.
EXPORT_SOURCE_ROOTS = ("src", "interfaces/production/public/c/cholesky")
SOURCE_COMMITMENT_ROOTS = (
    *EXPORT_SOURCE_ROOTS, "interfaces/production/adapters/c/cholesky",
)


def scan_repository_exports(root: Path) -> list[dict[str, Any]]:
    for source in sorted(DEVICE_EXPORT_SITES.keys() | DEVICE_PLAIN_EXPORTS.keys()):
        if not (root / source).is_file():
            raise ObservationError(f"unknown_is_not_pass: missing reviewed device source {source}")
    declarations = [entry for source in EXPORT_SOURCE_ROOTS
                    for entry in scan_zig_exports(root / source, root)]
    _verify_gpu_catalog(root)
    declarations.extend(_scan_repository_planners(root))
    return declarations


def repository_source_commitment(root: Path) -> list[dict[str, str]]:
    paths = [path for source in SOURCE_COMMITMENT_ROOTS
             for path in sorted((root / source).rglob("*.zig"))]
    paths.extend(root / source for source in (*_DEVICE_PLANNER_SOURCES, *_DEVICE_PLANNER_HEADERS)
                 if (root / source).is_file())
    return [{"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path)}
            for path in paths]


def _reviewed_text(root: Path, source: str) -> str:
    try:
        return (root / source).read_text(encoding="utf-8")
    except OSError as exc:
        raise ObservationError(f"unknown_is_not_pass: missing or unreadable reviewed source {source}") from exc


_ZIG_NON_CODE = re.compile(
    r"""//[^\n]*|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|(?m:^[ \t]*\\\\[^\n]*)"""
)


_GEMM_ALIGNED_SOURCE = "src/gpu/kernels/blas/gemm_aligned.zig"
_GEMM_WARP_SOURCE = "src/gpu/kernels/blas/mma_warp.zig"
_GEMM_TENSOR_SOURCE = "src/gpu/kernels/blas/mma.zig"

# Related declaration slices are reviewed together. A matching @export
# expression alone cannot bind the aliases, the loop variants or the ABI.
_GEMM_EXPORT_FORMS = {
    _GEMM_ALIGNED_SOURCE: (
        ('const on_nvptx = @import("builtin").target.cpu.arch == .nvptx64;',
         "const Float = Aligned(.f32_aligned, 1);",
         "const Double = Aligned(.f64_aligned, 2);",
         "const kernel = variant.kernel();", "const T = kernel.scalar;"),
        """
        comptime { if (on_nvptx) {
            @export(&Float.entry, .{ .name = plan.Variant.f32_aligned.kernel().name });
            @export(&Double.entry, .{ .name = plan.Variant.f64_aligned.kernel().name });
        } }
        """,
    ),
    _GEMM_WARP_SOURCE: (
        ('const builtin = @import("builtin");',),
        """
        comptime { if (builtin.target.cpu.arch == .nvptx64) {
            for (.{ plan.Variant.warp_8, plan.Variant.warp_16 }) |variant| {
                const kernel = variant.kernel();
                const tile = kernel.tile;
                if (tile.columns != columns or tile.threads != threads or
                    tile.depth != depth or tile.rows % fragment != 0)
                    @compileError("single-warp GEMM launch does not match the MMA layout");
                @export(&Kernel(tile.rows).entry, .{ .name = kernel.name });
            }
        } }
        """,
    ),
    _GEMM_TN_SOURCE: (
        ("fn Kernel(comptime variant: plan.Variant) type { const shape = variant.kernel().tile;",),
        """
        if (@import("builtin").target.cpu.arch == .nvptx64) {
            for (.{ """ + ", ".join(f"plan.Variant.tn{rows}" for rows in _GEMM_TN_TILES) + """ }) |variant| {
                @export(&Kernel(variant).entry, .{ .name = variant.kernel().name });
            }
        }
        """,
    ),
    _GEMM_NT_SOURCE: (
        ("const kernel = plan.Variant.nt.kernel();",),
        """
        if (@import("builtin").target.cpu.arch == .nvptx64) {
            @export(&zynum_gemm_nt_f64, .{ .name = "zynum_gemm_nt_f64" });
        }
        """,
    ),
    _GEMM_TENSOR_SOURCE: (
        ('const builtin = @import("builtin");',
         "fn Kernel(comptime variant: plan.Variant) type { const tile = variant.kernel().tile;"),
        """
        comptime { if (builtin.target.cpu.arch == .nvptx64) {
            for (.{ plan.Variant.tensor, plan.Variant.streamed }) |variant| {
                @export(&Kernel(variant).entry, .{ .name = variant.kernel().name });
            }
        } }
        """,
    ),
}
_GEMM_VARIANT_NAMES = {
    "simt32": ("f32", "zynum_gemm_nn_f32", "simtLaunch(f32_tile)", None),
    "simt64": ("f64", "zynum_gemm_nn_f64", "simtLaunch(f64_tile)", None),
    "small": ("f64", "zynum_gemm_nn_f64_mma_32_16", ".init(32, 16, 16, 128)", None),
    "medium": ("f64", "zynum_gemm_nn_f64_mma_32_32", ".init(32, 32, 16, 128)", None),
    "large": ("f64", "zynum_gemm_nn_f64_mma_64_64", ".init(64, 64, 16, 256)", None),
    "f32_aligned": ("f32", "zynum_gemm_nn_f32_async_64_32", "aligned_tile", None),
    "f64_aligned": ("f64", "zynum_gemm_nn_f64_async_64_32", "aligned_tile", "simt64"),
    "warp_8": ("f64", "zynum_gemm_nn_f64_mma_8_16", ".init(8, 16, 4, 32)", "tensor"),
    "warp_16": ("f64", "zynum_gemm_nn_f64_mma_16_16", ".init(16, 16, 4, 32)", "tensor"),
    "tensor": ("f64", "zynum_gemm_nn_f64_tensor", ".init(64, 64, 16, 128)", None),
    "streamed": ("f64", "zynum_gemm_nn_f64_mma_stream_32_32", ".init(32, 32, 16, 128)", "tensor"),
    **{f"tn{rows}": ("f64", f"zynum_gemm_tn_f64_{rows}", f".init({rows}, 32, {depth}, {threads})", None)
       for rows, (depth, threads) in _GEMM_TN_TILES.items()},
    "nt": ("f64", "zynum_gemm_nt_f64", ".init(2, 2, 64, 32)", None),
}


def _device_code(text: str) -> str:
    return _ZIG_NON_CODE.sub(lambda m: re.sub(r"[^\n]", " ", m.group()), text)


_ZIG_DEVICE_TOKEN = re.compile(_ZIG_NON_CODE.pattern + r"|[A-Za-z_0-9]+|[^\s]")


def _device_tokens(text: str) -> tuple[str, ...]:
    # Keep each literal indivisible so it cannot masquerade as code.
    return tuple(token for token in _ZIG_DEVICE_TOKEN.findall(text) if not token.startswith("//"))


def _has_single_token_sequence(tokens: tuple[str, ...], pattern: str) -> bool:
    expected = _device_tokens(pattern)
    return sum(
        tokens[i:i + len(expected)] == expected
        for i, token in enumerate(tokens) if token == expected[0]
    ) == 1


def _verify_gemm_exports(text: str, code: str, source: str, plan_text: Optional[str]) -> None:
    def require(condition: bool, reason: str) -> None:
        if not condition:
            raise ObservationError(f"unknown_is_not_pass: {source}: {reason}")

    aliases, export_form = _GEMM_EXPORT_FORMS[source]
    tokens = _device_tokens(text)
    require(len(re.findall(r"\bconst\s+plan\b", code)) == 1,
            "missing or ambiguous GEMM plan import")
    for declaration in ('const plan = @import("../../plan/gemm.zig");', *aliases):
        require(_has_single_token_sequence(tokens, declaration),
                "changed or ambiguous GEMM export binding")
    require(_has_single_token_sequence(tokens, export_form),
            "changed or ambiguous GEMM export block")
    aligned = source == _GEMM_ALIGNED_SOURCE
    t = "T" if aligned else "f64"
    pointer = "allowzero " if aligned or source in (_GEMM_TN_SOURCE, _GEMM_NT_SOURCE) else ""
    entry = "zynum_gemm_nt_f64" if source == _GEMM_NT_SOURCE else "entry"
    _verify_device_entry(text, source, entry,
                         f"a: [*]{pointer}const {t}, b: [*]{pointer}const {t}, c: [*]{t}, "
                         f"m: u32, n: u32, k: u32, lda: u32, ldb: u32, ldc: u32, alpha: {t}, beta: {t}")

    require(plan_text is not None, "missing reviewed GEMM export plan")
    assert plan_text is not None
    plan_code = _device_code(plan_text)
    variants = list(re.finditer(r"\bpub\s+const\s+Variant\s*=\s*enum\s*\{", plan_code))
    require(len(variants) == 1, "missing or ambiguous GEMM Variant enum")
    start = variants[0].end()
    stop = _balanced(plan_code, start - 1, "{", "}")
    constructors = list(re.finditer(
        r"\bpub\s+fn\s+kernel\s*\(\s*comptime\s+k\s*:\s*Variant\s*\)\s*Kernel\s*\{",
        plan_code[start:stop],
    ))
    require(len(constructors) == 1, "missing or ambiguous GEMM kernel constructor")
    start += constructors[0].end()
    stop = _balanced(plan_code, start - 1, "{", "}")
    returned = re.match(r"\s*return\s+switch\s*\(\s*k\s*\)\s*\{", plan_code[start:stop])
    require(returned is not None, "GEMM constructor does not return its Variant map")
    assert returned is not None
    start += returned.end()
    end = _balanced(plan_code, start - 1, "{", "}")
    require(plan_code[end + 1 : stop].strip() == ";", "GEMM constructor has extra code")
    require(plan_code[start:end].count("=>") == len(_GEMM_VARIANT_NAMES),
            "unreviewed GEMM kernel variant")
    variant_tokens = _device_tokens(plan_text[start:end])
    for variant, (scalar, symbol, tile, legacy) in _GEMM_VARIANT_NAMES.items():
        require(variant_tokens.count(f'"{symbol}"') == 1,
                f"missing or ambiguous GEMM symbol for {variant}")
        cases = list(re.finditer(rf"\.{variant}\s*=>\s*\.\{{", plan_code[start:end]))
        require(len(cases) == 1, f"missing or ambiguous GEMM variant {variant}")
        arm = start + cases[0].end()
        arm_end = _balanced(plan_code, arm - 1, "{", "}")
        fields = f'.scalar = {scalar}, .name = "{symbol}", .tile = {tile}'
        if legacy is not None:
            fields += f", .legacy = .{legacy}"
        require(_device_tokens(plan_text[arm:arm_end]) == _device_tokens(fields),
                f"changed GEMM device entry for {variant}")


_PLAIN_EXPORT = r"(?<![@\w])(?:pub\s+)?export\b"
_PLAIN_OR_INDIRECT_EXPORT = r"@export\s*\(|" + _PLAIN_EXPORT


def _require_device_forms(text: str, source: str, *forms: str) -> None:
    tokens = _device_tokens(text)
    for form in forms:
        if not _has_single_token_sequence(tokens, form):
            detail = " ".join(form.strip().split())
            raise ObservationError(f"unknown_is_not_pass: {source}: changed or ambiguous {detail}")


def _verify_device_entry(text: str, source: str, entry: str, parameters: str) -> None:
    tokens = _device_tokens(text)
    if len(re.findall(rf"\bfn\s+{entry}\s*\(", _device_code(text))) != 1 or not any(
        _has_single_token_sequence(tokens, f"fn {entry}({parameters}{trailing}) callconv(.nvptx_kernel) void {{")
        for trailing in ("", ",")
    ):
        raise ObservationError(f"unknown_is_not_pass: {source}: changed or ambiguous device parameters for {entry}")


def _verify_split_exports(text: str, split_plan: Optional[str]) -> None:
    source = _GEMM_SPLIT_SOURCE
    _require_device_forms(
        text, source, 'const Split = @import("../../plan/gemm_split.zig");',
        "fn Kernel(comptime width: Split.Width) type {",
        """
        if (@import("builtin").target.cpu.arch == .nvptx64) {
            for (@import("std").enums.values(Split.Width)) |width| {
                @export(&Kernel(width).entry, .{ .name = width.name() });
            }
            @export(&zynum_nt_merge_f64, .{ .name = Split.merge });
        }
        """,
    )
    _verify_device_entry(text, source, "entry",
                         "a: [*]const f64, b: [*]const f64, tmp: [*]f64, "
                         "m: u32, n: u32, k: u32, lda: u32, ldb: u32, parts: u32")
    _verify_device_entry(text, source, "zynum_nt_merge_f64",
                         "tmp: [*]const f64, c: [*]f64, m: u32, n: u32, ldc: u32, "
                         "parts: u32, alpha: f64, beta: f64")
    if split_plan is None:
        raise ObservationError("unknown_is_not_pass: missing reviewed split GEMM plan")
    values = "".join(f"w{width} = {width}," for width in _GEMM_SPLIT_NAMES)
    symbols = "".join(f'.w{width} => "{name}",' for width, name in _GEMM_SPLIT_NAMES.items())
    _require_device_forms(
        split_plan, _GEMM_SPLIT_PLAN_SOURCE,
        f"pub const Width = enum(u32) {{ {values} pub fn name(width: Width) [:0]const u8 {{"
        f" return switch (width) {{ {symbols} }}; }}",
        'pub const merge = "zynum_nt_merge_f64";',
        'pub const merge_threads = 128;',
        'pub const outputs = 8;',
    )



def _verify_csr_panel_exports(text: str, plan_text: str) -> None:
    # The optional C planner submits the packed FP64 row-panel kernels.
    # Verify their distinct entry layouts and operation-to-entry mapping,
    # not merely the generic @export expressions shared with other CSR paths.
    parameters = (
        "offsets: [*]const u32, indices: [*]const u32, values: [*]const f64, "
        "x: [*]const f64, y: [*]f64, "
    )
    tail = "rows: u32, width: u32"
    _verify_device_entry(text, _CSR_SOURCE, "cooperativeProduct",
                         parameters.replace("values:", "weights:") + "rows: u32, runtime_width: u32")
    _verify_device_entry(text, _CSR_SOURCE, "cooperativeScaled",
                         parameters.replace("values:", "weights:") + "factors: [*]const f64, rows: u32, runtime_width: u32")
    _verify_device_entry(text, _CSR_SOURCE, "product", parameters + tail)
    _verify_device_entry(text, _CSR_SOURCE, "withAux", parameters + "aux: [*]const f64, " + tail)
    _verify_device_entry(
        text, _CSR_SOURCE, "recurrence",
        parameters + "bias: [*]const f64, previous: [*]const f64, " + tail,
    )
    _require_device_forms(
        text, _CSR_SOURCE,
        'const policy = @import("../../plan/csr.zig");',
        "const block_threads = policy.threads;",
        "fn Panel(comptime kind: policy.PanelKernel) type {",
        "const group = kind.group();",
        "const shared_tile = 32;",
        "inline for (0..tile / 8) |step| {",
        "inline for (0..tile / 16) |step| {",
        "var shared_input: [shared_tile][16]Pair align(16) addrspace(.shared) = undefined;",
        "var shared_weight: [8][shared_tile]f64 align(16) addrspace(.shared) = undefined;",
        """
        if (comptime group == 8 and (op == .scaled or op == .product)) {
            if (width == 32 and nvvm.@"llvm.nvvm.read.ptx.sreg.nctaid.x"() == rows / 8 and
                (@intFromPtr(x) | @intFromPtr(y)) % 16 == 0)
            {
                return gatherShared32(offsets, indices, values, x, y, aux, tid, bid);
            }
        }
        """,
        "fn SmallCooperative(comptime width: u32, comptime op: policy.PanelOperation) type {",
        "const tile = 32;",
        "const lanes = group_rows * width;",
        "const groups_per_block = units;",
        "var shared_input: [units][tile][width]f64 align(16) addrspace(.shared) = undefined;",
        "var shared_weight: [units][local_rows][tile + 1]f64 align(16) addrspace(.shared) = undefined;",
        """
        if (runtime_width != width) return;
        run(offsets, indices, weights, x, y, null, rows);
        """,
        """
        if (runtime_width != width) return;
        run(offsets, indices, weights, x, y, factors, rows);
        """,
        "if (groups_per_block > 1) {",
        "k += @min(tile, limit - k);",
        "const op = kind.operation();",
        "run(offsets, indices, values, x, y, null, null, rows, width);",
        "run(offsets, indices, values, x, y, aux, null, rows, width);",
        "run(offsets, indices, values, x, y, bias, previous, rows, width);",
        """
        comptime {
            for (std.enums.values(policy.PanelKernel)) |k| {
                if (k.smallCooperativeWidth()) |width| {
                    const M = SmallCooperative(width, k.operation());
                    switch (k.operation()) {
                        .product => @export(&M.cooperativeProduct, .{ .name = k.name() }),
                        .scaled => @export(&M.cooperativeScaled, .{ .name = k.name() }),
                        else => unreachable,
                    }
                    continue;
                }
                const M = Panel(k);
                switch (k.operation()) {
                    .product => @export(&M.product, .{ .name = k.name() }),
                    .scaled, .add => @export(&M.withAux, .{ .name = k.name() }),
                    .chebyshev => @export(&M.recurrence, .{ .name = k.name() }),
                }
            }
        }
        """,
    )
    _require_device_forms(
        plan_text, _CSR_PLAN_SOURCE,
        "pub const threads = 128;",
        """
        pub const PanelOperation = enum(u32) {
            product = 1, scaled = 2, add = 3, chebyshev = 4,
            pub fn buffers(self: PanelOperation) usize {
                return switch (self) {
                    .product => 5,
                    .scaled, .add => 6,
                    .chebyshev => 7,
                };
            }
        };
        """,
        """
        pub const PanelKernel = enum {
            product,
            scaled,
            add,
            chebyshev,
            product8,
            scaled8,
            add_block8,
            chebyshev_block8,
            product8_cta32_w8,
            product8_cta32_w16,
            scaled8_cta32_w8,
            scaled8_cta32_w16,

            pub fn smallCooperativeWidth(self: PanelKernel) ?u32 {
                return switch (self) {
                    .product8_cta32_w8, .scaled8_cta32_w8 => 8,
                    .product8_cta32_w16, .scaled8_cta32_w16 => 16,
                    else => null,
                };
            }

            pub fn group(self: PanelKernel) u32 {
                return switch (self) {
                    .product8, .scaled8 => 8,
                    .product8_cta32_w8, .product8_cta32_w16, .scaled8_cta32_w8, .scaled8_cta32_w16 => 8,
                    else => 1,
                };
            }

            pub fn operation(self: PanelKernel) PanelOperation {
                return switch (self) {
                    .product, .product8 => .product,
                    .product8_cta32_w8, .product8_cta32_w16 => .product,
                    .scaled, .scaled8 => .scaled,
                    .scaled8_cta32_w8, .scaled8_cta32_w16 => .scaled,
                    .add, .add_block8 => .add,
                    .chebyshev, .chebyshev_block8 => .chebyshev,
                };
            }

            /// A column block compresses indices only. The payload still contains
            /// one coefficient for each scalar column in the block.
            pub fn blockColumns(self: PanelKernel) u32 {
                return switch (self) {
                    .add_block8, .chebyshev_block8 => 8,
                    else => 1,
                };
            }

            pub fn alignment(self: PanelKernel, slot: usize) u32 {
                if (slot < 2) return 4;
                return if (self.blockColumns() == 8) 16 else 8;
            }

            fn usesRowGrid(self: PanelKernel, width: u32) bool {
                return self.group() == 8 and (width == 1 or width == 2 or width == 4);
            }

            fn usesCooperativeGrid(self: PanelKernel, width: u32) bool {
                return self.group() == 8 and width == 32;
            }

            fn blockCount(rows: u32, width: u32) u32 {
                const work = @as(u64, rows) * width;
                // Valid extents are nonzero, rows fit u32 and width <= 32.
                return @intCast(1 + (work - 1) / threads);
            }

            /// Narrow shared-index products provision a lane per output row/RHS.
            /// Block CSR uses one thread per pair of RHS when possible.
            /// Other panels retain a lane per group/RHS.
            pub fn blocks(self: PanelKernel, rows: u32, width: u32) ?u32 {
                if (rows == 0 or width == 0 or width > 32 or rows % self.group() != 0) return null;
                if (self.smallCooperativeWidth()) |w| {
                    if (width != w) return null;
                    return blockCount(rows, width);
                }
                if (self.blockColumns() == 8) {
                    if (!std.math.isPowerOfTwo(width)) return null;
                    return blockCount(rows, @max(1, width / 2));
                }
                return blockCount(if (self.usesRowGrid(width)) rows else rows / self.group(), width);
            }

            /// Accept the original exact group grid, the narrow row grid,
            /// and the cooperative W32 grid. No arbitrary padding is valid.
            fn validGrid(self: PanelKernel, rows: u32, width: u32, grid: [3]u32) bool {
                const preferred = self.blocks(rows, width) orelse return false;
                if (grid[1] != 1 or grid[2] != 1) return false;
                return grid[0] == preferred or
                    (self.usesRowGrid(width) and grid[0] == blockCount(rows / self.group(), width)) or
                    (self.usesCooperativeGrid(width) and grid[0] == rows / self.group());
            }

            pub fn name(self: PanelKernel) [:0]const u8 {
                return switch (self) {
                    inline else => |k| "zynum_csr_panel_f64_" ++ @tagName(k),
                };
            }
        };
        """,
        """
        pub const PanelShape = struct {
            rows: u32, columns: u32, entries: u32, width: u32,
            group_rows: u32, operation: PanelOperation, block_columns: u32 = 1,
        """,
        "self.operation == k.operation() and self.block_columns == k.blockColumns()",
        "return self.selectSmallCooperative(k);",
        """
        fn selectSmallCooperative(self: PanelShape, k: PanelKernel) PanelKernel {
            const minimum_terms = 32;
            if (k != .product8 and k != .scaled8) return k;
            const groups = self.rows / k.group();
            if (self.entries / groups < minimum_terms) return k;
            return switch (self.width) {
                8 => if (k == .product8) .product8_cta32_w8 else .scaled8_cta32_w8,
                16 => if (k == .product8) .product8_cta32_w16 else .scaled8_cta32_w16,
                else => k,
            };
        }
        """,
        """
        fn preferCooperativeGrid(self: PanelShape, k: PanelKernel) bool {
            const groups = self.rows / k.group();
            return k.usesCooperativeGrid(self.width) and self.entries / groups >= 16;
        }
        """,
        """
        const k = try self.kernel();
        const groups = self.rows / k.group();
        if (offsets.len != @as(u64, groups) + 1 or columns.len != self.entries or
            offsets[0] != 0 or offsets[groups] != self.entries) return error.InvalidCsr;
        """,
        "const complete_columns = self.columns / k.blockColumns();",
        "if (column >= complete_columns) return error.InvalidCsr;",
        "const elements = @as(u64, self.rows) * self.width;",
        "const blocks = if (self.preferCooperativeGrid(k)) groups else k.blocks(self.rows, self.width) orelse return error.InvalidShape;",
        "if (!kind.validGrid(rows, width, grid)) return false;",
        """
        return .{
            .kernel = k, .blocks = blocks,
            .bytes = .{
                (@as(u64, groups) + 1) * 4,
                @as(u64, self.entries) * 4,
                @as(u64, self.entries) * k.group() * k.blockColumns() * 8,
                @as(u64, self.columns) * self.width * 8,
                elements * 8,
                switch (self.operation) {
                    .product => 0,
                    .scaled => @as(u64, self.rows) * 8,
                    .add, .chebyshev => elements * 8,
                },
                if (self.operation == .chebyshev) elements * 8 else 0,
            },
        };
        """,
        """
        pub const PanelLaunch = struct {
            kernel: PanelKernel, blocks: u32, bytes: [7]u64,
        };
        """,
    )



def _verify_products_exports(text: str, plan_text: str) -> None:
    # The public striped, contiguous, and Hermitian policies use separate rounded products and a
    # deterministic partial/finish pair. Its device argument order and
    # workspaces must agree with the C planner and signature catalog.
    _verify_device_entry(
        text, _PRODUCTS_SOURCE, "partial",
        "a: [*]const f64, b: [*]const f64, c: [*]const f64, sums: [*]f64, "
        "rows: u32, width: u32, fields: u32, parts: u32, weight: f64",
    )
    _verify_device_entry(
        text, _PRODUCTS_SOURCE, "finish",
        "sums: [*]const f64, result: [*]f64, width: u32, parts: u32",
    )
    _verify_device_entry(
        text, _PRODUCTS_SOURCE, "contiguous",
        "a: [*]const f64, b: [*]const f64, c: [*]const f64, sums: [*]f64, "
        "rows: u32, width: u32, fields: u32, parts: u32, weight: f64",
    )
    _verify_device_entry(
        text, _PRODUCTS_SOURCE, "hermitian",
        "a: [*]const f64, b: [*]const f64, _: [*]const f64, sums: [*]f64, "
        "rows: u32, width: u32, _: u32, parts: u32, weight: f64",
    )
    _require_device_forms(
        text, _PRODUCTS_SOURCE,
        'const policy = @import("../../plan/column_products.zig");',
        "const threads = policy.threads;",
        """
        comptime {
            @export(&partial, .{ .name = policy.partial });
            @export(&finish, .{ .name = policy.finish });
            @export(&contiguous, .{ .name = policy.contiguous });
            @export(&hermitian, .{ .name = policy.hermitian });
        }
        """,
        """
        const at = block * threads + tid;
        const stride = parts * width;
        if (at >= stride) return;
        const end = @as(u64, rows) * width;
        """,
        """
        if (fields == 2) {
            const column = at % width;
            const half = width / 2;
            const opposite = if (column < half) column + half else column - half;
            var j: u64 = at - column + opposite;
            while (i < end) : ({
                i += stride;
                j += stride;
            }) {
                const scaled = weight * a[i];
                direct += scaled * b[j];
                cross += scaled * b[j ^ 1];
            }
            sums[at] = direct;
            sums[stride + at] = cross;
            return;
        }
        """,
        """
        while (i < end) : (i += stride) {
            const x = b[i];
            direct += (weight * a[i]) * x;
            if (fields == 3) {
                const scaled = weight * x;
                cross += scaled * c[i];
                square += scaled * x;
            }
        }
        sums[at] = direct;
        if (fields == 3) {
            sums[stride + at] = cross;
            sums[2 * stride + at] = square;
        }
        """,
        """
        fn contiguous(a: [*]const f64, b: [*]const f64, c: [*]const f64, sums: [*]f64,
        rows: u32, width: u32, fields: u32, parts: u32, weight: f64) callconv(.nvptx_kernel) void {
            @setFloatMode(.strict);
            const tid = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
            const at = block * threads + tid;
            const stride = parts * width;
            if (at >= stride) return;
            const part = at / width;
            const column = at % width;
            const length = rows / parts;
            var i = @as(u64, part) * length * width + column;
            const end = i + @as(u64, length) * width;
            var direct: f64 = 0;
            var cross: f64 = 0;
            var square: f64 = 0;
            while (i < end) : (i += width) {
                const x = b[i];
                direct += (weight * a[i]) * x;
                if (fields == 3) {
                    const scaled = weight * x;
                    cross += scaled * c[i];
                    square += scaled * x;
                }
            }
            sums[at] = direct;
            if (fields == 3) {
                sums[stride + at] = cross;
                sums[2 * stride + at] = square;
            }
        }
        """,
        """
        fn hermitian(a: [*]const f64, b: [*]const f64, _: [*]const f64, sums: [*]f64,
        rows: u32, width: u32, _: u32, parts: u32, weight: f64) callconv(.nvptx_kernel) void {
            @setFloatMode(.strict);
            const tid = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
            const at = 2 * (block * threads + tid);
            const stride = parts * width;
            if (at >= stride) return;
            const end = @as(u64, rows) * width;
            var real: f64 = 0;
            var imag: f64 = 0;
            var i: u64 = at;
            while (i < end) : (i += stride) {
                const ar = weight * a[i];
                const ai = weight * a[i + 1];
                const br = b[i];
                const bi = b[i + 1];
                real += ar * br + ai * bi;
                imag += ar * bi - ai * br;
            }
            sums[at] = real;
            sums[at + 1] = imag;
        }
        """,
        "const start = (scalar / width) * (parts * width) + scalar % width;",
        """
        while (p < parts) : (p += threads) sum += sums[start + p * width];
        inline for (.{ 16, 8, 4, 2, 1 }) |distance| sum += warp.readXor(f64, sum, distance);
        if (tid % warp.width == 0) warp_sums[tid / warp.width] = sum;
        nvvm.@"llvm.nvvm.barrier0"();
        if (tid == 0) {
            var total = warp_sums[0];
            inline for (1..threads / warp.width) |i| total += warp_sums[i];
            result[scalar] = total;
        }
        """,
    )
    for entry in ("partial", "finish", "contiguous", "hermitian"):
        code = _device_code(text)
        matches = list(re.finditer(rf"\bfn\s+{entry}\s*\(", code))
        if len(matches) != 1:
            raise ObservationError(f"unknown_is_not_pass: {_PRODUCTS_SOURCE}: missing or ambiguous {entry}")
        end = _balanced(code, matches[0].end()-1)
        if not re.match(r"\s*callconv\s*\(\s*\.nvptx_kernel\s*\)\s*void\s*\{", code[end+1:]):
            raise ObservationError(f"unknown_is_not_pass: {_PRODUCTS_SOURCE}: changed {entry} kernel convention")
        after = code.index("{", end+1)
        # Read the original text (the code representation masks strings).
        if _device_tokens(text[after+1:_balanced(code, after, "{", "}")])[:len(_device_tokens("@setFloatMode(.strict);"))] != _device_tokens("@setFloatMode(.strict);"):
            raise ObservationError(f"unknown_is_not_pass: {_PRODUCTS_SOURCE}: changed {entry} floating policy")
    _require_device_forms(
        plan_text, _PRODUCTS_PLAN_SOURCE,
        'pub const partial = "zynum_column_products_f64";',
        'pub const contiguous = "zynum_column_products_contiguous_f64";',
        'pub const hermitian = "zynum_column_products_hermitian_f64";',
        'pub const finish = "zynum_column_products_reduce_f64";',
        "pub const threads = 256;", "pub const max_parts = 65536;",
        """
        pub const Plan = struct {
            partial_blocks: u32, result_blocks: u32,
            panel_bytes: u64, scratch_bytes: u64, output_bytes: u64,
        };
        """,
        """
        pub fn plan(rows: u32, width: u32, fields: u32, parts: u32, weight: f64)
        error{ InvalidShape, Unsupported }!Plan {
            if (rows == 0 or width == 0 or parts == 0 or parts > rows or !std.math.isFinite(weight))
                return error.InvalidShape;
            if (fields == 2 and width % 4 != 0) return error.InvalidShape;
            if (width > 32 or parts > max_parts or (fields != 1 and fields != 2 and fields != 3))
                return error.Unsupported;
            return .{
                .partial_blocks = (parts * width + threads - 1) / threads,
                .result_blocks = fields * width,
                .panel_bytes = @as(u64, rows) * width * 8,
                .scratch_bytes = @as(u64, parts) * width * fields * 8,
                .output_bytes = width * fields * 8,
            };
        }
        """,
        """
        pub fn planContiguous(rows: u32, width: u32, fields: u32, parts: u32, weight: f64)
        error{ InvalidShape, Unsupported }!Plan {
            if (fields == 2) return error.Unsupported;
            const p = try plan(rows, width, fields, parts, weight);
            if (rows % parts != 0) return error.InvalidShape;
            return p;
        }
        """,
        """
        pub fn planHermitian(rows: u32, width: u32, fields: u32, parts: u32, weight: f64)
        error{ InvalidShape, Unsupported }!Plan {
            if (fields != 1) return error.Unsupported;
            if (width % 2 != 0) return error.InvalidShape;
            var p = try plan(rows, width, fields, parts, weight);
            p.partial_blocks = (parts * (width / 2) + threads - 1) / threads;
            return p;
        }
        """,
        """
        fn validSpan(base: u64, bytes: u64) bool {
            return base != 0 and base % @alignOf(f64) == 0 and base <= std.math.maxInt(u64) - bytes;
        }
        fn disjoint(a: u64, a_bytes: u64, b: u64, b_bytes: u64) bool {
            return if (a <= b) b - a >= a_bytes else a - b >= b_bytes;
        }
        """,
        """
        pub fn validPartialLaunch(grid: [3]u32, args: anytype) bool {
            const p = plan(args[4], args[5], args[6], args[7], args[8]) catch return false;
            return validPartialSpans(p, grid, args);
        }
        pub fn validContiguousLaunch(grid: [3]u32, args: anytype) bool {
            const p = planContiguous(args[4], args[5], args[6], args[7], args[8]) catch return false;
            return validPartialSpans(p, grid, args);
        }
        pub fn validHermitianLaunch(grid: [3]u32, args: anytype) bool {
            const p = planHermitian(args[4], args[5], args[6], args[7], args[8]) catch return false;
            return args[2] == args[0] and validPartialSpans(p, grid, args);
        }
        """,
        """
        fn validPartialSpans(p: Plan, grid: [3]u32, args: anytype) bool {
            if (!std.mem.eql(u32, &grid, &.{ p.partial_blocks, 1, 1 })) return false;
            const scratch: u64 = args[3];
            if (!validSpan(scratch, p.scratch_bytes)) return false;
            inline for (0..3) |i| {
                const base: u64 = args[i];
                if (i == 2 and args[6] != 3) {
                    if (!validSpan(base, @sizeOf(f64))) return false;
                } else if (!validSpan(base, p.panel_bytes) or
                    !disjoint(base, p.panel_bytes, scratch, p.scratch_bytes)) return false;
            }
            return true;
        }
        """,
    )


def _verify_panel_exports(text: str, plan_text: str) -> None:
    # Verify packed-row parity, separate rounded arithmetic, and the scale
    # specialization that never reads the overwrite-only output allocation.
    _verify_device_entry(
        text, _PANEL_SOURCE, "entry",
        "x: [*]const f64, y: [*]f64, rows: u32, width: u32, even: f64, odd: f64",
    )
    _verify_device_entry(
        text, _PANEL_SOURCE, "fusedEntry",
        "x: [*]const f64, y: [*]f64, rows: u32, width: u32, even: f64, odd: f64",
    )
    _require_device_forms(
        text, _PANEL_SOURCE,
        'const policy = @import("../../plan/panel.zig");',
        """
        fn Kernel(comptime operation: policy.Operation) type {
            return struct {
                fn entry(x: [*]const f64, y: [*]f64, rows: u32, width: u32, even: f64, odd: f64) callconv(.nvptx_kernel) void {
                    @setFloatMode(.strict);
                    const tid = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
                    const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
                    const at = @as(u64, block) * policy.threads + tid;
                    if (at >= @as(u64, rows) * width) return;
                    const weight = policy.columnWeight(at, width, even, odd);
                    // The whole-overwrite operation never reads the output.
                    const previous = if (operation == .scale) 0.0 else y[at];
                    const input = if (operation == .swap_axpy) at ^ 1 else at;
                    y[at] = policy.update(operation, x[input], previous, weight);
                }
            };
        }

        comptime {
            for (std.enums.values(policy.Operation)) |operation| {
                const M = Kernel(operation);
                @export(&M.entry, .{ .name = operation.name() });
            }
        }
        """,
        """
        fn FusedKernel(comptime operation: policy.Operation) type {
            return struct {
                fn fusedEntry(x: [*]const f64, y: [*]f64, rows: u32, width: u32, even: f64, odd: f64) callconv(.nvptx_kernel) void {
                    @setFloatMode(.strict);
                    const at = panelIndex();
                    if (at >= @as(u64, rows) * width) return;
                    const weight = policy.columnWeight(at, width, even, odd);
                    const previous = if (operation == .scale) 0.0 else y[at];
                    y[at] = policy.fusedUpdate(operation, x[at], previous, weight);
                }
            };
        }
        comptime {
            for (std.enums.values(policy.Operation)) |operation| {
                if (operation.supportsFused()) {
                    const M = FusedKernel(operation);
                    @export(&M.fusedEntry, .{ .name = operation.fusedName() });
                }
            }
        }
        """,
    )
    _require_device_forms(
        plan_text, _PANEL_PLAN_SOURCE,
        """
        pub const threads = 256;
        pub const max_width = 32;

        pub const Operation = enum {
            scale,
            axpy,
            swap_axpy,

            pub fn name(self: Operation) [:0]const u8 {
                return switch (self) {
                    inline else => |operation| "zynum_panel_f64_" ++ @tagName(operation),
                };
            }
            pub fn supportsFused(self: Operation) bool {
                return self == .scale or self == .axpy;
            }
            pub fn fusedName(self: Operation) [:0]const u8 {
                return switch (self) {
                    inline else => |operation| "zynum_panel_f64_" ++ @tagName(operation) ++ "_fused",
                };
            }
        };

        pub const Plan = struct {
            blocks: u32,
            bytes: u64,
        };

        pub fn plan(rows: u32, width: u32, even: f64, odd: f64) error{ InvalidShape, Unsupported, SizeOverflow }!Plan {
            if (rows == 0 or width == 0 or !std.math.isFinite(even) or !std.math.isFinite(odd))
                return error.InvalidShape;
            if (width > max_width) return error.Unsupported;
            const elements = std.math.mul(u64, rows, width) catch return error.SizeOverflow;
            const bytes = std.math.mul(u64, elements, @sizeOf(f64)) catch return error.SizeOverflow;
            return .{
                // The maximum panel has fewer than 2^37 elements, so the grid fits
                // the CUDA x-dimension limit after dividing by the block size.
                .blocks = @intCast(1 + (elements - 1) / threads),
                .bytes = bytes,
            };
        }

        pub inline fn columnWeight(index: u64, width: u32, even: f64, odd: f64) f64 {
            // Alternation in the linear panel already matches each row for even
            // widths. Odd widths need the actual column index to reset parity.
            const parity = if (width % 2 == 0) index % 2 else (index % width) % 2;
            return if (parity == 0) even else odd;
        }

        pub inline fn update(comptime operation: Operation, x: f64, y: f64, weight: f64) f64 {
            @setFloatMode(.strict);
            const product = weight * x;
            return switch (operation) {
                .scale => product,
                .axpy, .swap_axpy => y + product,
            };
        }
        pub inline fn fusedUpdate(comptime operation: Operation, x: f64, y: f64, weight: f64) f64 {
            @setFloatMode(.strict);
            return switch (operation) {
                .scale => @mulAdd(f64, weight, x, 0.0),
                .axpy => @mulAdd(f64, weight, x, y),
                .swap_axpy => unreachable,
            };
        }

        /// Standalone CUDA launches have no allocation metadata. Validate
        /// exact geometry, scalar policy, address arithmetic and disjoint byte spans.
        pub fn validLaunch(comptime operation: Operation, grid: [3]u32, args: anytype) bool {
            if (operation == .swap_axpy and args[3] % 2 != 0) return false;
            const p = plan(args[2], args[3], args[4], args[5]) catch return false;
            if (!std.mem.eql(u32, &grid, &.{ p.blocks, 1, 1 })) return false;
            const x = args[0];
            const y = args[1];
            for ([_]u64{ x, y }) |base| {
                if (base == 0 or base % @alignOf(f64) != 0 or base > std.math.maxInt(u64) - p.bytes) return false;
            }
            return (if (x < y) y - x else x - y) >= p.bytes;
        }
        """,
    )
    _verify_mix_exports(text, plan_text)
    _require_device_forms(text, _PANEL_SOURCE, """
fn rademacher(noalias output: [*]u64, noalias prefixes: [*]const u64, rows: u32, width: u32, first_index: u64, round0: u64, round1: u64, round2: u64, round3: u64, magnitude_bits: u64) callconv(.nvptx_kernel) void {
    const at = panelIndex();
    if (at >= @as(u64, rows) * width) return;
    const row = policy.rademacherRow(at, width);
    const column: u32 = @intCast(at - row * width);
    output[at] = policy.rademacherBits(prefixes[column], first_index + row, .{ round0, round1, round2, round3 }, magnitude_bits);
}

comptime {
    @export(&rademacher, .{ .name = policy.rademacher_name });
}
    """)
    _require_device_forms(plan_text, _PANEL_PLAN_SOURCE,
                          'const scalar = @import("scalar.zig");', """
pub const rademacher_name = "zynum_rademacher_f64";

pub fn rademacherPlan(rows: u32, width: u32, first_index: u64, magnitude: f64) error{ InvalidShape, Unsupported, SizeOverflow }!Plan {
    if (!scalar.isPositiveFinite(magnitude)) return error.InvalidShape;
    const p = try plan(rows, width, magnitude, magnitude);
    if (first_index > std.math.maxInt(u64) - @as(u64, rows - 1)) return error.SizeOverflow;
    return p;
}

inline fn splitMix64(value: u64) u64 {
    var z = value +% 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

/// Divide a valid packed linear index by the validated panel width. The
/// power-of-two path covers the usual full random panels without division.
pub inline fn rademacherRow(at: u64, width: u32) u64 {
    if (width & (width - 1) == 0) return at >> @as(u6, @intCast(@ctz(width)));
    return if (at <= std.math.maxInt(u32)) @as(u32, @intCast(at)) / width else at / width;
}

pub inline fn rademacherBits(prefix: u64, index: u64, rounds: [4]u64, magnitude_bits: u64) u64 {
    var x = splitMix64(prefix ^ index);
    inline for (rounds) |round| x = splitMix64(x ^ round);
    return magnitude_bits ^ ((1 - (x & 1)) << 63);
}

pub fn validRademacherLaunch(grid: [3]u32, args: anytype) bool {
    const p = rademacherPlan(args[2], args[3], args[4], @bitCast(args[9])) catch return false;
    if (!std.mem.eql(u32, &grid, &.{ p.blocks, 1, 1 })) return false;
    const output = args[0];
    const prefix = args[1];
    const prefix_bytes = @as(u64, args[3]) * @sizeOf(u64);
    if (output == 0 or output % 8 != 0 or output > std.math.maxInt(u64) - p.bytes) return false;
    if (prefix == 0 or prefix % 8 != 0 or prefix > std.math.maxInt(u64) - prefix_bytes) return false;
    return if (output < prefix) prefix - output >= p.bytes else output - prefix >= prefix_bytes;
}
    """)


def _verify_mix_exports(text: str, plan_text: str) -> None:
    _require_device_forms(
        text, _PANEL_SOURCE,
        """
        inline fn panelIndex() u64 {
            const tid = nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();
            const block = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"();
            return @as(u64, block) * policy.threads + tid;
        }

        """,
        """
        fn MixKernel(comptime variant: policy.MixVariant, comptime fused: bool) type {
            const outputs = variant.outputs();
            const inputs = variant.mixInputs();
            return struct {
                inline fn run(xs: [inputs][*]const f64, coefficients: [*]const f64, ys: [outputs][*]f64, rows: u32, width: u32) void {
                    @setFloatMode(.strict);
                    const at = panelIndex();
                    if (at >= @as(u64, rows) * width) return;
                    var sums: [outputs]f64 = undefined;
                    inline for (0..outputs) |y| {
                        sums[y] = if (comptime variant.overwrites()) 0.0 else ys[y][at];
                    }
                    inline for (0..inputs) |i| {
                        // Load each input exactly once per lane, keeping all the
                        // independent output accumulators live across the ordered terms.
                        const x = xs[i][at];
                        inline for (0..outputs) |y| {
                            sums[y] = if (fused)
                                policy.fusedMixTerm(sums[y], coefficients[inputs * y + i], x)
                            else
                                policy.mixTerm(sums[y], coefficients[inputs * y + i], x);
                        }
                    }
                    inline for (0..outputs) |y| ys[y][at] = sums[y];
                }
        """,
        """
        fn mixSquare(noalias x: [*]const f64, noalias y: [*]f64, rows: u32, width: u32) callconv(.nvptx_kernel) void {
            const at = panelIndex();
            if (at < @as(u64, rows) * width) y[at] = policy.square(x[at]);
        }

        fn mixAddNormsq(noalias x: [*]const f64, noalias z: [*]const f64, noalias y: [*]f64, rows: u32, width: u32, weight: f64) callconv(.nvptx_kernel) void {
            const at = panelIndex();
            if (at < @as(u64, rows) * width) y[at] = policy.addNormsq(x[at], z[at], y[at], weight);
        }

        comptime {
            for (std.enums.values(policy.MixVariant)) |variant| {
                switch (variant.operation()) {
                    .assign, .add => {
                        const K = MixKernel(variant, false);
                        switch (variant.outputs()) {
                            1 => @export(&K.entry1, .{ .name = variant.name() }),
                            2 => @export(&K.entry2, .{ .name = variant.name() }),
                            3 => @export(&K.entry3, .{ .name = variant.name() }),
                            4 => @export(&K.entry4, .{ .name = variant.name() }),
                            else => unreachable,
                        }
                    },
                    .assign4, .add4 => {
                        const K = MixKernel(variant, false);
                        switch (variant.outputs()) {
                            1 => @export(&K.entry4x1, .{ .name = variant.name() }),
                            2 => @export(&K.entry4x2, .{ .name = variant.name() }),
                            3 => @export(&K.entry4x3, .{ .name = variant.name() }),
                            4 => @export(&K.entry4x4, .{ .name = variant.name() }),
                            else => unreachable,
                        }
                    },
                    .square => @export(&mixSquare, .{ .name = variant.name() }),
                    .add_normsq => @export(&mixAddNormsq, .{ .name = variant.name() }),
                }
            }
        }
        """,
        """
        comptime {
            for (std.enums.values(policy.MixVariant)) |variant| {
                if (!variant.supportsFused()) continue;
                const K = MixKernel(variant, true);
                if (variant.mixInputs() == policy.mix_inputs) {
                    switch (variant.outputs()) {
                        1 => @export(&K.entry1, .{ .name = variant.fusedName() }),
                        2 => @export(&K.entry2, .{ .name = variant.fusedName() }),
                        3 => @export(&K.entry3, .{ .name = variant.fusedName() }),
                        4 => @export(&K.entry4, .{ .name = variant.fusedName() }),
                        else => unreachable,
                    }
                } else {
                    switch (variant.outputs()) {
                        1 => @export(&K.entry4x1, .{ .name = variant.fusedName() }),
                        2 => @export(&K.entry4x2, .{ .name = variant.fusedName() }),
                        3 => @export(&K.entry4x3, .{ .name = variant.fusedName() }),
                        4 => @export(&K.entry4x4, .{ .name = variant.fusedName() }),
                        else => unreachable,
                    }
                }
            }
        }
        """,
    )
    # All pointer parameters are disjoint by contract, including the
    # coefficient table. Check argument order as well as pointer types.
    for inputs in (4, 8):
        for outputs in range(1, 5):
            entry = f"entry4x{outputs}" if inputs == 4 else f"entry{outputs}"
            x = [f"x{i}" for i in range(inputs)]
            y = [f"y{i}" for i in range(outputs)]
            parameters = ", ".join([
                *(f"noalias {name}: [*]const f64" for name in x),
                "noalias coefficients: [*]const f64",
                *(f"noalias {name}: [*]f64" for name in y),
                "rows: u32", "width: u32",
            ])
            _require_device_forms(
                text, _PANEL_SOURCE,
                f"fn {entry}({parameters}) callconv(.nvptx_kernel) void {{"
                f"run(.{{{', '.join(x)}}}, coefficients, .{{{', '.join(y)}}}, rows, width);"
                "}",
            )
    _require_device_forms(
        plan_text, _PANEL_PLAN_SOURCE,
        """
        pub const MixOperation = enum { assign, add, square, add_normsq, assign4, add4 };
        pub const mix_inputs = 8;
        pub const mix_max_outputs = 4;

        pub const MixVariant = enum {
            assign1,
            assign2,
            assign3,
            assign4,
            add1,
            add2,
            add3,
            add4,
            square,
            add_normsq,
            assign4x1,
            assign4x2,
            assign4x3,
            assign4x4,
            add4x1,
            add4x2,
            add4x3,
            add4x4,

            pub fn name(self: MixVariant) [:0]const u8 {
                return switch (self) {
                    inline else => |variant| "zynum_mix_f64_" ++ @tagName(variant),
                };
            }

            pub fn supportsFused(self: MixVariant) bool {
                return self.mixInputs() != 0;
            }
            pub fn fusedName(self: MixVariant) [:0]const u8 {
                return switch (self) {
                    inline else => |variant| "zynum_mix_f64_" ++ @tagName(variant) ++ "_fused",
                };
            }
            pub fn operation(self: MixVariant) MixOperation {
                return switch (self) {
                    .assign1, .assign2, .assign3, .assign4 => .assign,
                    .add1, .add2, .add3, .add4 => .add,
                    .assign4x1, .assign4x2, .assign4x3, .assign4x4 => .assign4,
                    .add4x1, .add4x2, .add4x3, .add4x4 => .add4,
                    .square => .square,
                    .add_normsq => .add_normsq,
                };
            }

            pub fn outputs(self: MixVariant) u32 {
                return switch (self) {
                    .assign1, .add1, .assign4x1, .add4x1, .square, .add_normsq => 1,
                    .assign2, .add2, .assign4x2, .add4x2 => 2,
                    .assign3, .add3, .assign4x3, .add4x3 => 3,
                    .assign4, .add4, .assign4x4, .add4x4 => 4,
                };
            }

            pub fn mixInputs(self: MixVariant) u32 {
                return switch (self.operation()) {
                    .assign, .add => mix_inputs,
                    .assign4, .add4 => 4,
                    .square, .add_normsq => 0,
                };
            }

            pub fn coefficientBinding(self: MixVariant) ?u32 {
                const inputs = self.mixInputs();
                return if (inputs == 0) null else inputs;
            }

            pub fn overwrites(self: MixVariant) bool {
                return switch (self.operation()) {
                    .assign, .assign4, .square => true,
                    else => false,
                };
            }

            pub fn readBuffers(self: MixVariant) u32 {
                return switch (self.operation()) {
                    .assign, .add, .assign4, .add4 => self.mixInputs() + 1,
                    .square => 1,
                    .add_normsq => 2,
                };
            }

            pub fn buffers(self: MixVariant) u32 {
                return self.readBuffers() + self.outputs();
            }

            pub fn parameters(comptime self: MixVariant) []const type {
                const count = comptime self.buffers();
                const weighted = comptime self.operation() == .add_normsq;
                const types = comptime blk: {
                    var result: [count + 2 + @intFromBool(weighted)]type = undefined;
                    for (0..count) |i| result[i] = u64;
                    result[count] = u32;
                    result[count + 1] = u32;
                    if (weighted) result[count + 2] = f64;
                    break :blk result;
                };
                return &types;
            }
        };

        pub fn mixVariant(operation: MixOperation, outputs: u32) ?MixVariant {
            for (std.enums.values(MixVariant)) |variant| {
                if (variant.operation() == operation and variant.outputs() == outputs) return variant;
            }
            return null;
        }

        pub fn mixPlan(variant: MixVariant, rows: u32, width: u32, weight: f64) error{ InvalidShape, Unsupported, SizeOverflow }!Plan {
            if (variant.operation() != .add_normsq and weight != 0.0) return error.InvalidShape;
            return plan(rows, width, weight, 0.0);
        }

        pub inline fn mixTerm(sum: f64, coefficient: f64, value: f64) f64 {
            @setFloatMode(.strict);
            const product = coefficient * value;
            return sum + product;
        }

        pub inline fn fusedMixTerm(sum: f64, coefficient: f64, value: f64) f64 {
            @setFloatMode(.strict);
            return @mulAdd(f64, coefficient, value, sum);
        }
        pub inline fn square(value: f64) f64 {
            @setFloatMode(.strict);
            return value * value;
        }

        pub inline fn addNormsq(x: f64, z: f64, prior: f64, weight: f64) f64 {
            @setFloatMode(.strict);
            const norm_sq = square(x) + square(z);
            const scaled = weight * norm_sq;
            return prior + scaled;
        }

        /// All buffers have full panel extents except the compact coefficient table.
        /// Return the byte size of the effective span, including the table when used.
        pub fn mixBufferBytes(variant: MixVariant, panel_bytes: u64, binding: u32) u64 {
            return if (variant.coefficientBinding() == binding)
                @as(u64, variant.outputs()) * variant.mixInputs() * @sizeOf(f64)
            else
                panel_bytes;
        }

        /// Raw launches supply effective device addresses, not allocation metadata.
        /// Check every span, including the coefficient table, for overlap, overflow
        /// and alignment before submission. The resource owner separately validates ownership.
        pub fn validMixLaunch(comptime variant: MixVariant, grid: [3]u32, args: anytype) bool {
            const count = comptime variant.buffers();
            const weight = if (comptime variant.operation() == .add_normsq) args[count + 2] else 0.0;
            const p = mixPlan(variant, args[count], args[count + 1], weight) catch return false;
            if (!std.mem.eql(u32, &grid, &.{ p.blocks, 1, 1 })) return false;
            var spans: [count]struct { begin: u64, end: u64 } = undefined;
            inline for (0..count) |i| {
                const begin = args[i];
                const bytes = mixBufferBytes(variant, p.bytes, i);
                if (begin == 0 or begin % @alignOf(f64) != 0 or begin > std.math.maxInt(u64) - bytes) return false;
                spans[i] = .{ .begin = begin, .end = begin + bytes };
                for (spans[0..i]) |previous| {
                    if (begin < previous.end and previous.begin < spans[i].end) return false;
                }
            }
            return true;
        }
        """,
    )


def _verify_gpu_catalog(root: Path) -> None:
    _require_device_forms(
        _reviewed_text(root, _SCALAR_PLAN_SOURCE), _SCALAR_PLAN_SOURCE,
        'const std = @import("std");',
        """
        pub fn bitsOf(x: anytype) @Int(.unsigned, @bitSizeOf(@TypeOf(x))) {
            const U = @Int(.unsigned, @bitSizeOf(@TypeOf(x)));
            const word: U = @bitCast(x);
            const integer: *const volatile U = &word;
            return integer.*;
        }
        pub inline fn isPositiveFinite(x: f64) bool {
            const raw = bitsOf(x);
            return raw != 0 and raw < @as(u64, @bitCast(std.math.inf(f64)));
        }
        """,
    )
    signature = "src/gpu/signature.zig"
    _require_device_forms(
        _reviewed_text(root, signature), signature, 'pub const gemm = @import("plan/gemm.zig");',
        'pub const csr = @import("plan/csr.zig");',
        'pub const panel = @import("plan/panel.zig");',
        """
        for (std.enums.values(panel.Operation)) |operation| {
            self.add(operation.name(), panel.threads, &.{ u64, u64, u32, u32, f64, f64 });
            if (operation.supportsFused())
                self.add(operation.fusedName(), panel.threads, &.{ u64, u64, u32, u32, f64, f64 });
        }
        self.add(panel.rademacher_name, panel.threads, &.{ u64, u64, u32, u32, u64, u64, u64, u64, u64, u64 });
        for (std.enums.values(panel.MixVariant)) |variant| {
            self.add(variant.name(), panel.threads, variant.parameters());
            if (variant.supportsFused())
                self.add(variant.fusedName(), panel.threads, variant.parameters());
        }
        """,
        """
        inline for (comptime std.enums.values(panel.Operation)) |operation| {
            if (comptime std.mem.eql(u8, name, operation.name())) return panel.validLaunch(operation, grid, args);
            if (comptime operation.supportsFused() and std.mem.eql(u8, name, operation.fusedName())) return panel.validLaunch(operation, grid, args);
        }
        if (comptime std.mem.eql(u8, name, panel.rademacher_name)) return panel.validRademacherLaunch(grid, args);
        inline for (comptime std.enums.values(panel.MixVariant)) |variant| {
            if (comptime std.mem.eql(u8, name, variant.name())) return panel.validMixLaunch(variant, grid, args);
            if (comptime variant.supportsFused() and std.mem.eql(u8, name, variant.fusedName())) return panel.validMixLaunch(variant, grid, args);
        }
        """,
        """
        if (comptime std.mem.eql(u8, name, products.contiguous)) return products.validContiguousLaunch(grid, args);
        if (comptime std.mem.eql(u8, name, products.hermitian)) return products.validHermitianLaunch(grid, args);
        if (comptime std.mem.eql(u8, name, products.partial)) return products.validPartialLaunch(grid, args);
        if (comptime std.mem.eql(u8, name, products.finish)) return products.validFinishLaunch(grid, args);
        inline for (comptime std.enums.values(csr.PanelKernel)) |kernel| {
            if (comptime std.mem.eql(u8, name, kernel.name())) return csr.validPanelLaunch(kernel, grid, args);
        }
        """,
        'pub const products = @import("plan/column_products.zig");',
        'pub const vector = @import("plan/device_vector.zig");',
        'for (std.enums.values(vector.Operation)) |operation| self.add(operation.name(), vector.threads, operation.parameters());',
        """
        inline for (comptime std.enums.values(vector.Operation)) |operation| {
            if (comptime std.mem.eql(u8, name, operation.name())) return vector.validLaunch(operation, grid, args);
        }
        """,
        """
        self.add(products.partial, products.threads, &.{ u64, u64, u64, u64, u32, u32, u32, u32, f64 });
        self.add(products.finish, products.threads, &.{ u64, u64, u32, u32 });
        self.add(products.contiguous, products.threads, &.{ u64, u64, u64, u64, u32, u32, u32, u32, f64 });
        self.add(products.hermitian, products.threads, &.{ u64, u64, u64, u64, u32, u32, u32, u32, f64 });
        """,
        """
        for (std.enums.values(csr.PanelKernel)) |k| {
            switch (k.operation().buffers()) {
                5 => self.add(k.name(), csr.threads, &.{ u64, u64, u64, u64, u64, u32, u32 }),
                6 => self.add(k.name(), csr.threads, &.{ u64, u64, u64, u64, u64, u64, u32, u32 }),
                7 => self.add(k.name(), csr.threads, &.{ u64, u64, u64, u64, u64, u64, u64, u32, u32 }),
                else => unreachable,
            }
        }
        """,
        'pub const stencil = @import("plan/periodic_stencil.zig");',
        """
        inline for (comptime std.enums.values(stencil.Block8Kernel)) |kernel| {
            if (comptime std.mem.eql(u8, name, kernel.name())) return stencil.validBlock8KernelLaunch(kernel, grid, args);
        }
        """,
        """
        for (std.enums.values(stencil.Block8Kernel)) |kernel|
            self.add(kernel.name(), stencil.block8_threads,
            &.{ u64, u64, u64, u64, u64, u64, u64, u64, u64, u64, u32, u32, u32, u32, u32, f64 });
        """,
        """
        for (std.enums.values(stencil.Kernel)) |kernel|
            self.add(kernel.name(), stencil.threads, &.{ u64, u64, u64, u64, u64, u32, u32, u32, u32, u32, f64 });
        """,
        """
        const split = gemm.Split;
        for (std.enums.values(split.Width)) |width|
            self.add(width.name(), split.threads, &.{ u64, u64, u64, u32, u32, u32, u32, u32, u32 });
        self.add(split.merge, split.merge_threads, &.{ u64, u64, u32, u32, u32, u32, f64, f64 });
        for (std.enums.values(gemm.Variant)) |variant| {
            const k = variant.kernel();
            self.append(.{
                .name = k.name,
                .threads = k.tile.threads,
                .parameters = &.{ u64, u64, u64, u32, u32, u32, u32, u32, u32, k.scalar, k.scalar },
                .optional = k.legacy != null,
            });
        }
        """,
    )
    image = "src/gpu/image.zig"
    _require_device_forms(_reviewed_text(root, image), image, *(
        f'_ = @import("{Path(source).relative_to("src/gpu").as_posix()}");'
        for source in (_GEMM_TN_SOURCE, _GEMM_NT_SOURCE, _GEMM_SPLIT_SOURCE,
                       _CSR_SOURCE, _PANEL_SOURCE, _PRODUCTS_SOURCE, _VECTOR_SOURCE, _STENCIL_SOURCE)
    ))
    _verify_csr_panel_exports(
        _reviewed_text(root, _CSR_SOURCE), _reviewed_text(root, _CSR_PLAN_SOURCE),
    )
    _verify_panel_exports(
        _reviewed_text(root, _PANEL_SOURCE), _reviewed_text(root, _PANEL_PLAN_SOURCE),
    )
    _verify_products_exports(
        _reviewed_text(root, _PRODUCTS_SOURCE), _reviewed_text(root, _PRODUCTS_PLAN_SOURCE),
    )
    vector = _reviewed_text(root, _VECTOR_SOURCE)
    _require_device_forms(
        vector, _VECTOR_SOURCE, 'const policy = @import("../plan/device_vector.zig");',
        'if (i < count) y[i] = @mulAdd(f64, -scalar.*, x[i], y[i]);',
        'if (i < count) y[i] /= scalar.*;',
    )
    _verify_device_entry(vector, _VECTOR_SOURCE, "subtractScaled",
                         "y: [*]f64, x: [*]const f64, scalar: *const f64, count: u64")
    _verify_device_entry(vector, _VECTOR_SOURCE, "divide",
                         "y: [*]f64, scalar: *const f64, count: u64")
    vector_plan = _reviewed_text(root, _VECTOR_PLAN_SOURCE)
    _require_device_forms(
        vector_plan, _VECTOR_PLAN_SOURCE, 'pub const threads = 256;',
        'subtract_scaled = 1, divide = 2,',
        '.subtract_scaled => "zynum_device_vector_subtract_scaled_f64",',
        '.divide => "zynum_device_vector_divide_f64",',
        """
        pub fn parameters(self: Operation) []const type {
            return switch (self) {
                .subtract_scaled => &.{ u64, u64, u64, u64 },
                .divide => &.{ u64, u64, u64 },
            };
        }
        """,
        """
        pub fn buffers(self: Operation) u32 {
            return switch (self) {
                .subtract_scaled => 3,
                .divide => 2,
            };
        }
        """,
    )
    stencil = _reviewed_text(root, _STENCIL_SOURCE)
    _require_device_forms(
        stencil, _STENCIL_SOURCE, 'const plan = @import("../plan/periodic_stencil.zig");',
        """
        comptime {
            for (std.enums.values(plan.Kernel)) |k| @export(&Stencil(k).entry, .{ .name = k.name() });
        }
        """,
        'fn Stencil(comptime kernel: plan.Kernel) type {',
        'fn Block8(comptime kernel: plan.Block8Kernel) type {',
        'const width = kernel.width();',
        'const pairs = kernel.lanes() / 2;',
        'const gap = width / pairs;',
        'const thread = nvvm.@"llvm.nvvm.read.ptx.sreg.ctaid.x"() * plan.block8_threads + nvvm.@"llvm.nvvm.read.ptx.sreg.tid.x"();',
        'const per_row = width / kernel.lanes();',
        # Width four has per_row == 1: one full row per active thread.
        # Spare threads of a partial CTA must return before any access.
        'const x = thread / per_row; if (x >= nx) return;',
        'const lane = 2 * (thread % per_row);',
        'const row = (y + z * ny) * nx + x; const at = row * width + lane;',
        'const base = @as(u64, indices[block]) * 8 * width + lane;',
        'const value = loadPair(amplitudes, base + j * width + p * gap);',
        'comptime { for (std.enums.values(plan.Block8Kernel)) |kernel| @export(&Block8(kernel).run, .{ .name = kernel.name() }); }',
    )
    _verify_device_entry(stencil, _STENCIL_SOURCE, "entry",
                         "input: [*]const f64, output: [*]f64, diagonal: [*]const f64, "
                         "coefficients: [*]const f64, correction: [*]const f64, nx: u32, ny: u32, "
                         "nz: u32, width: u32, order: u32, divisor: f64")
    _verify_device_entry(stencil, _STENCIL_SOURCE, "run",
                         "input: [*]align(16) const f64, output: [*]align(16) f64, "
                         "diagonal: [*]const f64, coefficients: [*]const f64, correction: [*]const f64, "
                         "offsets: [*]const u32, indices: [*]const u32, weights: [*]align(16) const f64, "
                         "amplitudes: [*]align(16) const f64, previous: [*]align(16) const f64, "
                         "nx: u32, ny: u32, nz: u32, columns: u32, entries: u32, divisor: f64")
    _require_device_forms(
        _reviewed_text(root, _STENCIL_PLAN_SOURCE), _STENCIL_PLAN_SOURCE,
        'const csr = @import("csr.zig");',
        'const scalar = @import("scalar.zig");',
        'pub const threads = 256;',
        'pub const fast_order = 6;',
        'pub const max_order = 9;',
        """
        fn product(a: usize, b: usize) Error!usize {
            return std.math.mul(usize, a, b) catch error.SizeOverflow;
        }
        """,
        """
        pub fn plan(s: Spec) Error!Launch {
            const nx, const ny, const nz = s.shape;
            if (@min(nx, ny, nz, s.width, s.order) == 0 or s.order > max_order) return error.InvalidShape;
            if (!scalar.isPositiveFinite(s.divisor)) return error.InvalidCoefficient;
            const rows = try product(try product(nx, ny), nz);
            const values = try product(rows, s.width);
            _ = try product(values, @sizeOf(f64));
            const fast = s.order == fast_order and
                @min(nx, ny, nz) >= fast_order and values <= std.math.maxInt(u32) and
                @max(ny, nz) <= std.math.maxInt(u16);
            const kernel: Kernel = switch (s.arithmetic) {
                .separate => if (fast) .separate6 else .separate,
                .fused_neighbors => if (fast) .fused_neighbors6 else .fused_neighbors,
                .fused => if (fast) .fused6 else .fused,
            };
            const blocks = 1 + (values - 1) / threads;
            return .{
                .kernel = kernel,
                .grid = if (fast)
                    .{ 1 + (nx * s.width - 1) / threads, ny, nz }
                else
                    .{ @intCast(@min(blocks, max_blocks)), 1, 1 },
                .elements = .{ values, values, rows, 3 * (s.order + 1), rows },
            };
        }
        """,
        """
        pub const Kernel = enum {
            separate, fused_neighbors, fused, separate6, fused_neighbors6, fused6,
            pub fn byLine(self: Kernel) bool {
                return switch (self) {
                    .separate6, .fused_neighbors6, .fused6 => true,
                    .separate, .fused_neighbors, .fused => false,
                };
            }
            pub fn name(self: Kernel) [:0]const u8 {
                return switch (self) {
                    inline else => |k| "zynum_stencil_f64_" ++ @tagName(k),
                };
            }
        """,
        """
        pub const block8_name = "zynum_stencil_f64_chebyshev_block8";
        pub const block8_threads = 128;
        pub const block8_width = 32;
        pub const Block8Kernel = enum {
            pair32, quad8, quad16, quad32, quad4,
            pub fn name(self: Block8Kernel) [:0]const u8 {
                return switch (self) {
                    .pair32 => block8_name,
                    .quad8 => block8_name ++ "_w8",
                    .quad16 => block8_name ++ "_w16",
                    .quad32 => block8_name ++ "_w32",
                    .quad4 => block8_name ++ "_w4",
                };
            }
            pub fn width(self: Block8Kernel) u32 {
                return switch (self) {
                    .quad4 => 4,
                    .quad8 => 8,
                    .quad16 => 16,
                    .pair32, .quad32 => block8_width,
                };
            }
            pub fn lanes(self: Block8Kernel) u32 {
                return if (self == .pair32) 2 else 4;
            }
        };
        pub const block8_alignments: [10]u32 = .{ 16, 16, 8, 8, 8, 4, 4, 16, 16, 16 };

        pub const Block8Spec = struct {
            shape: [3]u32,
            width: u32,
            order: u32,
            columns: u32,
            entries: u32,
            divisor: f64,
        };

        pub const Block8Launch = struct {
            kernel: Block8Kernel,
            grid: [3]u32,
            bytes: [10]u64,
        };

        const Block8Error = Error || error{ Unsupported, InvalidCsr };

        fn block8Layout(s: Block8Spec, kernel: Block8Kernel) Block8Error!Block8Launch {
            if (s.width != kernel.width() or s.order != fast_order) return error.Unsupported;
            if (s.columns < 8 or s.entries == 0) return error.InvalidShape;
            const base = try plan(.{
                .shape = s.shape,
                .width = s.width,
                .order = s.order,
                .divisor = s.divisor,
                .arithmetic = .fused,
            });
            if (base.kernel != .fused6) return error.Unsupported;
            const panel_bytes: u64 = @as(u64, base.elements[0]) * @sizeOf(f64);
            const rows: u64 = base.elements[2];
            return .{
                .kernel = kernel,
                .grid = .{ 1 + (s.shape[0] * s.width - 1) / (block8_threads * kernel.lanes()), s.shape[1], s.shape[2] },
                .bytes = .{
                    panel_bytes, panel_bytes, rows * 8, 3 * (fast_order + 1) * 8, rows * 8,
                    (rows + 1) * 4, @as(u64, s.entries) * 4, @as(u64, s.entries) * 8 * 8,
                    @as(u64, s.columns) * s.width * 8, panel_bytes,
                },
            };
        }

        pub fn planBlock8(s: Block8Spec, offsets: []const u32, indices: []const u32) Block8Error!Block8Launch {
            const kernel: Block8Kernel = switch (s.width) {
                4 => .quad4, 8 => .quad8, 16 => .quad16, 32 => .quad32, else => return error.Unsupported,
            };
            const layout = try block8Layout(s, kernel);
            const sparse = try (csr.PanelShape{
                .rows = @intCast(layout.bytes[2] / 8),
                .columns = s.columns,
                .entries = s.entries,
                .width = s.width,
                .group_rows = 1,
                .operation = .chebyshev,
                .block_columns = 8,
            }).plan(offsets, indices);
            std.debug.assert(sparse.kernel == .chebyshev_block8);
            return layout;
        }

        pub fn validBlock8Launch(grid: [3]u32, args: anytype) bool {
            return validBlock8KernelLaunch(.pair32, grid, args);
        }
        pub fn validBlock8KernelLaunch(kernel: Block8Kernel, grid: [3]u32, args: anytype) bool {
            const p = block8Layout(.{
                .shape = .{ args[10], args[11], args[12] },
                .width = kernel.width(),
                .order = fast_order,
                .columns = args[13],
                .entries = args[14],
                .divisor = args[15],
            }, kernel) catch return false;
            if (!std.mem.eql(u32, &grid, &p.grid)) return false;
            const output: u64 = args[1];
            inline for (0..10) |i| {
                const base: u64 = args[i];
                const bytes = p.bytes[i];
                if (base == 0 or base % block8_alignments[i] != 0 or base > std.math.maxInt(u64) - bytes) return false;
                if (i != 1 and (if (base <= output) output - base < bytes else base - output < p.bytes[1])) return false;
            }
            return true;
        }
        """,
    )


def _device_header_code(header: str) -> str:
    return re.sub(r"/\*.*?\*/|//[^\n]*", " ", header, flags=re.S)


def _planner_header_provider(header: str, source: str) -> str:
    providers = re.findall(
        r"(?m)^[ \t]*#[ \t]*include[ \t]+<([a-z][a-z0-9_]*)_device_kernel\.h>[ \t]*$",
        _device_header_code(header),
    )
    if len(providers) != 1:
        raise ObservationError(f"unknown_is_not_pass: {source}: missing or ambiguous kernel contract")
    return providers[0]


def _verify_device_header(header: str, source: str, expected: str) -> None:
    # Compare directives by line as well as declaration tokens. Moving a
    # declaration onto a directive line can otherwise hide it from C.
    code = _device_header_code(header)
    directive_lines = r"(?m)^[ \t]*#[^\n]*"
    if (re.search(r"(?:\\|\?\?/)[ \t]*\r?\n", header)
            or _device_tokens(code) != _device_tokens(expected)
            or [_device_tokens(line) for line in re.findall(directive_lines, code)]
            != [_device_tokens(line) for line in re.findall(directive_lines, expected)]):
        raise ObservationError(f"unknown_is_not_pass: {source}: changed planner header")


def _verify_planner_header(
    header: str, source: str, guard: str, provider: str, *body: str,
    system_headers: tuple[str, ...] = ("stdint.h",),
) -> None:
    expected = "\n".join((
        f"#ifndef {guard}", f"#define {guard}",
        *(f"#include <{name}>" for name in system_headers),
        f"#include <{provider}_device_kernel.h>",
        '#ifdef __cplusplus\nextern "C" {\n#endif',
        *body, "#ifdef __cplusplus\n}\n#endif\n#endif",
    ))
    _verify_device_header(header, source, expected)


def _require_planner_bindings(
    text: str, source: str, family: str, provider: str, *, plan_alias: str = "plan",
) -> None:
    code = _device_code(text)
    first_function = re.search(r"\bfn\b", code)
    preamble = text[:first_function.start()] if first_function else text
    _require_device_forms(
        preamble, source,
        'const std = @import("std");',
        'const abi = @import("abi.zig");',
        f'const {plan_alias} = @import("zynum-device-plan").{family};',
        'const c = @import("zynum-device-c");',
        f"const Desc = c.zynum_device_{family}_desc_v1;",
        f"const Status = c.zynum_device_{family}_status;",
        f"const Manifest = c.{provider}_kernel_manifest_v1;",
        f"const Invocation = c.{provider}_kernel_invocation_v1;",
    )
    imports = 4
    if family == "panel":
        # The mix planner's test independently compares manifests against
        # the complete signature catalog. Only this test-local import is allowed.
        _require_device_forms(text, source, """
            test "mix C planner emits exact manifest for every specialized variant" {
                const expect = std.testing.expect;
                const expectEqual = std.testing.expectEqual;
                const signature = @import("zynum-device-plan");
        """)
        imports += 1
    if len(re.findall(r"@import\s*\(", code)) != imports or re.search(r"@cImport\s*\(", code):
        raise ObservationError(f"unknown_is_not_pass: {source}: unreviewed planner import")


def _scan_repository_planners(root: Path) -> list[dict[str, Any]]:
    sources = {path.relative_to(root).as_posix()
               for path in (root / _DEVICE_PLANNER_DIR).rglob("*.zig")}
    unreviewed = sources.difference(_DEVICE_PLANNER_SOURCES)
    if unreviewed:
        raise ObservationError(f"unknown_is_not_pass: unreviewed planner sources {sorted(unreviewed)}")
    # A standalone source archive deliberately excludes the entire C planner.
    if ((root / "SOURCE-SHA256SUMS").is_file() and not sources
            and not any((root / header).exists() for header in _DEVICE_PLANNER_HEADERS)):
        return []

    source_root = _reviewed_text(root, _DEVICE_PLANNER_ROOT)
    if _device_tokens(source_root) != _device_tokens("""
        const std = @import("std");
        pub const panic = std.debug.no_panic;
        comptime {
            _ = @import("csr.zig");
            _ = @import("panel.zig");
            _ = @import("products.zig");
            _ = @import("vector.zig");
            _ = @import("gemm.zig");
            _ = @import("stencil.zig");
        }
    """):
        raise ObservationError(f"unknown_is_not_pass: {_DEVICE_PLANNER_ROOT}: changed planner root")
    _verify_device_header(_reviewed_text(root, _DEVICE_PLANNER_HEADER), _DEVICE_PLANNER_HEADER, """
        #ifndef ZYNUM_DEVICE_H
        #define ZYNUM_DEVICE_H
        #include "zynum_device_csr.h"
        #include "zynum_device_gemm.h"
        #include "zynum_device_panel.h"
        #include "zynum_device_products.h"
        #include "zynum_device_vector.h"
        #include "zynum_device_stencil.h"
        #endif
    """)
    gemm_header = _reviewed_text(root, _GEMM_PLANNER_HEADER)
    csr_header = _reviewed_text(root, _CSR_PLANNER_HEADER)
    panel_header = _reviewed_text(root, _PANEL_PLANNER_HEADER)
    products_header = _reviewed_text(root, _PRODUCTS_PLANNER_HEADER)
    vector_header = _reviewed_text(root, _VECTOR_PLANNER_HEADER)
    stencil_header = _reviewed_text(root, _STENCIL_PLANNER_HEADER)
    provider = _planner_header_provider(gemm_header, _GEMM_PLANNER_HEADER)
    declarations = _scan_csr_planner(_reviewed_text(root, _CSR_PLANNER_SOURCE), csr_header, provider)
    declarations.extend(
        _scan_gemm_planner(_reviewed_text(root, _GEMM_PLANNER_SOURCE), gemm_header, provider)
    )
    declarations.extend(
        _scan_panel_planner(_reviewed_text(root, _PANEL_PLANNER_SOURCE), panel_header, provider)
    )
    declarations.extend(
        _scan_products_planner(_reviewed_text(root, _PRODUCTS_PLANNER_SOURCE), products_header, provider)
    )
    declarations.extend(
        _scan_vector_planner(_reviewed_text(root, _VECTOR_PLANNER_SOURCE), vector_header, provider)
    )
    declarations.extend(
        _scan_stencil_planner(_reviewed_text(root, _STENCIL_PLANNER_SOURCE), stencil_header, provider)
    )
    _verify_planner_abi(_reviewed_text(root, _DEVICE_PLANNER_ABI), provider)
    return declarations


def _verify_planner_abi(text: str, provider: str) -> None:
    # The exported planners share this encoding and host pointer-range check.
    constants = f"{provider.upper()}_KERNEL"
    if _device_tokens(text) != _device_tokens(f"""
        const std = @import("std");
        const math = std.math;
        const c = @import("zynum-device-c");
        const Manifest = c.{provider}_kernel_manifest_v1;
        const Invocation = c.{provider}_kernel_invocation_v1;
        const Arg = c.{provider}_kernel_arg_v1;
        const no_binding = c.{constants}_NO_BINDING;

        pub const Range = struct {{
            lo: usize,
            hi: usize,
            pub fn init(address: usize, comptime T: type, count: usize) ?Range {{
                if (count == 0) return .{{ .lo = 0, .hi = 0 }};
                if (address == 0 or address % @alignOf(T) != 0) return null;
                const len = math.mul(usize, count, @sizeOf(T)) catch return null;
                const end = math.add(usize, address, len) catch return null;
                return .{{ .lo = address, .hi = end }};
            }}
            pub fn overlaps(a: Range, b: Range) bool {{
                return a.lo < b.hi and b.lo < a.hi;
            }}
        }};
        pub fn param(kind: u32, alignment: u32) c.{provider}_kernel_param_v1 {{
            return .{{ .kind = kind, .alignment = alignment }};
        }}
        pub fn value(raw: u64) Arg {{
            return .{{ .binding = no_binding, .reserved = 0, .value = raw, .bytes = 0 }};
        }}
        pub fn buffer(binding: u32, offset: u64, len: u64) Arg {{
            return .{{ .binding = binding, .reserved = 0, .value = offset, .bytes = len }};
        }}
        pub fn initManifest(descriptor: *Manifest, comptime name: []const u8,
                            threads: u32, policy: u32, count: u32) void {{
            @memset(std.mem.asBytes(descriptor), 0);
            descriptor.abi_version = c.{constants}_ABI_VERSION;
            descriptor.struct_size = @sizeOf(Manifest);
            descriptor.param_count = count;
            descriptor.policy = policy;
            descriptor.min_sm = 80;
            descriptor.block = .{{ threads, 1, 1 }};
            @memcpy(descriptor.symbol[0..name.len], name);
        }}
        pub fn initInvocation(invocation: *Invocation, grid: [3]u32) void {{
            @memset(std.mem.asBytes(invocation), 0);
            invocation.abi_version = c.{constants}_ABI_VERSION;
            invocation.struct_size = @sizeOf(Invocation);
            invocation.grid = grid;
        }}
    """):
        raise ObservationError(f"unknown_is_not_pass: {_DEVICE_PLANNER_ABI}: changed shared planner ABI")


def _scan_gemm_planner(text: str, header: str, provider: str) -> list[dict[str, Any]]:
    source = _GEMM_PLANNER_SOURCE
    constants = f"{provider.upper()}_KERNEL"
    # Audit the C boundary, including buffer modes and argument order.
    # Planner and device tests own shape selection and launch behavior.
    zig_forms = [
        *(f"const {alias} = abi.{alias};"
          for alias in ("Range", "param", "value", "buffer", "initManifest", "initInvocation")),
        f'const no_binding = c.{constants}_NO_BINDING;',
        'const SplitPlan = c.zynum_device_gemm_split_plan_v1;',
        """
        invocation.args[3..11].* = .{
            value(d.m), value(cols), value(d.k), value(d.lda), value(d.ldb), value(d.ldc), value(alpha), value(beta),
        };
        """,
        'const kernel = variant.kernel();',
        'initManifest(descriptor, kernel.name, tile.threads, d.policy, 11);',
        f'descriptor.params[0] = param(c.{constants}_READ, operand_alignment);',
        f'descriptor.params[1] = param(c.{constants}_READ, operand_alignment);',
        'descriptor.params[2] = param(output_kind, @sizeOf(T));',
        f'partials.params[2] = param(c.{constants}_OVERWRITE, 8);',
        f'merge.params[0] = param(c.{constants}_READ, 8);',
        'const Split = plan.Split;',
        'const partials = &result.partials; switch (config.width) {'
        'inline else => |width| initManifest(partials, width.name(), Split.threads, d.policy, 9), }',
        'const merge = &result.merge; initManifest(merge, Split.merge, Split.merge_threads, d.policy, 8);',
        """
        first.args[0..9].* = .{
            buffer(d.bindings[0], 0, spans.a), buffer(d.bindings[1], 0, spans.b), workspace,
            value(d.m), value(d.n), value(d.k), value(d.lda), value(d.ldb), value(config.parts),
        };
        """,
        """
        last.args[0..8].* = .{
            workspace, buffer(d.bindings[2], 0, spans.c), value(d.m), value(d.n),
            value(d.ldc), value(config.parts), value(bits(alpha)), value(bits(beta)),
        };
        """,
        """
        export fn zynum_device_gemm_nt_split_f64_v1(desc_ptr: ?*align(1) const Desc,
            alpha: f64, beta: f64, out: ?*align(1) SplitPlan) Status {
        """,
    ]
    c_forms = [
        "#define ZYNUM_DEVICE_GEMM_ABI_VERSION 1u",
        "#define ZYNUM_DEVICE_GEMM_ORDERED_FMA 1u",
        "#define ZYNUM_DEVICE_GEMM_FP64_MMA 2u",
        "#define ZYNUM_DEVICE_GEMM_FP64_SPLIT 3u",
        "typedef int32_t zynum_device_gemm_status;",
        """
        enum {
            ZYNUM_DEVICE_GEMM_OK = 0, ZYNUM_DEVICE_GEMM_INVALID_ARGUMENT = 1,
            ZYNUM_DEVICE_GEMM_UNSUPPORTED = 2, ZYNUM_DEVICE_GEMM_VIEW_INVALID = 3,
            ZYNUM_DEVICE_GEMM_INSUFFICIENT_CAPACITY = 4, ZYNUM_DEVICE_GEMM_OVERFLOW = 13
        };
        """,
        """
        typedef struct zynum_device_gemm_desc_v1 {
            uint32_t abi_version, struct_size, m, n, k, lda, ldb, ldc, policy, multiprocessors;
            uint32_t bindings[3], alignment[3];
            uint64_t c_bytes;
        } zynum_device_gemm_desc_v1;
        """,
    ]
    names = {_GEMM_SPLIT_PLANNER_SYMBOL}
    for scalar, layout in _GEMM_ORDERS:
        name = _planner_symbol(scalar, layout)
        names.add(name)
        zig_forms.append(
            f"export fn {name}(d: ?*align(1) const Desc, alpha: {scalar}, beta: {scalar}, "
            "manifest: ?*align(1) Manifest, invocations: ?[*]align(1) Invocation, "
            "capacity: u32, count: ?*align(1) u32) Status {"
            f" return build({scalar}, .{layout}, d, alpha, beta, manifest, invocations, capacity, count); }}"
        )
        c_type = "float" if scalar == "f32" else "double"
        c_forms.append(
            f"zynum_device_gemm_status {name}(const zynum_device_gemm_desc_v1 *, "
            f"{c_type} alpha, {c_type} beta, {provider}_kernel_manifest_v1 *, "
            f"{provider}_kernel_invocation_v1 *, uint32_t capacity, uint32_t *count);"
        )
    c_forms.extend((
        f"""
        typedef struct zynum_device_gemm_split_plan_v1 {{
            uint64_t workspace_bytes;
            uint32_t workspace_binding, workspace_alignment, parts, reserved;
            {provider}_kernel_manifest_v1 partials, merge;
            {provider}_kernel_invocation_v1 partials_call, merge_call;
        }} zynum_device_gemm_split_plan_v1;
        """,
        """
        zynum_device_gemm_status zynum_device_gemm_nt_split_f64_v1(
            const zynum_device_gemm_desc_v1 *, double alpha, double beta, zynum_device_gemm_split_plan_v1 *);
        """,
    ))
    _require_planner_bindings(text, source, "gemm", provider)
    _require_device_forms(text, source, *zig_forms)
    _verify_planner_header(header, _GEMM_PLANNER_HEADER, "ZYNUM_DEVICE_GEMM_H", provider, *c_forms)
    return _observe_planner_exports(text, source, names)


def _scan_stencil_planner(text: str, header: str, provider: str) -> list[dict[str, Any]]:
    source = _STENCIL_PLANNER_SOURCE
    constants = f"{provider.upper()}_KERNEL"
    _require_planner_bindings(text, source, "stencil", provider)
    _require_device_forms(
        text, source,
        f"""
        export fn {_STENCIL_PLANNER_SYMBOL}(
            desc: ?*align(1) const Desc, manifest: ?*align(1) Manifest,
            invocation: ?*align(1) Invocation,
        ) Status {{
        """,
        f"""
        const output_kind: u32 = if (bytes[1] == d.output_bytes)
            c.{constants}_OVERWRITE else c.{constants}_READ_WRITE;
        """,
        f"""
        switch (p.kernel) {{
            inline else => |k| abi.initManifest(m, k.name(), plan.threads, d.arithmetic, 11),
        }}
        abi.initInvocation(call, p.grid);
        for (0..5) |i| {{
            m.params[i] = abi.param(if (i == 1) output_kind else c.{constants}_READ, 8);
            call.args[i] = abi.buffer(d.bindings[i], d.offsets[i], bytes[i]);
        }}
        for (m.params[5..10]) |*param| param.* = abi.param(c.{constants}_U32, 4);
        m.params[10] = abi.param(c.{constants}_F64, 8);
        call.args[5..11].* = .{{
            abi.value(d.nx), abi.value(d.ny), abi.value(d.nz), abi.value(d.width),
            abi.value(d.order), abi.value(@bitCast(d.divisor)),
        }};
        """,
    )
    _require_device_forms(text, source, """
        const Block8Desc = c.zynum_device_stencil_block8_desc_v1;

        export fn zynum_device_stencil_block8_f64_v1(
            desc: ?*align(1) const Block8Desc,
            row_offsets: ?[*]align(1) const u32,
            offset_count: usize,
            indices: ?[*]align(1) const u32,
            index_count: usize,
            manifest: ?*align(1) Manifest,
            invocation: ?*align(1) Invocation,
        ) Status {
            const invalid = c.ZYNUM_DEVICE_STENCIL_INVALID_ARGUMENT;
            const ranges = [_]abi.Range{
                abi.Range.init(@intFromPtr(desc), Block8Desc, 1) orelse return invalid,
                abi.Range.init(@intFromPtr(row_offsets), u32, offset_count) orelse return invalid,
                abi.Range.init(@intFromPtr(indices), u32, index_count) orelse return invalid,
                abi.Range.init(@intFromPtr(manifest), Manifest, 1) orelse return invalid,
                abi.Range.init(@intFromPtr(invocation), Invocation, 1) orelse return invalid,
            };
            for (ranges, 0..) |range, i| {
                for (ranges[0..i]) |other| if (range.overlaps(other)) return invalid;
            }
            if (offset_count == 0 or index_count == 0) return invalid;
            const d = desc.?.*;
            if (d.abi_version != c.ZYNUM_DEVICE_STENCIL_ABI_VERSION or d.struct_size != @sizeOf(Block8Desc) or d.reserved != 0) return invalid;

            const p = plan.planBlock8(.{
                .shape = .{ d.nx, d.ny, d.nz },
                .width = d.width,
                .order = d.order,
                .columns = d.columns,
                .entries = d.entries,
                .divisor = d.divisor,
            }, @alignCast(row_offsets.?[0..offset_count]), @alignCast(indices.?[0..index_count])) catch |err| return switch (err) {
                error.SizeOverflow => c.ZYNUM_DEVICE_STENCIL_OVERFLOW,
                error.InvalidShape, error.InvalidCoefficient, error.InvalidCsr => invalid,
                error.Unsupported => c.ZYNUM_DEVICE_STENCIL_UNSUPPORTED,
            };

            const m: *Manifest = @alignCast(manifest.?);
            const call: *Invocation = @alignCast(invocation.?);
            switch (p.kernel) {
                inline else => |kernel| abi.initManifest(m, kernel.name(), plan.block8_threads, c.ZYNUM_DEVICE_STENCIL_CHEBYSHEV_BLOCK8, 16),
            }
            abi.initInvocation(call, p.grid);
            for (p.bytes, plan.block8_alignments, 0..) |bytes, alignment, i| {
                m.params[i] = abi.param(if (i == 1) c.@PROVIDER_KERNEL@_OVERWRITE else c.@PROVIDER_KERNEL@_READ, alignment);
                call.args[i] = abi.buffer(@intCast(i), 0, bytes);
            }
            for (m.params[10..15]) |*param| param.* = abi.param(c.@PROVIDER_KERNEL@_U32, 4);
            m.params[15] = abi.param(c.@PROVIDER_KERNEL@_F64, 8);
            call.args[10..16].* = .{
                abi.value(d.nx), abi.value(d.ny), abi.value(d.nz), abi.value(d.columns), abi.value(d.entries), abi.value(@bitCast(d.divisor)),
            };
            return c.ZYNUM_DEVICE_STENCIL_OK;
        }
        """.replace("@PROVIDER_KERNEL@", constants))
    _verify_planner_header(
        header, _STENCIL_PLANNER_HEADER, "ZYNUM_DEVICE_STENCIL_H", provider,
        "#define ZYNUM_DEVICE_STENCIL_ABI_VERSION 1u",
        "#define ZYNUM_DEVICE_STENCIL_SEPARATE 1u",
        "#define ZYNUM_DEVICE_STENCIL_FUSED 2u",
        "#define ZYNUM_DEVICE_STENCIL_FUSED_NEIGHBORS 3u",
        "#define ZYNUM_DEVICE_STENCIL_CHEBYSHEV_BLOCK8 4u",
        "#define ZYNUM_DEVICE_STENCIL_BLOCK8_W4_V1 1u",
        "typedef int32_t zynum_device_stencil_status;",
        """
        enum {
            ZYNUM_DEVICE_STENCIL_OK = 0, ZYNUM_DEVICE_STENCIL_INVALID_ARGUMENT = 1,
            ZYNUM_DEVICE_STENCIL_UNSUPPORTED = 2, ZYNUM_DEVICE_STENCIL_VIEW_INVALID = 3,
            ZYNUM_DEVICE_STENCIL_OVERFLOW = 13
        };
        typedef struct zynum_device_stencil_desc_v1 {
            uint32_t abi_version, struct_size, nx, ny, nz, width, order, arithmetic;
            double divisor;
            uint32_t bindings[5], reserved;
            uint64_t offsets[5], output_bytes;
        } zynum_device_stencil_desc_v1;
        """,
        f"""
        zynum_device_stencil_status {_STENCIL_PLANNER_SYMBOL}(
            const zynum_device_stencil_desc_v1 *,
            {provider}_kernel_manifest_v1 *, {provider}_kernel_invocation_v1 *);
        typedef struct zynum_device_stencil_block8_desc_v1 {{
            uint32_t abi_version, struct_size, nx, ny, nz, width, order, columns, entries, reserved;
            double divisor;
        }} zynum_device_stencil_block8_desc_v1;
        zynum_device_stencil_status {_STENCIL_BLOCK8_PLANNER_SYMBOL}(
            const zynum_device_stencil_block8_desc_v1 *,
            const uint32_t *row_offsets, size_t offset_count,
            const uint32_t *indices, size_t index_count,
            {provider}_kernel_manifest_v1 *, {provider}_kernel_invocation_v1 *);
        """,
        system_headers=("stdint.h", "stddef.h"),
    )
    return _observe_planner_exports(text, source, {_STENCIL_PLANNER_SYMBOL, _STENCIL_BLOCK8_PLANNER_SYMBOL})



def _scan_csr_planner(text: str, header: str, provider: str) -> list[dict[str, Any]]:
    source = _CSR_PLANNER_SOURCE
    constants = f"{provider.upper()}_KERNEL"
    _require_planner_bindings(text, source, "csr", provider, plan_alias="csr")
    _require_device_forms(
        text, source,
        f"""
        export fn {_CSR_PLANNER_SYMBOL}(
            desc: ?*align(1) const Desc,
            row_offsets: ?[*]align(1) const u32, offset_count: usize,
            indices: ?[*]align(1) const u32, index_count: usize,
            manifest: ?*align(1) Manifest, invocation: ?*align(1) Invocation,
        ) Status {{
        """,
        f"""
        fn bindingsValid(d: Desc, n: usize) bool {{
            var used: u32 = 0;
            for (d.bindings, 0..) |binding, i| {{
                if (i >= n) {{
                    if (binding != c.{constants}_NO_BINDING or d.offsets[i] != 0) return false;
                    continue;
                }}
                if (binding >= n or (i != 4 and binding == d.bindings[4])) return false;
                used |= @as(u32, 1) << @intCast(binding);
            }}
            return used & (used + 1) == 0;
        }}
        """,
        """
        const ranges = [_]abi.Range{
            abi.Range.init(@intFromPtr(desc), Desc, 1) orelse return invalid,
            abi.Range.init(@intFromPtr(row_offsets), u32, offset_count) orelse return invalid,
            abi.Range.init(@intFromPtr(indices), u32, index_count) orelse return invalid,
            abi.Range.init(@intFromPtr(manifest), Manifest, 1) orelse return invalid,
            abi.Range.init(@intFromPtr(invocation), Invocation, 1) orelse return invalid,
        };
        for (ranges, 0..) |a, i| {
            for (ranges[0..i]) |other| if (a.overlaps(other)) return invalid;
        }
        """,
        """
        const op: csr.PanelOperation = switch (d.operation) {
            c.ZYNUM_DEVICE_CSR_PRODUCT => .product,
            c.ZYNUM_DEVICE_CSR_SCALED => .scaled,
            c.ZYNUM_DEVICE_CSR_ADD, c.ZYNUM_DEVICE_CSR_ADD_BLOCK8 => .add,
            c.ZYNUM_DEVICE_CSR_CHEBYSHEV, c.ZYNUM_DEVICE_CSR_CHEBYSHEV_BLOCK8 => .chebyshev,
            else => return unsupported,
        };
        const n = op.buffers();
        if (!bindingsValid(d, n)) return invalid;
        const shape = csr.PanelShape{
            .rows = d.rows, .columns = d.columns, .entries = d.entries,
            .width = d.width, .group_rows = d.group_rows, .operation = op,
            .block_columns = switch (d.operation) {
                c.ZYNUM_DEVICE_CSR_ADD_BLOCK8, c.ZYNUM_DEVICE_CSR_CHEBYSHEV_BLOCK8 => 8,
                else => 1,
            },
        };
        """,
        """
        const p = shape.plan(@alignCast(row_offsets.?[0..offset_count]),
            @alignCast(indices.?[0..index_count])) catch |err| return switch (err) {
            error.InvalidCsr, error.InvalidShape => invalid, error.Unsupported => unsupported,
        };
        """,
        """
        for (d.offsets[0..n], p.bytes[0..n], 0..) |start, bytes, i| {
            const alignment = p.kernel.alignment(i);
            if (start % alignment != 0) return view;
            if (start > std.math.maxInt(u64) - bytes) return overflow;
        }
        if (d.offsets[4] + p.bytes[4] > d.output_bytes) return view;
        """,
        f"""
        switch (p.kernel) {{
            inline else => |k| abi.initManifest(m, k.name(), csr.threads, d.operation, @intCast(n + 2)),
        }}
        abi.initInvocation(call, .{{ p.blocks, 1, 1 }});
        const grant: u32 = if (p.bytes[4] == d.output_bytes)
            c.{constants}_OVERWRITE else c.{constants}_READ_WRITE;
        for (0..n) |i| {{
            m.params[i] = abi.param(if (i == 4) grant else c.{constants}_READ, p.kernel.alignment(i));
            call.args[i] = abi.buffer(d.bindings[i], d.offsets[i], p.bytes[i]);
        }}
        m.params[n] = abi.param(c.{constants}_U32, 4);
        m.params[n + 1] = m.params[n];
        call.args[n] = abi.value(d.rows);
        call.args[n + 1] = abi.value(d.width);
        """,
    )
    _verify_planner_header(
        header, _CSR_PLANNER_HEADER, "ZYNUM_DEVICE_CSR_H", provider,
        "#define ZYNUM_DEVICE_CSR_ABI_VERSION 1u",
        "#define ZYNUM_DEVICE_CSR_PRODUCT 1u",
        "#define ZYNUM_DEVICE_CSR_SCALED 2u",
        "#define ZYNUM_DEVICE_CSR_ADD 3u",
        "#define ZYNUM_DEVICE_CSR_CHEBYSHEV 4u",
        "#define ZYNUM_DEVICE_CSR_ADD_BLOCK8 5u",
        "#define ZYNUM_DEVICE_CSR_CHEBYSHEV_BLOCK8 6u",
        "typedef int32_t zynum_device_csr_status;",
        """
        enum {
            ZYNUM_DEVICE_CSR_OK = 0, ZYNUM_DEVICE_CSR_INVALID_ARGUMENT = 1,
            ZYNUM_DEVICE_CSR_UNSUPPORTED = 2, ZYNUM_DEVICE_CSR_VIEW_INVALID = 3,
            ZYNUM_DEVICE_CSR_OVERFLOW = 13
        };
        typedef struct zynum_device_csr_desc_v1 {
            uint32_t abi_version, struct_size, rows, columns, entries, width, group_rows, operation;
            uint32_t bindings[7], reserved;
            uint64_t offsets[7], output_bytes;
        } zynum_device_csr_desc_v1;
        """,
        f"""
        zynum_device_csr_status {_CSR_PLANNER_SYMBOL}(
            const zynum_device_csr_desc_v1 *,
            const uint32_t *row_offsets, size_t offset_count,
            const uint32_t *indices, size_t index_count,
            {provider}_kernel_manifest_v1 *, {provider}_kernel_invocation_v1 *);
        """,
        system_headers=("stddef.h", "stdint.h"),
    )
    return _observe_planner_exports(text, source, {_CSR_PLANNER_SYMBOL})



def _scan_vector_planner(text: str, header: str, provider: str) -> list[dict[str, Any]]:
    source = _VECTOR_PLANNER_SOURCE
    _require_planner_bindings(text, source, "vector", provider, plan_alias="vector")
    _require_device_forms(
        text, source,
        f"""
        export fn {_VECTOR_PLANNER_SYMBOL}(
            desc: ?*align(1) const Desc, manifest: ?*align(1) Manifest,
            invocation: ?*align(1) Invocation,
        ) Status {{
        """,
        "const a = abi.Range.init(@intFromPtr(desc), Desc, 1) orelse return invalid;",
        "const b = abi.Range.init(@intFromPtr(manifest), Manifest, 1) orelse return invalid;",
        "const v = abi.Range.init(@intFromPtr(invocation), Invocation, 1) orelse return invalid;",
        "if (a.overlaps(b) or a.overlaps(v) or b.overlaps(v)) return invalid;",
        "const p = vector.plan(d.count) catch |err| return switch (err) {",
        "abi.initManifest(m, operation.name(), vector.threads, @backingInt(operation), n + 1);",
        "abi.initInvocation(call, .{ p.blocks, 1, 1 });",
        f"""
        for (0..n) |i| {{
            m.params[i] = abi.param(if (i == 0) c.{provider.upper()}_KERNEL_READ_WRITE else c.{provider.upper()}_KERNEL_READ, 8);
            call.args[i] = abi.buffer(@intCast(i), 0, if (i == n - 1) @sizeOf(f64) else p.bytes);
        }}
        """,
        f"m.params[n] = abi.param(c.{provider.upper()}_KERNEL_U64, 8);",
        "call.args[n] = abi.value(d.count);",
    )
    _verify_planner_header(
        header, _VECTOR_PLANNER_HEADER, "ZYNUM_DEVICE_VECTOR_H", provider,
        "#define ZYNUM_DEVICE_VECTOR_ABI_VERSION 1u",
        "#define ZYNUM_DEVICE_VECTOR_SUBTRACT_SCALED 1u",
        "#define ZYNUM_DEVICE_VECTOR_DIVIDE 2u",
        "typedef int32_t zynum_device_vector_status;",
        """
        enum {
            ZYNUM_DEVICE_VECTOR_OK = 0,
            ZYNUM_DEVICE_VECTOR_INVALID_ARGUMENT = 1,
            ZYNUM_DEVICE_VECTOR_UNSUPPORTED = 2,
            ZYNUM_DEVICE_VECTOR_OVERFLOW = 13
        };
        typedef struct zynum_device_vector_desc_v1 {
            uint32_t abi_version, struct_size, operation, reserved;
            uint64_t count;
        } zynum_device_vector_desc_v1;
        """,
        f"""
        zynum_device_vector_status {_VECTOR_PLANNER_SYMBOL}(
            const zynum_device_vector_desc_v1 *,
            {provider}_kernel_manifest_v1 *, {provider}_kernel_invocation_v1 *);
        """,
    )
    return _observe_planner_exports(text, source, {_VECTOR_PLANNER_SYMBOL})


def _scan_products_planner(text: str, header: str, provider: str) -> list[dict[str, Any]]:
    source = _PRODUCTS_PLANNER_SOURCE
    constants = f"{provider.upper()}_KERNEL"
    _require_planner_bindings(text, source, "products", provider, plan_alias="products")
    _require_device_forms(
        text, source,
        f"""
        export fn {_PRODUCTS_PLANNER_SYMBOL}(
            desc: ?*align(1) const Desc, manifests: ?[*]align(1) Manifest,
            calls: ?[*]align(1) Invocation,
        ) Status {{
        """,
        """
        fn bindingsValid(d: Desc) bool {
            if ((d.fields == c.ZYNUM_DEVICE_PRODUCTS_DIRECT or d.fields == c.ZYNUM_DEVICE_PRODUCTS_PAIRED) and d.bindings[2] != d.bindings[0]) return false;
            var used: u32 = 0;
            for (d.bindings, 0..) |binding, i| {
                if (binding >= d.bindings.len) return false;
                if (i < 4 and binding == d.bindings[4]) return false;
                if (i < 3 and binding == d.bindings[3]) return false;
                used |= @as(u32, 1) << @intCast(binding);
            }
            return used & (used + 1) == 0;
        }
        """,
        """
        const a = abi.Range.init(@intFromPtr(desc), Desc, 1) orelse return invalid;
        const b = abi.Range.init(@intFromPtr(manifests), Manifest, 2) orelse return invalid;
        const v = abi.Range.init(@intFromPtr(calls), Invocation, 2) orelse return invalid;
        if (a.overlaps(b) or a.overlaps(v) or b.overlaps(v)) return invalid;
        const d = desc.?.*;
        if (d.abi_version != c.ZYNUM_DEVICE_PRODUCTS_ABI_VERSION or d.struct_size != @sizeOf(Desc) or
            d.reserved != 0 or d.reserved_tail != 0 or !bindingsValid(d)) return invalid;
        const planned = switch (d.policy) {
            c.ZYNUM_DEVICE_PRODUCTS_STRIPED => products.plan(d.rows, d.width, d.fields, d.parts, d.weight),
            c.ZYNUM_DEVICE_PRODUCTS_CONTIGUOUS => products.planContiguous(d.rows, d.width, d.fields, d.parts, d.weight),
            c.ZYNUM_DEVICE_PRODUCTS_HERMITIAN_STRIPED => products.planHermitian(d.rows, d.width, d.fields, d.parts, d.weight),
            else => return unsupported,
        };
        const plan = planned catch |err| return switch (err) {
            error.InvalidShape => invalid, error.Unsupported => unsupported,
        };
        if (d.output_offset % 8 != 0) return view;
        if (d.output_offset > std.math.maxInt(u64) - plan.output_bytes) return overflow;
        if (d.output_offset + plan.output_bytes > d.output_bytes) return view;
        """,
        f"""
        const grant: u32 = if (plan.output_bytes == d.output_bytes)
            c.{constants}_OVERWRITE else c.{constants}_READ_WRITE;
        const m: [*]Manifest = @alignCast(manifests.?);
        const call: [*]Invocation = @alignCast(calls.?);
        switch (d.policy) {{
            c.ZYNUM_DEVICE_PRODUCTS_STRIPED => abi.initManifest(&m[0], products.partial, products.threads, d.policy, 9),
            c.ZYNUM_DEVICE_PRODUCTS_CONTIGUOUS => abi.initManifest(&m[0], products.contiguous, products.threads, d.policy, 9),
            c.ZYNUM_DEVICE_PRODUCTS_HERMITIAN_STRIPED => abi.initManifest(&m[0], products.hermitian, products.threads, d.policy, 9),
            else => unreachable,
        }}
        abi.initInvocation(&call[0], .{{ plan.partial_blocks, 1, 1 }});
        for (0..3) |i| {{
            m[0].params[i] = abi.param(c.{constants}_READ, 8);
            call[0].args[i] = abi.buffer(d.bindings[i], 0, plan.panel_bytes);
        }}
        m[0].params[3] = abi.param(c.{constants}_OVERWRITE, 8);
        call[0].args[3] = abi.buffer(d.bindings[3], 0, plan.scratch_bytes);
        for ([_]u32{{ d.rows, d.width, d.fields, d.parts }}, 4..) |value, i| {{
            m[0].params[i] = abi.param(c.{constants}_U32, 4);
            call[0].args[i] = abi.value(value);
        }}
        m[0].params[8] = abi.param(c.{constants}_F64, 8);
        call[0].args[8] = abi.value(@bitCast(d.weight));
        abi.initManifest(&m[1], products.finish, products.threads, d.policy, 4);
        abi.initInvocation(&call[1], .{{ plan.result_blocks, 1, 1 }});
        m[1].params[0] = abi.param(c.{constants}_READ, 8);
        m[1].params[1] = abi.param(grant, 8);
        m[1].params[2] = abi.param(c.{constants}_U32, 4);
        m[1].params[3] = m[1].params[2];
        call[1].args[0] = call[0].args[3];
        call[1].args[1] = abi.buffer(d.bindings[4], d.output_offset, plan.output_bytes);
        call[1].args[2] = abi.value(d.width);
        call[1].args[3] = abi.value(d.parts);
        return c.ZYNUM_DEVICE_PRODUCTS_OK;
        """,
    )
    _verify_planner_header(
        header, _PRODUCTS_PLANNER_HEADER, "ZYNUM_DEVICE_PRODUCTS_H", provider,
        "#define ZYNUM_DEVICE_PRODUCTS_ABI_VERSION 1u",
        "#define ZYNUM_DEVICE_PRODUCTS_DIRECT 1u",
        "#define ZYNUM_DEVICE_PRODUCTS_PAIRED 2u",
        "#define ZYNUM_DEVICE_PRODUCTS_TRIPLE 3u",
        "#define ZYNUM_DEVICE_PRODUCTS_STRIPED 1u",
        "#define ZYNUM_DEVICE_PRODUCTS_CONTIGUOUS 2u",
        "#define ZYNUM_DEVICE_PRODUCTS_HERMITIAN_STRIPED 3u",
        "typedef int32_t zynum_device_products_status;",
        """
        enum {
            ZYNUM_DEVICE_PRODUCTS_OK = 0, ZYNUM_DEVICE_PRODUCTS_INVALID_ARGUMENT = 1,
            ZYNUM_DEVICE_PRODUCTS_UNSUPPORTED = 2, ZYNUM_DEVICE_PRODUCTS_VIEW_INVALID = 3,
            ZYNUM_DEVICE_PRODUCTS_OVERFLOW = 13
        };
        typedef struct zynum_device_products_desc_v1 {
            uint32_t abi_version, struct_size, rows, width, fields, parts, policy, reserved;
            uint32_t bindings[5], reserved_tail;
            double weight;
            uint64_t output_offset, output_bytes;
        } zynum_device_products_desc_v1;
        """,
        f"""
        zynum_device_products_status {_PRODUCTS_PLANNER_SYMBOL}(
            const zynum_device_products_desc_v1 *,
            {provider}_kernel_manifest_v1 *, {provider}_kernel_invocation_v1 *);
        """,
    )
    return _observe_planner_exports(text, source, {_PRODUCTS_PLANNER_SYMBOL})


def _scan_panel_planner(text: str, header: str, provider: str) -> list[dict[str, Any]]:
    source = _PANEL_PLANNER_SOURCE
    constants = f"{provider.upper()}_KERNEL"
    _require_planner_bindings(text, source, "panel", provider, plan_alias="panel")
    _require_device_forms(
        text, source,
        "const invalid = c.ZYNUM_DEVICE_PANEL_INVALID_ARGUMENT;",
        "const unsupported = c.ZYNUM_DEVICE_PANEL_UNSUPPORTED;",
        "const view = c.ZYNUM_DEVICE_PANEL_VIEW_INVALID;",
        "const overflow = c.ZYNUM_DEVICE_PANEL_OVERFLOW;",
        """
        export fn zynum_device_panel_f64_v1(
            desc: ?*align(1) const Desc,
            manifest: ?*align(1) Manifest,
            invocation: ?*align(1) Invocation,
        ) Status {
            const ranges = [_]abi.Range{
                abi.Range.init(@intFromPtr(desc), Desc, 1) orelse return invalid,
                abi.Range.init(@intFromPtr(manifest), Manifest, 1) orelse return invalid,
                abi.Range.init(@intFromPtr(invocation), Invocation, 1) orelse return invalid,
            };
            for (ranges, 0..) |a, i| {
                for (ranges[0..i]) |other| if (a.overlaps(other)) return invalid;
            }
            const d = desc.?.*;
            if (d.abi_version != c.ZYNUM_DEVICE_PANEL_ABI_VERSION or d.struct_size != @sizeOf(Desc)) return invalid;
            if (d.bindings[0] > 1 or d.bindings[1] > 1 or d.bindings[0] == d.bindings[1]) return invalid;
            if (d.policy != c.ZYNUM_DEVICE_PANEL_SEPARATE and d.policy != c.ZYNUM_DEVICE_PANEL_FUSED) return unsupported;
            const fused = d.policy == c.ZYNUM_DEVICE_PANEL_FUSED;
            const operation: panel.Operation = switch (d.operation) {
                c.ZYNUM_DEVICE_PANEL_SCALE => .scale,
                c.ZYNUM_DEVICE_PANEL_AXPY => .axpy,
                c.ZYNUM_DEVICE_PANEL_SWAP_AXPY => .swap_axpy,
                else => return unsupported,
            };
            if (fused and !operation.supportsFused()) return unsupported;
            if (operation == .swap_axpy and d.width % 2 != 0) return invalid;
            const p = panel.plan(d.rows, d.width, d.even, d.odd) catch |err| return switch (err) {
                error.InvalidShape => invalid,
                error.Unsupported => unsupported,
                error.SizeOverflow => overflow,
            };
            for (d.offsets) |offset| {
                if (offset % 8 != 0) return view;
                if (offset > std.math.maxInt(u64) - p.bytes) return overflow;
            }
            if (d.offsets[1] + p.bytes > d.output_bytes) return view;
            if (operation == .scale and (d.offsets[1] != 0 or p.bytes != d.output_bytes)) return view;

            const m: *Manifest = @alignCast(manifest.?);
            const call: *Invocation = @alignCast(invocation.?);
            switch (operation) {
                inline else => |op| {
                    if (fused) abi.initManifest(m, op.fusedName(), panel.threads, d.policy, 6) else abi.initManifest(m, op.name(), panel.threads, d.policy, 6);
                },
            }
            abi.initInvocation(call, .{ p.blocks, 1, 1 });
            m.params[0] = abi.param(c.@PROVIDER_KERNEL@_READ, 8);
            m.params[1] = abi.param(if (operation == .scale) c.@PROVIDER_KERNEL@_OVERWRITE else c.@PROVIDER_KERNEL@_READ_WRITE, 8);
            for (0..2) |i| call.args[i] = abi.buffer(d.bindings[i], d.offsets[i], p.bytes);
            m.params[2] = abi.param(c.@PROVIDER_KERNEL@_U32, 4);
            m.params[3] = m.params[2];
            call.args[2] = abi.value(d.rows);
            call.args[3] = abi.value(d.width);
            m.params[4] = abi.param(c.@PROVIDER_KERNEL@_F64, 8);
            m.params[5] = m.params[4];
            call.args[4] = abi.value(@bitCast(d.even));
            call.args[5] = abi.value(@bitCast(d.odd));
            return c.ZYNUM_DEVICE_PANEL_OK;
        }
        """.replace("@PROVIDER_KERNEL@", constants),
    )
    _require_device_forms(
        text, source,
        """
        const MixDesc = c.zynum_device_mix_desc_v1;

        export fn zynum_device_mix_f64_v1(
            desc: ?*align(1) const MixDesc,
            manifest: ?*align(1) Manifest,
            invocation: ?*align(1) Invocation,
        ) Status {
            const ranges = [_]abi.Range{
                abi.Range.init(@intFromPtr(desc), MixDesc, 1) orelse return invalid,
                abi.Range.init(@intFromPtr(manifest), Manifest, 1) orelse return invalid,
                abi.Range.init(@intFromPtr(invocation), Invocation, 1) orelse return invalid,
            };
            for (ranges, 0..) |a, i| {
                for (ranges[0..i]) |other| if (a.overlaps(other)) return invalid;
            }
            const d = desc.?.*;
            if (d.abi_version != c.ZYNUM_DEVICE_MIX_ABI_VERSION or d.struct_size != @sizeOf(MixDesc) or d.reserved != 0) return invalid;
            if (d.policy != c.ZYNUM_DEVICE_PANEL_SEPARATE and d.policy != c.ZYNUM_DEVICE_PANEL_FUSED) return unsupported;
            const fused = d.policy == c.ZYNUM_DEVICE_PANEL_FUSED;
            const operation: panel.MixOperation = switch (d.operation) {
                c.ZYNUM_DEVICE_MIX_ASSIGN => .assign,
                c.ZYNUM_DEVICE_MIX_ADD => .add,
                c.ZYNUM_DEVICE_MIX_SQUARE => .square,
                c.ZYNUM_DEVICE_MIX_ADD_NORMSQ => .add_normsq,
                c.ZYNUM_DEVICE_MIX_ASSIGN4 => .assign4,
                c.ZYNUM_DEVICE_MIX_ADD4 => .add4,
                else => return unsupported,
            };
            const variant = panel.mixVariant(operation, d.outputs) orelse return invalid;
            if (fused and !variant.supportsFused()) return unsupported;
            const p = panel.mixPlan(variant, d.rows, d.width, d.weight) catch |err| return switch (err) {
                error.InvalidShape => invalid,
                error.Unsupported => unsupported,
                error.SizeOverflow => overflow,
            };
            const reads = variant.readBuffers();
            const buffers = variant.buffers();
            if (variant.coefficientBinding()) |binding| {
                if (d.coefficient_offset % @sizeOf(f64) != 0) return view;
                const bytes = panel.mixBufferBytes(variant, p.bytes, binding);
                if (d.coefficient_offset > std.math.maxInt(u64) - bytes) return overflow;
            } else if (d.coefficient_offset != 0) {
                return invalid;
            }

            const m: *Manifest = @alignCast(manifest.?);
            const call: *Invocation = @alignCast(invocation.?);
            switch (variant) {
                inline else => |v| {
                    if (fused) abi.initManifest(m, v.fusedName(), panel.threads, d.policy, @intCast(v.parameters().len)) else abi.initManifest(m, v.name(), panel.threads, d.policy, @intCast(v.parameters().len));
                },
            }
            abi.initInvocation(call, .{ p.blocks, 1, 1 });
            const output_mode = if (variant.overwrites())
                c.@PROVIDER_KERNEL@_OVERWRITE
            else
                c.@PROVIDER_KERNEL@_READ_WRITE;
            for (0..buffers) |i| {
                m.params[i] = abi.param(if (i < reads) c.@PROVIDER_KERNEL@_READ else output_mode, @alignOf(f64));
                const offset = if (variant.coefficientBinding() == @as(u32, @intCast(i))) d.coefficient_offset else 0;
                call.args[i] = abi.buffer(@intCast(i), offset, panel.mixBufferBytes(variant, p.bytes, @intCast(i)));
            }
            m.params[buffers] = abi.param(c.@PROVIDER_KERNEL@_U32, 4);
            m.params[buffers + 1] = m.params[buffers];
            call.args[buffers] = abi.value(d.rows);
            call.args[buffers + 1] = abi.value(d.width);
            if (operation == .add_normsq) {
                m.params[buffers + 2] = abi.param(c.@PROVIDER_KERNEL@_F64, 8);
                call.args[buffers + 2] = abi.value(@bitCast(d.weight));
            }
            return c.ZYNUM_DEVICE_PANEL_OK;
        }
        """.replace("@PROVIDER_KERNEL@", constants),
    )
    _require_device_forms(text, source, """
const RademacherDesc = c.zynum_device_rademacher_desc_v1;

export fn zynum_device_rademacher_f64_v1(
    desc: ?*align(1) const RademacherDesc,
    manifest: ?*align(1) Manifest,
    invocation: ?*align(1) Invocation,
) Status {
    const ranges = [_]abi.Range{
        abi.Range.init(@intFromPtr(desc), RademacherDesc, 1) orelse return invalid,
        abi.Range.init(@intFromPtr(manifest), Manifest, 1) orelse return invalid,
        abi.Range.init(@intFromPtr(invocation), Invocation, 1) orelse return invalid,
    };
    for (ranges, 0..) |a, i| {
        for (ranges[0..i]) |other| if (a.overlaps(other)) return invalid;
    }
    const d = desc.?.*;
    if (d.abi_version != c.ZYNUM_DEVICE_RADEMACHER_ABI_VERSION or d.struct_size != @sizeOf(RademacherDesc)) return invalid;
    const p = panel.rademacherPlan(d.rows, d.width, d.first_index, d.magnitude) catch |err| return switch (err) {
        error.InvalidShape => invalid,
        error.Unsupported => unsupported,
        error.SizeOverflow => overflow,
    };
    const m: *Manifest = @alignCast(manifest.?);
    const call: *Invocation = @alignCast(invocation.?);
    abi.initManifest(m, panel.rademacher_name, panel.threads, c.ZYNUM_DEVICE_RADEMACHER_ABI_VERSION, 10);
    abi.initInvocation(call, .{ p.blocks, 1, 1 });
    m.params[0] = abi.param(c.@PROVIDER_KERNEL@_OVERWRITE, 8);
    m.params[1] = abi.param(c.@PROVIDER_KERNEL@_READ, 8);
    call.args[0] = abi.buffer(0, 0, p.bytes);
    call.args[1] = abi.buffer(1, 0, @as(u64, d.width) * @sizeOf(u64));
    m.params[2] = abi.param(c.@PROVIDER_KERNEL@_U32, 4);
    m.params[3] = m.params[2];
    call.args[2] = abi.value(d.rows);
    call.args[3] = abi.value(d.width);
    m.params[4] = abi.param(c.@PROVIDER_KERNEL@_U64, 8);
    call.args[4] = abi.value(d.first_index);
    for (0..4) |i| {
        m.params[5 + i] = m.params[4];
        call.args[5 + i] = abi.value(d.round_xor[i]);
    }
    m.params[9] = m.params[4];
    call.args[9] = abi.value(@bitCast(d.magnitude));
    return c.ZYNUM_DEVICE_PANEL_OK;
}
    """.replace("@PROVIDER_KERNEL@", constants))
    _verify_planner_header(
        header, _PANEL_PLANNER_HEADER, "ZYNUM_DEVICE_PANEL_H", provider,
        "#define ZYNUM_DEVICE_PANEL_ABI_VERSION 1u",
        "#define ZYNUM_DEVICE_PANEL_SCALE 1u",
        "#define ZYNUM_DEVICE_PANEL_AXPY 2u",
        "#define ZYNUM_DEVICE_PANEL_SWAP_AXPY 3u",
        "#define ZYNUM_DEVICE_PANEL_SEPARATE 1u",
        "#define ZYNUM_DEVICE_PANEL_FUSED 2u",
        "typedef int32_t zynum_device_panel_status;",
        """
        enum {
            ZYNUM_DEVICE_PANEL_OK = 0, ZYNUM_DEVICE_PANEL_INVALID_ARGUMENT = 1,
            ZYNUM_DEVICE_PANEL_UNSUPPORTED = 2, ZYNUM_DEVICE_PANEL_VIEW_INVALID = 3,
            ZYNUM_DEVICE_PANEL_OVERFLOW = 13
        };
        typedef struct zynum_device_panel_desc_v1 {
            uint32_t abi_version, struct_size, rows, width, operation, policy, bindings[2];
            double even, odd;
            uint64_t offsets[2], output_bytes;
        } zynum_device_panel_desc_v1;
        """,
        f"""
        zynum_device_panel_status {_PANEL_PLANNER_SYMBOL}(
            const zynum_device_panel_desc_v1 *,
            {provider}_kernel_manifest_v1 *, {provider}_kernel_invocation_v1 *);
        """,
        """
        #define ZYNUM_DEVICE_RADEMACHER_ABI_VERSION 1u
        typedef struct zynum_device_rademacher_desc_v1 {
            uint32_t abi_version, struct_size, rows, width;
            uint64_t first_index, round_xor[4];
            double magnitude;
        } zynum_device_rademacher_desc_v1;
        """,
        f"""
        zynum_device_panel_status {_RADEMACHER_PLANNER_SYMBOL}(
            const zynum_device_rademacher_desc_v1 *,
            {provider}_kernel_manifest_v1 *, {provider}_kernel_invocation_v1 *);
        """,
        """
        #define ZYNUM_DEVICE_MIX_ABI_VERSION 1u
        #define ZYNUM_DEVICE_MIX_ASSIGN 1u
        #define ZYNUM_DEVICE_MIX_ADD 2u
        #define ZYNUM_DEVICE_MIX_SQUARE 3u
        #define ZYNUM_DEVICE_MIX_ADD_NORMSQ 4u
        #define ZYNUM_DEVICE_MIX_ASSIGN4 5u
        #define ZYNUM_DEVICE_MIX_ADD4 6u
        typedef struct zynum_device_mix_desc_v1 {
            uint32_t abi_version, struct_size, rows, width, operation, outputs, policy, reserved;
            uint64_t coefficient_offset;
            double weight;
        } zynum_device_mix_desc_v1;
        """,
        f"""
        zynum_device_panel_status {_MIX_PLANNER_SYMBOL}(
            const zynum_device_mix_desc_v1 *,
            {provider}_kernel_manifest_v1 *, {provider}_kernel_invocation_v1 *);
        """,
    )
    return _observe_planner_exports(text, source, {_PANEL_PLANNER_SYMBOL, _RADEMACHER_PLANNER_SYMBOL, _MIX_PLANNER_SYMBOL})


def _observe_planner_exports(text: str, source: str, names: set[str]) -> list[dict[str, Any]]:
    declarations = []
    code = _device_code(text)
    for match in re.finditer(_PLAIN_OR_INDIRECT_EXPORT, code):
        exported = re.match(r"export\s+fn\s+(\w+)\s*\(", code[match.start():])
        if exported is None or exported.group(1) not in names:
            raise ObservationError(f"unknown_is_not_pass: {source}: unreviewed or duplicate planner export")
        name = exported.group(1)
        names.remove(name)
        declarations.append({
            "source_path": source, "line": _line_number(text, match.start()),
            "source_target": name, "exported_name": name, "callconv": "c",
            "visibility": "default", "declaration_kind": "export_fn",
            "category": "separate_device_interface",
            "reason": "host planner declared in source; exports were not observed in a compiled archive",
        })
    if names:
        raise ObservationError(f"unknown_is_not_pass: {source}: missing planner exports {sorted(names)}")
    return declarations


def scan_device_exports(
    text: str, source_path: str, *, gemm_plan: Optional[str] = None, split_plan: Optional[str] = None,
) -> list[dict[str, Any]]:
    # Preserve source offsets while skipping comments and strings.
    code = _device_code(text)
    if source_path in _GEMM_EXPORT_FORMS:
        _verify_gemm_exports(text, code, source_path, gemm_plan)
    if source_path == _GEMM_SPLIT_SOURCE:
        _verify_split_exports(text, split_plan)
    expected = set(DEVICE_EXPORT_SITES.get(source_path, ()))
    plain_expected = set(DEVICE_PLAIN_EXPORTS.get(source_path, ()))
    declarations = []
    for match in re.finditer(r"@export\s*\(", code):
        end = _balanced(code, match.end() - 1)
        expression = " ".join(text[match.end() : end].split())
        decoded = re.fullmatch(r"(.+?), \.\{ \.name = (.+?),? \}", expression)
        key = decoded.groups() if decoded else None
        entry = {
            "source_path": source_path,
            "line": _line_number(text, match.start()),
            "source_target": "not_observed",
            "exported_name": "not_observed",
            "callconv": "not_observed",
            "visibility": "not_observed",
            "declaration_kind": "at_export",
        }
        if key is None or key not in expected:
            entry.update(category="unclassified", reason="unreviewed or duplicate device export expression")
        else:
            expected.remove(key)
            target, name_expression = key
            literal = re.fullmatch(r'"([A-Za-z_][A-Za-z0-9_]*)"', name_expression)
            entry.update(
                category="separate_device_interface",
                source_target=target[1:],
                visibility="default",
                reason="device entry points are declared in source and were not observed in a compiled image",
            )
            if literal:
                entry["exported_name"] = literal.group(1)
            else:
                entry["name_expression"] = name_expression
        declarations.append(entry)

    for match in re.finditer(_PLAIN_EXPORT, code):
        named = re.match(r"export\s+fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", code[match.start():])
        if named:
            end = _balanced(code, match.start() + named.end() - 1)
            convention = re.match(r"\s*callconv\s*\(\s*\.nvptx_kernel\s*\)", code[end + 1 :])
            if named.group(1) in plain_expected and convention:
                plain_expected.remove(named.group(1))
                continue
        raise ObservationError(
            f"unknown_is_not_pass: unreviewed or duplicate plain device export at "
            f"{source_path}:{_line_number(text, match.start())}"
        )

    if expected or plain_expected:
        raise ObservationError(f"unknown_is_not_pass: missing reviewed device exports in {source_path}")
    return declarations


def scan_zig_exports(source_root: Path, repository_root: Path) -> list[dict[str, Any]]:
    declarations: list[dict[str, Any]] = []
    for path in sorted(source_root.rglob("*.zig")):
        text = path.read_text(encoding="utf-8")
        display = path.relative_to(repository_root).as_posix()
        if display.startswith("src/gpu/"):
            gemm_plan = None
            if display in _GEMM_EXPORT_FORMS:
                plan_path = repository_root / _GEMM_PLAN_SOURCE
                if not plan_path.is_file():
                    raise ObservationError("unknown_is_not_pass: missing reviewed GEMM export plan")
                gemm_plan = plan_path.read_text(encoding="utf-8")
            split_plan = (_reviewed_text(repository_root, _GEMM_SPLIT_PLAN_SOURCE)
                          if display == _GEMM_SPLIT_SOURCE else None)
            declarations.extend(scan_device_exports(text, display, gemm_plan=gemm_plan, split_plan=split_plan))
            continue
        occupied: list[tuple[int, int]] = []
        for match in re.finditer(
            r"\bpub\s+export\s+fn\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", text
        ):
            close = _balanced(text, text.find("(", match.start()))
            body = text[
                match.start() : text.find("{", close)
                if "{" in text[close:]
                else close + 1
            ]
            callconv_match = re.search(r"callconv\s*\(\s*\.([A-Za-z0-9_]+)\s*\)", body)
            name = match.group(1)
            entry = {
                "source_path": display,
                "line": _line_number(text, match.start()),
                "source_target": name,
                "exported_name": name,
                "callconv": callconv_match.group(1)
                if callconv_match
                else "unspecified",
                "visibility": "default",
                "declaration_kind": "pub_export_fn",
            }
            entry["category"] = classify_symbol(name, display, "default")
            declarations.append(entry)
            occupied.append((match.start(), close))
        for match in re.finditer(r"@export\s*\(", text):
            if any(start <= match.start() <= end for start, end in occupied):
                continue
            open_offset = text.find("(", match.start())
            close = _balanced(text, open_offset)
            expression = text[open_offset + 1 : close]
            target_match = re.search(r"&\s*([A-Za-z_][A-Za-z0-9_]*)", expression)
            name_match = re.search(r'\.name\s*=\s*"([^"]+)"(?=\s*[,}])', expression)
            visibility_match = re.search(
                r"\.visibility\s*=\s*\.([A-Za-z0-9_]+)", expression
            )
            # Report a generated name as an expression. A literal prefix is
            # not a symbol, even when it appears in a hidden export.
            dynamic_hidden_name = None
            if target_match and not name_match:
                prefix = {
                    "execute": "zynum_internal_panels_",
                    "ordered": "zynum_internal_ordered_f64_",
                    "certify": "zynum_internal_certify_f64_",
                    "solveQl": "zynum_internal_ql_f64_",
                }.get(target_match.group(1))
                allowed = r"options\.kernel_entry"
                if display == "src/panel_object_root.zig" and prefix:
                    allowed = rf'"{prefix}"\s*\+\+\s*tier'
                generated = re.fullmatch(
                    r"\s*&\s*[A-Za-z_][A-Za-z0-9_]*\s*,\s*\.\{\s*"
                    rf"\.name\s*=\s*({allowed})\s*,\s*"
                    r"\.visibility\s*=\s*\.hidden\s*,?\s*\}\s*",
                    expression,
                )
                if generated:
                    dynamic_hidden_name = generated.group(1)
            if not target_match or (not name_match and not dynamic_hidden_name):
                declarations.append(
                    {
                        "source_path": display,
                        "line": _line_number(text, match.start()),
                        "source_target": "not_observed",
                        "exported_name": "not_observed",
                        "callconv": "not_observed",
                        "visibility": "not_observed",
                        "declaration_kind": "at_export",
                        "category": "unclassified",
                        "reason": "export expression did not expose a literal target and name",
                    }
                )
                continue
            target = target_match.group(1)
            name = name_match.group(1) if name_match else "not_observed"
            visibility = visibility_match.group(1) if visibility_match else "default"
            fn_match = re.search(
                r"\bfn\s+" + re.escape(target) + r"\s*\([^)]*\)[^{;]*", text
            )
            callconv_match = (
                re.search(r"callconv\s*\(\s*\.([A-Za-z0-9_]+)\s*\)", fn_match.group(0))
                if fn_match
                else None
            )
            entry = {
                "source_path": display,
                "line": _line_number(text, match.start()),
                "source_target": target,
                "exported_name": name,
                "callconv": callconv_match.group(1)
                if callconv_match
                else "unspecified",
                "visibility": visibility,
                "declaration_kind": "at_export",
            }
            entry["category"] = classify_symbol(name, display, visibility)
            if dynamic_hidden_name:
                entry["name_expression"] = dynamic_hidden_name
                entry["reason"] = "hidden linker name depends on the selected build target"
            declarations.append(entry)
    return sorted(
        declarations,
        key=lambda item: (item["source_path"], item["line"], item["exported_name"]),
    )


def strip_c_comments(text: str) -> str:
    return re.sub(r"/\*.*?\*/|//[^\n]*", "", text, flags=re.S)


def split_c_params(text: str) -> list[str]:
    if text.strip() in ("", "void"):
        return []
    result: list[str] = []
    start = 0
    depth = 0
    for index, char in enumerate(text):
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
        elif char == "," and depth == 0:
            result.append(" ".join(text[start:index].split()))
            start = index + 1
    result.append(" ".join(text[start:].split()))
    return result


def parse_c_header(text: str, identity: str) -> dict[str, Any]:
    clean = strip_c_comments(text)
    macros = []
    for match in re.finditer(r"^\s*#\s*define\s+(\w+)(?:\s+(.*?))?\s*$", clean, re.M):
        macros.append({"name": match.group(1), "value": (match.group(2) or "").strip()})
    structs = []
    for match in re.finditer(
        r"typedef\s+struct(?:\s+\w+)?\s*\{(.*?)\}\s*(\w+)\s*;", clean, re.S
    ):
        fields = []
        for declaration in match.group(1).split(";"):
            declaration = " ".join(declaration.split())
            field = re.match(r"(.+?)\s+([A-Za-z_]\w*)$", declaration)
            if field:
                fields.append(
                    {
                        "name": field.group(2),
                        "type": field.group(1),
                        "declaration": declaration,
                    }
                )
        structs.append({"name": match.group(2), "fields": fields})
    enums = []
    for match in re.finditer(
        r"typedef\s+enum\s+(\w+)\s*\{(.*?)\}\s*(\w+)\s*;", clean, re.S
    ):
        constants = []
        for part in match.group(2).split(","):
            constant = re.match(r"\s*(\w+)\s*=\s*([^,]+)\s*$", part)
            if constant:
                constants.append(
                    {"name": constant.group(1), "value": constant.group(2).strip()}
                )
        enums.append(
            {"tag": match.group(1), "alias": match.group(3), "constants": constants}
        )
    aliases = []
    scrubbed = re.sub(r"typedef\s+(?:struct|enum).*?}\s*\w+\s*;", "", clean, flags=re.S)
    for match in re.finditer(r"\btypedef\s+(.+?)\s+(\w+)\s*;", scrubbed, re.S):
        source = " ".join(match.group(1).split())
        if "{" not in source:
            aliases.append({"name": match.group(2), "target": source})
    functions = []
    function_clean = re.sub(r"^\s*#.*$", "", clean, flags=re.M)
    function_clean = re.sub(r"extern\s+\"C\"\s*\{", "", function_clean)
    function_clean = re.sub(r"^\s*}\s*$", "", function_clean, flags=re.M)
    for statement in function_clean.split(";"):
        normalized = " ".join(statement.split())
        match = re.search(
            r"(?:^|\})\s*([A-Za-z_][\w\s*]*?)\s+([A-Za-z_]\w*)\s*\((.*)\)\s*$",
            normalized,
        )
        if not match or normalized.startswith("typedef"):
            continue
        return_type = " ".join(match.group(1).split())
        name = match.group(2)
        params = []
        for raw in split_c_params(match.group(3)):
            item = re.match(r"(.+?)([A-Za-z_]\w*)$", raw)
            params.append(
                {
                    "declaration": raw,
                    "name": item.group(2) if item else "not_observed",
                    "type": item.group(1).strip() if item else raw,
                }
            )
        functions.append(
            {
                "name": name,
                "return": return_type,
                "params": params,
                "prototype": normalized,
            }
        )
    guard = re.search(r"#\s*ifndef\s+(\w+)", clean)
    return {
        "identity": identity,
        "include_guard": guard.group(1) if guard else "not_observed",
        "macros": sorted(macros, key=lambda item: item["name"]),
        "structs": sorted(structs, key=lambda item: item["name"]),
        "aliases": sorted(aliases, key=lambda item: item["name"]),
        "enums": sorted(enums, key=lambda item: item["alias"]),
        "functions": sorted(functions, key=lambda item: item["name"]),
    }


def parse_fortran_module(text: str, identity: str) -> dict[str, Any]:
    logical_lines: list[str] = []
    pending = ""
    for raw in text.splitlines():
        line = raw.split("!", 1)[0].strip()
        if not line:
            continue
        if pending:
            line = pending + " " + line.lstrip("& ")
            pending = ""
        if line.endswith("&"):
            pending = line[:-1].rstrip()
        else:
            logical_lines.append(" ".join(line.split()))
    if pending:
        logical_lines.append(pending)
    logical = "\n".join(logical_lines)
    module_match = re.search(r"^module\s+(\w+)", logical, re.M | re.I)
    use_match = re.search(
        r"use,\s*intrinsic\s*::\s*(\w+),\s*only:\s*([^\n]+)", logical, re.I
    )
    parameters = []
    for match in re.finditer(
        r"^integer,\s*parameter\s*::\s*(\w+)\s*=\s*([^\n]+)$", logical, re.M | re.I
    ):
        parameters.append({"name": match.group(1), "value": match.group(2).strip()})
    procedures = []
    pattern = re.compile(
        r"^(function|subroutine)\s+(\w+)\s*\((.*?)\)\s*bind\s*\(\s*C\s*,\s*name\s*=\s*\"([^\"]+)\"\s*\)"
        r"(?:\s*result\s*\(\s*(\w+)\s*\))?\n(.*?)^end\s+(?:function|subroutine)\s+\2\s*$",
        re.M | re.S | re.I,
    )
    for match in pattern.finditer(logical):
        kind, name, args_text, bind_name, result_name, body = match.groups()
        args = [item.strip() for item in args_text.split(",") if item.strip()]
        imports: list[str] = []
        declarations: dict[str, dict[str, Any]] = {}
        result_declaration: Any = not_observed("procedure has no result")
        for line in body.splitlines():
            import_match = re.match(r"import\s*::\s*(.*)", line, re.I)
            if import_match:
                imports.extend(
                    item.strip() for item in import_match.group(1).split(",")
                )
                continue
            declaration_match = re.match(r"(.+?)\s*::\s*(.+)$", line)
            if not declaration_match:
                continue
            prefix, declared = declaration_match.groups()
            intent_match = re.search(r"intent\s*\(\s*(inout|in|out)\s*\)", prefix, re.I)
            value_flag = bool(re.search(r"(?:^|,)\s*value(?:,|$)", prefix, re.I))
            for item in [part.strip() for part in declared.split(",")]:
                variable = re.match(r"(\w+)(\(.*\))?$", item)
                if not variable:
                    continue
                detail = {
                    "declaration": f"{prefix} :: {item}",
                    "type": prefix.split(",", 1)[0].strip(),
                    "intent": intent_match.group(1).lower()
                    if intent_match
                    else "unspecified",
                    "value": value_flag,
                    "array": variable.group(2) or "scalar",
                }
                declarations[variable.group(1)] = detail
                if result_name and variable.group(1).lower() == result_name.lower():
                    result_declaration = detail
        procedures.append(
            {
                "name": name,
                "bind_name": bind_name,
                "procedure_kind": kind.lower(),
                "result_name": result_name or "not_applicable",
                "result": result_declaration,
                "imports": sorted(set(imports)),
                "params": [
                    {
                        "name": arg,
                        **declarations.get(
                            arg,
                            {
                                "declaration": "not_observed",
                                "intent": "not_observed",
                                "value": False,
                                "array": "not_observed",
                                "type": "not_observed",
                            },
                        ),
                    }
                    for arg in args
                ],
            }
        )
    aliases = [
        item
        for item in parameters
        if item["value"] in {entry["name"] for entry in parameters}
    ]
    return {
        "identity": identity,
        "module": module_match.group(1) if module_match else "not_observed",
        "intrinsic_module": use_match.group(1) if use_match else "not_observed",
        "imports": sorted(item.strip() for item in use_match.group(2).split(","))
        if use_match
        else [],
        "public_parameters": sorted(parameters, key=lambda item: item["name"]),
        "compatibility_aliases": sorted(aliases, key=lambda item: item["name"]),
        "procedures": sorted(procedures, key=lambda item: item["bind_name"]),
    }


def parse_pkgconfig(text: str, identity: str) -> dict[str, Any]:
    variables = []
    fields = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line and (":" not in line or line.index("=") < line.index(":")):
            name, value = line.split("=", 1)
            variables.append({"name": name.strip(), "value": value.strip()})
        elif ":" in line:
            name, value = line.split(":", 1)
            fields.append({"name": name.strip(), "value": value.strip()})
    return {"identity": identity, "variables": variables, "fields": fields}


def observe_projections(
    root: Path,
) -> tuple[dict[str, Any], list[dict[str, str]], dict[str, Any]]:
    paths = {
        "manifest": Path("include/zynum/blas/abi_manifest.json"),
        "blas_header": Path("include/zynum/blas/blas.h"),
        "cblas_header": Path("include/zynum/blas/cblas.h"),
        "fortran_module": Path("include/zynum/blas/blas.f90"),
        "pkgconfig": Path("pkgconfig/zynum_blas.pc"),
    }
    inputs = []
    contents: dict[str, str] = {}
    for key, relative in paths.items():
        path = root / relative
        if not path.is_file():
            raise ObservationError(
                f"required projection missing: {relative.as_posix()}"
            )
        data = path.read_bytes()
        contents[key] = data.decode("utf-8")
        inputs.append({"path": relative.as_posix(), "sha256": sha256_bytes(data)})
    manifest = json.loads(contents["manifest"])
    blas = parse_c_header(contents["blas_header"], paths["blas_header"].as_posix())
    cblas = parse_c_header(contents["cblas_header"], paths["cblas_header"].as_posix())
    fortran = parse_fortran_module(
        contents["fortran_module"], paths["fortran_module"].as_posix()
    )
    pkg = parse_pkgconfig(contents["pkgconfig"], paths["pkgconfig"].as_posix())
    c_symbols = {item["name"] for item in blas["functions"]} | {
        item["name"] for item in cblas["functions"]
    }
    f_symbols = {item["bind_name"] for item in fortran["procedures"]}
    manifest_symbols: set[str] = set()
    cross_reference = []
    for group in ("fortran", "cblas"):
        for item in manifest.get(group, {}).get("exports", []):
            name = item["name"]
            manifest_symbols.add(name)
            expected_c = name in c_symbols
            expected_f = group == "fortran" and name in f_symbols
            cross_reference.append(
                {
                    "symbol": name,
                    "manifest_group": group,
                    "manifest_mapping": item,
                    "c_prototype": next(
                        (
                            entry
                            for entry in blas["functions"] + cblas["functions"]
                            if entry["name"] == name
                        ),
                        not_observed("no matching C prototype"),
                    ),
                    "fortran_procedure": next(
                        (
                            entry
                            for entry in fortran["procedures"]
                            if entry["bind_name"] == name
                        ),
                        not_observed(
                            "not a Fortran projection symbol"
                            if group != "fortran"
                            else "no matching Fortran procedure"
                        ),
                    ),
                    "missing": sorted(
                        (["c"] if not expected_c else [])
                        + (["fortran"] if group == "fortran" and not expected_f else [])
                    ),
                }
            )
    extra_c = sorted(c_symbols - manifest_symbols)
    extra_fortran = sorted(f_symbols - manifest_symbols)
    projection = {
        "manifest": manifest,
        "c_headers": {"blas": blas, "cblas": cblas},
        "fortran_module": fortran,
        "pkgconfig": pkg,
        "cross_reference": sorted(cross_reference, key=lambda item: item["symbol"]),
        "missing": sorted(
            {
                name
                for item in cross_reference
                for name in ([item["symbol"]] if item["missing"] else [])
            }
        ),
        "extra": {"c": extra_c, "fortran": extra_fortran},
        "unclassified": [],
        "integer_abi": {
            "model": manifest.get("blas_integer_abi", "not_observed"),
            "bits": manifest.get("blas_integer_bits", "not_observed"),
        },
    }
    counts = {
        "manifest_fortran": len(manifest.get("fortran", {}).get("exports", [])),
        "manifest_cblas": len(manifest.get("cblas", {}).get("exports", [])),
        "c_prototypes": len(c_symbols),
        "fortran_procedures": len(f_symbols),
    }
    return projection, inputs, counts


def parse_nm_symbols(text: str) -> list[dict[str, Any]]:
    symbols = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.endswith(":"):
            continue
        fields = line.split()
        symbol_type = "not_observed"
        name = fields[-1]
        if len(fields) >= 2 and len(fields[-2]) == 1:
            symbol_type = fields[-2]
        else:
            descriptor = re.search(r"\(([^)]+)\)", line)
            if descriptor:
                value = descriptor.group(1).strip()
                symbol_type = (
                    "undefined"
                    if value.lower() == "undefined"
                    else "section:" + value
                    if "," in value
                    else value.lower().replace(" ", "_")
                )
        if re.match(r"^[A-Za-z_?$@.][\w?$@.]*$", name):
            lower = line.lower()
            visibility = (
                "hidden"
                if "private external" in lower
                else ("default" if "external" in lower else "local")
            )
            symbols.append(
                {
                    "name": name,
                    "type": symbol_type,
                    "visibility": visibility,
                    "defined": symbol_type.lower() not in ("u", "undefined"),
                    "declaration": line,
                }
            )
    unique = {
        (item["name"], item["type"], item["declaration"]): item for item in symbols
    }
    return sorted(
        unique.values(),
        key=lambda item: (item["name"], item["type"], item["declaration"]),
    )


def parse_elf_metadata(text: str) -> dict[str, Any]:
    soname = re.search(r"\(SONAME\).*?\[(.*?)\]", text)
    needed = re.findall(r"\(NEEDED\).*?\[(.*?)\]", text)
    rpath = re.findall(r"\((?:RPATH)\).*?\[(.*?)\]", text)
    runpath = re.findall(r"\((?:RUNPATH)\).*?\[(.*?)\]", text)
    versions = sorted(
        set(re.findall(r"\b([A-Za-z][A-Za-z0-9_.-]+_[0-9][A-Za-z0-9_.-]*)\b", text))
    )
    elf_class = re.search(r"^\s*Class:\s*(.+)$", text, re.M)
    data = re.search(r"^\s*Data:\s*(.+)$", text, re.M)
    machine = re.search(r"^\s*Machine:\s*(.+)$", text, re.M)
    file_type = re.search(r"^\s*Type:\s*(.+)$", text, re.M)
    return {
        "class": elf_class.group(1).strip()
        if elf_class
        else not_observed("ELF class was absent"),
        "data_encoding": data.group(1).strip()
        if data
        else not_observed("ELF data encoding was absent"),
        "machine": machine.group(1).strip()
        if machine
        else not_observed("ELF machine was absent"),
        "type": file_type.group(1).strip()
        if file_type
        else not_observed("ELF type was absent"),
        "soname": soname.group(1) if soname else not_observed("SONAME was absent"),
        "needed": sorted(set(needed)),
        "symbol_versions": versions,
        "rpath": sorted(set(rpath)),
        "runpath": sorted(set(runpath)),
    }


def parse_macho_metadata(load_commands: str, libraries: str = "") -> dict[str, Any]:
    blocks = re.split(r"(?=^Load command \d+\s*$)", load_commands, flags=re.M)
    identifier_block = next(
        (
            block
            for block in blocks
            if re.search(r"^\s*cmd LC_ID_DYLIB\s*$", block, re.M)
        ),
        "",
    )
    id_value: Any = not_observed("install identifier was absent")
    current: Any = not_observed("current version was absent")
    compatibility: Any = not_observed("compatibility version was absent")
    identifier = re.search(r"^\s*name\s+([^\s]+)", identifier_block, re.M)
    current_match = re.search(r"^\s*current version\s+([^\n]+)", identifier_block, re.M)
    compatibility_match = re.search(
        r"^\s*compatibility version\s+([^\n]+)", identifier_block, re.M
    )
    if identifier:
        id_value = identifier.group(1).strip()
    if current_match:
        current = current_match.group(1).strip()
    if compatibility_match:
        compatibility = compatibility_match.group(1).strip()
    deps = []
    for line in libraries.splitlines()[1:]:
        match = re.match(
            r"\s*(\S+)\s+\(compatibility version ([^,]+), current version ([^)]+)\)",
            line,
        )
        if match and match.group(1) != id_value:
            deps.append(
                {
                    "name": match.group(1),
                    "compatibility_version": match.group(2),
                    "current_version": match.group(3),
                }
            )
    rpaths = [
        match.group(1)
        for block in blocks
        if re.search(r"^\s*cmd LC_RPATH\s*$", block, re.M)
        for match in [re.search(r"^\s*path\s+(\S+)", block, re.M)]
        if match
    ]
    build_block = next(
        (
            block
            for block in blocks
            if re.search(r"^\s*cmd LC_BUILD_VERSION\s*$", block, re.M)
        ),
        "",
    )
    minimum = re.findall(r"\bminos\s+([0-9.]+)", build_block)
    if not minimum:
        minimum = re.findall(
            r"LC_VERSION_MIN_\w+.*?\bversion\s+([0-9.]+)", load_commands, re.S
        )
    platform_values = re.findall(r"^\s*platform\s+(\S+)", build_block, re.M)
    platform_names = {"1": "macOS", "2": "iOS", "3": "tvOS", "4": "watchOS"}
    platform = (
        platform_names.get(platform_values[0], platform_values[0])
        if platform_values
        else not_observed("platform was absent")
    )
    sdk_values = re.findall(r"^\s*sdk\s+([0-9.]+)", build_block, re.M)
    return {
        "id": id_value,
        "dependencies": sorted(deps, key=lambda item: item["name"]),
        "current_version": current,
        "compatibility_version": compatibility,
        "platform": platform,
        "minimum_platform": minimum[0]
        if minimum
        else not_observed("minimum platform was absent"),
        "sdk": sdk_values[0] if sdk_values else not_observed("SDK version was absent"),
        "rpath": sorted(set(rpaths)),
    }


def parse_pe_metadata(text: str) -> dict[str, Any]:
    dll_name = re.search(r"^\s*Name\s*:\s*([^\s]+\.dll)\b", text, re.I | re.M)
    imports = sorted(set(re.findall(r"DLL Name:\s*([^\s]+)", text, re.I)))
    image_base = re.search(r"ImageBase\s+([0-9A-Fa-fx]+)", text)
    subsystem = re.search(r"Subsystem\s+([0-9A-Fa-fx]+)(?:\s+(.+))?", text)
    characteristics = sorted(
        set(
            re.findall(
                r"^\s*(?:DLL|EXEC_P|HAS_RELOC|LARGE_ADDRESS_AWARE|DYNAMIC_BASE|NX_COMPAT|HIGH_ENTROPY_VA)\s*$",
                text,
                re.M,
            )
        )
    )
    crt = sorted(
        {name for name in imports if re.search(r"(?:ucrt|msvcr|vcruntime)", name, re.I)}
    )
    exports = []
    for raw in text.splitlines():
        match = re.match(
            r"\s*([0-9]+)\s+([0-9A-Fa-f]+)\s+([A-Za-z_?$@][^\s]*)\s*$", raw
        )
        if match:
            name = match.group(3)
            exports.append(
                {
                    "ordinal": int(match.group(1)),
                    "rva": match.group(2),
                    "name": name,
                    "decoration": "decorated"
                    if name.startswith(("_", "?")) or "@" in name
                    else "plain",
                }
            )
    return {
        "dll_name": dll_name.group(1)
        if dll_name
        else not_observed("DLL name was absent"),
        "exports": sorted(exports, key=lambda item: (item["ordinal"], item["name"])),
        "imports": imports,
        "crt": crt,
        "image_base": image_base.group(1)
        if image_base
        else not_observed("image base was absent"),
        "subsystem": (
            {
                "value": subsystem.group(1),
                "description": (subsystem.group(2) or "").strip(),
            }
            if subsystem
            else not_observed("subsystem was absent")
        ),
        "characteristics": characteristics
        if characteristics
        else not_observed("image characteristics were absent"),
        "import_library": not_observed("import library was not supplied"),
    }


def _canonical_architectures(text: str) -> list[str]:
    aliases = (
        (r"(?<![A-Za-z0-9])(?:aarch64|arm64)(?![A-Za-z0-9])", "arm64"),
        (r"(?<![A-Za-z0-9])(?:x86_64|x86-64)(?![A-Za-z0-9])", "x86_64"),
        (r"(?<![A-Za-z0-9])i386(?![A-Za-z0-9])", "i386"),
    )
    lowered = text.lower()
    return sorted(
        {canonical for pattern, canonical in aliases if re.search(pattern, lowered)}
    )


def _architecture_value(text: str) -> Any:
    architectures = _canonical_architectures(text)
    if not architectures:
        return "not_observed"
    return architectures[0] if len(architectures) == 1 else architectures


def _read_prefix(path: Path, size: int) -> bytes:
    with path.open("rb") as stream:
        return stream.read(size)


def _detect_format(path: Path, file_text: str) -> tuple[str, Any]:
    lowered = file_text.lower()
    arch = _architecture_value(file_text)
    if "mach-o" in lowered:
        return "Mach-O", arch
    if "elf" in lowered:
        return "ELF", arch
    if "pe32" in lowered or "coff" in lowered:
        return "PE/COFF", arch
    data = _read_prefix(path, 4)
    if data == b"\x7fELF":
        return "ELF", arch
    if data[:2] == b"MZ":
        return "PE/COFF", arch
    if data in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf") or data in MACHO_FAT_MAGICS:
        return "Mach-O", arch
    if data == b"!<ar":
        return "archive", arch
    return "unknown", arch


def _is_fat_or_universal_macho(path: Path, file_text: str) -> bool:
    lowered = file_text.lower()
    data = _read_prefix(path, 4)
    return (
        data in MACHO_FAT_MAGICS
        or "universal binary" in lowered
        or (
            "non-fat file" not in lowered
            and "not a fat file" not in lowered
            and ("fat file" in lowered or "architectures in" in lowered)
        )
    )


def _detect_binary_header(path: Path) -> tuple[str, str]:
    header = _read_prefix(path, 64)
    if header[:2] != b"MZ":
        return _detect_object_format(header)
    if len(header) < 64:
        return "unknown", "not_observed"
    pe_offset = int.from_bytes(header[60:64], "little")
    if pe_offset < 64 or pe_offset > MAX_ARTIFACT_OUTPUT_BYTES:
        return "unknown", "not_observed"
    with path.open("rb") as stream:
        stream.seek(pe_offset)
        pe_header = stream.read(6)
    if len(pe_header) != 6 or pe_header[:4] != b"PE\0\0":
        return "unknown", "not_observed"
    machine = int.from_bytes(pe_header[4:6], "little")
    architecture = {0x8664: "x86_64", 0xAA64: "arm64"}.get(machine, "not_observed")
    return "PE/COFF", architecture


def _detect_object_format(data: bytes) -> tuple[str, str]:
    if data.startswith(b"\x7fELF") and len(data) >= 20:
        byte_order = "little" if data[5] == 1 else "big" if data[5] == 2 else "unknown"
        machine = (
            int.from_bytes(data[18:20], byte_order) if byte_order != "unknown" else -1
        )
        architecture = {62: "x86_64", 183: "arm64"}.get(machine, "not_observed")
        return "ELF", architecture
    macho_magics = {
        b"\xcf\xfa\xed\xfe": "little",
        b"\xfe\xed\xfa\xcf": "big",
        b"\xce\xfa\xed\xfe": "little",
        b"\xfe\xed\xfa\xce": "big",
    }
    byte_order = macho_magics.get(data[:4])
    if byte_order is not None and len(data) >= 8:
        cpu_type = int.from_bytes(data[4:8], byte_order)
        architecture = {0x01000007: "x86_64", 0x0100000C: "arm64"}.get(
            cpu_type, "not_observed"
        )
        return "Mach-O", architecture
    if len(data) >= 2:
        machine = int.from_bytes(data[:2], "little")
        if machine in (0x8664, 0xAA64):
            return "PE/COFF", {0x8664: "x86_64", 0xAA64: "arm64"}[machine]
    return "unknown", "not_observed"


def _field_observed(value: Any) -> bool:
    return not (isinstance(value, dict) and value.get("status") == "not_observed")


def _not_observed_values_have_reasons(value: Any) -> bool:
    if isinstance(value, dict):
        if value.get("status") == "not_observed" and not value.get("reason"):
            return False
        return all(_not_observed_values_have_reasons(child) for child in value.values())
    if isinstance(value, list):
        return all(_not_observed_values_have_reasons(child) for child in value)
    return True


def _metadata_issues(artifact_format: str, metadata: Any) -> list[str]:
    if not isinstance(metadata, dict) or metadata.get("status") == "not_observed":
        return ["format metadata was not observed"]
    required = {
        "ELF": ("class", "data_encoding", "machine", "type", "soname"),
        "Mach-O": (
            "id",
            "current_version",
            "compatibility_version",
            "platform",
            "minimum_platform",
            "sdk",
        ),
        "PE/COFF": (
            "dll_name",
            "image_base",
            "subsystem",
            "characteristics",
            "import_library",
        ),
    }.get(artifact_format, ())
    return [
        f"metadata field {field} was not observed"
        for field in required
        if not _field_observed(metadata.get(field))
    ]


def _normalized_artifact_symbol(name: str, source_names: set[str]) -> str:
    if name in source_names:
        return name
    if name.startswith("_") and name[1:] in source_names:
        return name[1:]
    return name


def _is_toolchain_symbol(name: str) -> bool:
    normalized = name.lstrip("_")
    return normalized in {
        "TMC_END",
        "bss_start",
        "dso_handle",
        "edata",
        "end",
        "fini",
        "init",
        "mh_dylib_header",
        "mh_execute_header",
    }


def observe_artifact(
    path: Optional[Path],
    kind: str,
    root: Path,
    public_source_names: set[str],
    hidden_source_names: Optional[set[str]] = None,
) -> dict[str, Any]:
    if path is None:
        return {"kind": kind, **not_observed("artifact path was not supplied")}
    display = relative_display(path, root)
    if not path.is_file():
        return {
            "kind": kind,
            "path": display,
            **not_observed("artifact does not exist"),
        }
    file_result = run_command(("file", "-b", str(path)), cwd=root)
    file_text = (
        file_result.stdout.decode("utf-8", "replace")
        if command_observed(file_result)
        else ""
    )
    artifact_format, arch = _detect_format(path, file_text)
    expected_formats = {"dynamic": {"ELF", "Mach-O", "PE/COFF"}, "static": {"archive"}}
    issues = (
        []
        if artifact_format in expected_formats[kind]
        else [f"{kind} artifact has unexpected {artifact_format} format"]
    )
    if not command_observed(file_result):
        issues.append("file description query failed")
    if isinstance(arch, list):
        issues.append("file description reported multiple architectures")
    if artifact_format == "Mach-O" and _is_fat_or_universal_macho(path, file_text):
        issues.append(
            "fat or universal Mach-O artifact is not a single-target observation"
        )
    if kind == "dynamic" and artifact_format in expected_formats[kind]:
        header_format, header_architecture = _detect_binary_header(path)
        if header_format != artifact_format:
            issues.append("binary header format did not match the file description")
        if header_architecture == "not_observed":
            issues.append("binary header architecture was not recognized")
        elif arch == "not_observed":
            arch = header_architecture
        elif isinstance(arch, str) and arch != header_architecture:
            issues.append(
                "binary header architecture did not match the file description"
            )
    architecture_commands: list[CommandResult] = []
    if artifact_format == "archive" and arch == "not_observed":
        lipo_result = run_command(("lipo", "-info", str(path)), cwd=root)
        architecture_commands.append(lipo_result)
        if command_observed(lipo_result):
            lipo_text = lipo_result.stdout.decode("utf-8", "replace")
            if _is_fat_or_universal_macho(path, lipo_text):
                issues.append(
                    "fat or universal archive is not a single-target observation"
                )
            lipo_arches = re.search(
                r"(?:architecture:\s*|are:\s*)([A-Za-z0-9_ -]+)\s*$", lipo_text
            )
            if lipo_arches:
                arch = _architecture_value(lipo_arches.group(1))
                if (
                    isinstance(arch, list)
                    and "file description reported multiple architectures" not in issues
                ):
                    issues.append("file description reported multiple architectures")
    nm_result = run_command(
        ("nm", "-g", "-m", str(path)), cwd=root, max_output=MAX_ARTIFACT_OUTPUT_BYTES
    )
    nm_public_commands = [nm_result]
    if not command_observed(nm_result):
        nm_result = run_command(
            ("nm", "-g", str(path)), cwd=root, max_output=MAX_ARTIFACT_OUTPUT_BYTES
        )
        nm_public_commands.append(nm_result)
    nm_all_result = run_command(
        ("nm", "-m", str(path)), cwd=root, max_output=MAX_ARTIFACT_OUTPUT_BYTES
    )
    nm_all_commands = [nm_all_result]
    if not command_observed(nm_all_result):
        nm_all_result = run_command(
            ("nm", str(path)), cwd=root, max_output=MAX_ARTIFACT_OUTPUT_BYTES
        )
        nm_all_commands.append(nm_all_result)
    symbols: Any = (
        parse_nm_symbols(nm_all_result.stdout.decode("utf-8", "replace"))
        if command_observed(nm_all_result)
        else not_observed("nm symbol query failed or was truncated")
    )
    public_declarations = (
        parse_nm_symbols(nm_result.stdout.decode("utf-8", "replace"))
        if command_observed(nm_result)
        else []
    )
    all_source_names = public_source_names | (hidden_source_names or set())
    public_names: Any = (
        sorted(
            {
                _normalized_artifact_symbol(item["name"], all_source_names)
                for item in public_declarations
                if item["defined"] and item["visibility"] != "hidden"
            }
        )
        if command_observed(nm_result)
        else not_observed("nm public-symbol query failed or was truncated")
    )
    if isinstance(symbols, list) and isinstance(public_names, list):
        all_defined = {
            _normalized_artifact_symbol(item["name"], all_source_names)
            for item in symbols
            if item["defined"]
        }
        hidden_names: Any = sorted(all_defined - set(public_names))
        matched: Any = sorted(set(public_names) & public_source_names)
        missing: Any = sorted(public_source_names - set(public_names))
        hidden_matched: Any = sorted(set(hidden_names) & (hidden_source_names or set()))
        hidden_missing: Any = sorted((hidden_source_names or set()) - set(hidden_names))
        toolchain_symbols: Any = sorted(
            name for name in public_names if _is_toolchain_symbol(name)
        )
        unclassified: Any = sorted(
            set(public_names) - public_source_names - set(toolchain_symbols)
        )
    else:
        hidden_names = not_observed(
            "complete and public symbol observations are required"
        )
        matched = not_observed("public symbols were not observed")
        missing = not_observed("public symbols were not observed")
        hidden_matched = not_observed("hidden symbols were not observed")
        hidden_missing = not_observed("hidden symbols were not observed")
        toolchain_symbols = not_observed("public symbols were not observed")
        unclassified = not_observed("public symbols were not observed")
    metadata: Any = not_observed("format metadata tool was not available")
    metadata_commands = []
    metadata_query_complete = False
    if artifact_format == "ELF":
        result = run_command(
            ("readelf", "-h", "-d", "--version-info", str(path)),
            cwd=root,
            max_output=MAX_ARTIFACT_OUTPUT_BYTES,
        )
        metadata_commands.append(result.observation(root))
        metadata_query_complete = command_observed(result)
        metadata = (
            parse_elf_metadata(result.stdout.decode("utf-8", "replace"))
            if metadata_query_complete
            else not_observed("readelf query failed or was truncated")
        )
    elif artifact_format == "Mach-O":
        loads = run_command(
            ("otool", "-l", str(path)), cwd=root, max_output=MAX_ARTIFACT_OUTPUT_BYTES
        )
        libs = run_command(
            ("otool", "-L", str(path)), cwd=root, max_output=MAX_ARTIFACT_OUTPUT_BYTES
        )
        metadata_commands.extend((loads.observation(root), libs.observation(root)))
        metadata_query_complete = command_observed(loads) and command_observed(libs)
        metadata = (
            parse_macho_metadata(
                loads.stdout.decode("utf-8", "replace"),
                libs.stdout.decode("utf-8", "replace"),
            )
            if metadata_query_complete
            else not_observed("otool query failed or was truncated")
        )
    elif artifact_format == "PE/COFF":
        result = run_command(
            ("objdump", "-p", str(path)), cwd=root, max_output=MAX_ARTIFACT_OUTPUT_BYTES
        )
        metadata_commands.append(result.observation(root))
        metadata_query_complete = command_observed(result)
        metadata = (
            parse_pe_metadata(result.stdout.decode("utf-8", "replace"))
            if metadata_query_complete
            else not_observed("PE/COFF metadata query failed or was truncated")
        )
    archive: Any = not_observed("artifact is not a static archive")
    if kind == "static":
        listing = run_command(
            ("ar", "-t", str(path)), cwd=root, max_output=MAX_ARTIFACT_OUTPUT_BYTES
        )
        members = (
            sorted(
                line.strip()
                for line in listing.stdout.decode("utf-8", "replace").splitlines()
                if line.strip()
            )
            if command_observed(listing)
            else []
        )
        duplicate_members = sorted(
            member for member, count in Counter(members).items() if count > 1
        )
        if not command_observed(listing):
            issues.append("archive member listing failed")
        if len(members) > MAX_ARTIFACT_ARCHIVE_MEMBERS:
            issues.append("archive member count exceeded the observation budget")
        if duplicate_members:
            issues.append("archive contains duplicate member names")
        index_members = [
            member
            for member in members
            if member in ("/", "__.SYMDEF", "__.SYMDEF SORTED")
        ]
        index_commands: list[CommandResult] = []
        if not index_members:
            armap = run_command(
                ("nm", "--print-armap", str(path)),
                cwd=root,
                max_output=MAX_ARTIFACT_OUTPUT_BYTES,
            )
            index_commands.append(armap)
            if command_observed(armap) and b"Archive index:" in armap.stdout:
                index_members = ["<nm-armap>"]
        object_members = []
        object_commands: list[CommandResult] = []
        for member in (
            item
            for item in members[:MAX_ARTIFACT_ARCHIVE_MEMBERS]
            if item not in ("/", "__.SYMDEF", "__.SYMDEF SORTED")
        ):
            if member in duplicate_members:
                object_members.append(
                    {
                        "name": member,
                        "format": "unknown",
                        "architecture": not_observed(
                            "duplicate member names make object lookup ambiguous"
                        ),
                        "command": not_observed(
                            "duplicate member names were rejected before object lookup"
                        ),
                    }
                )
                continue
            query = run_command(
                ("ar", "-p", str(path), member), cwd=root, max_output=64
            )
            object_commands.append(query)
            member_format, member_architecture = (
                _detect_object_format(query.stdout)
                if command_succeeded(query)
                else ("unknown", "not_observed")
            )
            object_members.append(
                {
                    "name": member,
                    "format": member_format,
                    "architecture": (
                        member_architecture
                        if member_architecture != "not_observed"
                        else not_observed("object architecture was not recognized")
                    ),
                    "command": query.observation(root),
                }
            )
        object_formats = sorted({item["format"] for item in object_members})
        object_architectures = sorted(
            {
                item["architecture"]
                for item in object_members
                if isinstance(item["architecture"], str)
            }
        )
        if arch == "not_observed" and len(object_architectures) == 1:
            arch = object_architectures[0]
        elif (
            isinstance(arch, str)
            and len(object_architectures) == 1
            and arch != object_architectures[0]
        ):
            issues.append("archive description and object architectures disagree")
        archive = {
            "members": members,
            "member_count": len(members),
            "duplicate_members": duplicate_members,
            "objects": object_members,
            "object_formats": object_formats,
            "object_architectures": object_architectures,
            "index": (
                {"status": "observed", "present": True, "members": index_members}
                if index_members
                else not_observed(
                    "archive listing did not expose a recognized index member"
                )
            ),
            "command": listing.observation(root),
            "index_commands": [result.observation(root) for result in index_commands],
        }
        archive["object_query_commands"] = [
            result.observation(root) for result in object_commands
        ]
    architecture = (
        arch
        if arch != "not_observed"
        else not_observed("architecture was absent from the file description")
    )
    if not _field_observed(architecture):
        issues.append("architecture was not observed")
    if not isinstance(symbols, list):
        issues.append("complete symbol declarations were not observed")
    elif any(
        item.get("type") == "not_observed" or item.get("visibility") == "not_observed"
        for item in symbols
    ):
        issues.append("a symbol declaration field was not recognized")
    if not isinstance(public_names, list):
        issues.append("public symbols were not observed")
    if kind == "dynamic":
        if not metadata_query_complete:
            issues.append("format metadata query failed")
        issues.extend(_metadata_issues(artifact_format, metadata))
    if kind == "static":
        if not isinstance(archive, dict) or archive.get("status") == "not_observed":
            issues.append("archive metadata was not observed")
        else:
            if archive.get("member_count", 0) == 0:
                issues.append("archive member list was empty")
            if not _field_observed(archive.get("index")):
                issues.append("archive index was not observed")
            if not archive.get("objects"):
                issues.append("archive object members were not observed")
            if "unknown" in archive.get("object_formats", ()):
                issues.append("archive object format was not recognized")
            if len(archive.get("object_formats", ())) > 1:
                issues.append("archive contains multiple object formats")
            if not archive.get("object_architectures"):
                issues.append("archive object architectures were not observed")
            if any(
                not isinstance(item.get("architecture"), str)
                for item in archive.get("objects", ())
            ):
                issues.append("an archive object architecture was not recognized")
            if len(archive.get("object_architectures", ())) > 1:
                issues.append("archive contains multiple object architectures")
    if isinstance(arch, list):
        issues.append("multiple architectures were observed")
    status = "failed" if issues else "observed"
    return {
        "kind": kind,
        "status": status,
        **(
            {"reason": "; ".join(sorted(set(issues))), "issues": sorted(set(issues))}
            if issues
            else {}
        ),
        "path": display,
        "sha256": sha256_file(path),
        "format": artifact_format,
        "architecture": architecture,
        "file_description": file_text.strip()
        if file_text.strip()
        else not_observed("file query failed"),
        "symbol_declarations": symbols,
        "public_symbols": public_names,
        "hidden_symbols": hidden_names,
        "source_matched_symbols": matched,
        "source_missing_symbols": missing,
        "hidden_source_matched_symbols": hidden_matched,
        "hidden_source_missing_symbols": hidden_missing,
        "toolchain_symbols": toolchain_symbols,
        "unclassified_symbols": unclassified,
        "metadata": metadata,
        "archive": archive,
        "commands": [
            file_result.observation(root),
            *(result.observation(root) for result in architecture_commands),
            *(result.observation(root) for result in nm_public_commands),
            *(result.observation(root) for result in nm_all_commands),
        ]
        + metadata_commands,
    }


def git_observation(root: Path) -> dict[str, Any]:
    def failed(reason: str) -> dict[str, Any]:
        return {
            field: not_observed(reason)
            for field in ("head", "index_sha256", "status_sha256", "status_summary")
        }

    try:
        repository = repository_git.open_repository(root)
        if repository is None:
            return failed("repository has no Git marker")
        identity = repository.observe_identity(include_index=True)
    except repository_git.RepositoryGitError:
        return failed("coherent Git identity observation failed")
    if identity.revision is None or identity.index_sha256 is None:
        return failed("repository HEAD is not available")

    state_counts: dict[str, int] = {}
    for line in identity.status_lines:
        code = line[:2]
        state_counts[code] = state_counts.get(code, 0) + 1
    return {
        "head": identity.revision,
        "index_sha256": identity.index_sha256,
        "status_sha256": identity.status_sha256,
        "status_summary": {
            "clean": not identity.status_lines,
            "entry_count": len(identity.status_lines),
            "states": dict(sorted(state_counts.items())),
        },
    }


def consumer_rows() -> list[dict[str, str]]:
    rows = [
        {"environment": "clean_source_archive", "language": "Zig", "linkage": "source"}
    ]
    for language in ("C", "C++", "Fortran"):
        for linkage in ("shared", "static"):
            rows.append(
                {
                    "environment": "binary_install_prefix",
                    "language": language,
                    "linkage": linkage,
                }
            )
    return rows


def _consumer_result(
    row: dict[str, str], status: str, reason: str, steps: list[dict[str, Any]]
) -> dict[str, Any]:
    return {**row, "status": status, "reason": reason, "steps": steps}


def _runtime_assurance() -> dict[str, Any]:
    if sys.platform == "darwin" and shutil.which(DARWIN_RUNTIME_SANDBOX) is not None:
        return {
            "status": "available",
            "backend": "darwin_sandbox",
            "environment": "scrubbed",
            "fork": "denied",
            "network": "denied",
            "file_writes": "denied",
            "file_data_reads": "default_denied",
            "read_allowlist": [
                "system_runtime",
                "consumer_workspace",
                "explicit_runtime_dependencies",
            ],
        }
    return not_observed("strict candidate runtime containment is unavailable")


def _darwin_runtime_dependency_roots(
    executable: Path,
    *,
    cwd: Path,
    timeout: float,
) -> tuple[CommandResult, tuple[Path, ...]]:
    result = run_command(("otool", "-L", str(executable)), cwd=cwd, timeout=timeout)
    roots: set[Path] = set()
    if command_observed(result):
        for line in result.stdout.decode("utf-8", "replace").splitlines()[1:]:
            dependency = line.strip().split(" (", 1)[0]
            path = Path(dependency)
            if path.is_absolute():
                roots.add(path.parent)
    return result, tuple(sorted(roots, key=lambda path: str(path)))


def _archive_deadline(deadline: float) -> None:
    if time.monotonic() > deadline:
        raise ObservationError("source archive extraction exceeded its time budget")


def _validate_archive_member(
    member: tarfile.TarInfo,
    destination: Path,
    seen: set[Path],
) -> Path:
    target = (destination / member.name).resolve()
    try:
        target.relative_to(destination.resolve())
    except ValueError as exc:
        raise ObservationError("source archive contains an unsafe path") from exc
    if target in seen:
        raise ObservationError("source archive contains a duplicate path")
    seen.add(target)
    if member.issym() or member.islnk():
        raise ObservationError("source archive links are not accepted")
    if not (member.isfile() or member.isdir()):
        raise ObservationError("source archive contains an unsupported entry type")
    if member.isfile() and member.size > MAX_ARCHIVE_FILE_BYTES:
        raise ObservationError("source archive member exceeds the per-file budget")
    if getattr(member, "sparse", None) or any(
        key.startswith("GNU.sparse") for key in member.pax_headers
    ):
        raise ObservationError("source archive sparse members are not accepted")
    return target


def _extract_tar_contents(
    source: Path,
    destination: Path,
    timeout: float,
    max_members: int,
    max_file_bytes: int,
    max_total_bytes: int,
    max_compression_ratio: int,
) -> None:
    deadline = time.monotonic() + timeout
    compressed_size = source.stat().st_size
    members: list[tuple[tarfile.TarInfo, Path]] = []
    seen: set[Path] = set()
    total_size = 0
    with tarfile.open(source, "r:*") as archive:
        for member in archive:
            _archive_deadline(deadline)
            if len(members) >= max_members:
                raise ObservationError("source archive exceeds the member-count budget")
            target = _validate_archive_member(member, destination, seen)
            if member.isfile() and member.size > max_file_bytes:
                raise ObservationError(
                    "source archive member exceeds the per-file budget"
                )
            total_size += member.size if member.isfile() else 0
            if total_size > max_total_bytes:
                raise ObservationError(
                    "source archive exceeds the expanded-size budget"
                )
            members.append((member, target))
        if total_size > max(1, compressed_size) * max_compression_ratio:
            raise ObservationError(
                "source archive exceeds the compression-ratio budget"
            )
        for member, target in members:
            _archive_deadline(deadline)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            source_stream = archive.extractfile(member)
            if source_stream is None:
                raise ObservationError("source archive member could not be read")
            remaining = member.size
            with source_stream, target.open("xb") as output:
                while remaining:
                    _archive_deadline(deadline)
                    chunk = source_stream.read(min(1024 * 1024, remaining))
                    if not chunk:
                        raise ObservationError("source archive member was truncated")
                    output.write(chunk)
                    remaining -= len(chunk)
            target.chmod(0o755 if member.mode & 0o111 else 0o644)


def _safe_extract_tar(source: Path, destination: Path, timeout: float) -> None:
    if not source.is_file():
        raise ObservationError("source archive does not exist")
    if not destination.is_dir() or any(destination.iterdir()):
        raise ObservationError("source archive destination must be an empty directory")
    command = run_command(
        (
            sys.executable,
            str(Path(__file__).resolve()),
            "--internal-extract-archive",
            str(source.resolve()),
            str(destination.resolve()),
            f"{timeout:g}",
            str(MAX_ARCHIVE_MEMBERS),
            str(MAX_ARCHIVE_FILE_BYTES),
            str(MAX_ARCHIVE_TOTAL_BYTES),
            str(MAX_ARCHIVE_COMPRESSION_RATIO),
        ),
        cwd=destination,
        timeout=timeout,
        max_output=8192,
    )
    if not command_observed(command):
        detail = command.stderr.decode("utf-8", "replace").strip()
        raise ObservationError(
            detail or command.reason or "source archive extraction failed"
        )


def run_consumers(
    root: Path,
    install_prefix: Optional[Path],
    source_archive: Optional[Path],
    timeout: float,
) -> list[dict[str, Any]]:
    results = []
    with tempfile.TemporaryDirectory(prefix="zynum-abi-observe-") as temp_name:
        temp = Path(temp_name)
        transient = (
            (temp, Path.home())
            if install_prefix is None
            else (temp, install_prefix, Path.home())
        )
        runtime_assurance = _runtime_assurance()
        zig_row = consumer_rows()[0]
        if source_archive is None:
            results.append(
                _consumer_result(
                    zig_row, "not_observed", "source archive was not supplied", []
                )
            )
        elif not source_archive.is_file():
            results.append(
                _consumer_result(
                    zig_row, "not_observed", "source archive does not exist", []
                )
            )
        else:
            extracted = temp / "source"
            extracted.mkdir()
            try:
                _safe_extract_tar(source_archive, extracted, timeout)
                children = sorted(extracted.iterdir())
                cwd = (
                    children[0]
                    if len(children) == 1 and children[0].is_dir()
                    else extracted
                )
                source_cache = temp / "source-local-cache"
                source_global_cache = temp / "source-global-cache"
                # Use the compiler directly with the explicit baseline graph.
                # The archive supplies the module sources, never the options.
                options = temp / "observer-build-options.zig"
                options.write_text(
                    "pub const reference_compat = false;\n"
                    "pub const poison_reference = true;\n"
                    "pub const native_identity_tests = false;\n"
                    "pub const apple_amx = false;\n"
                    "pub const dynamic_dispatch = false;\n"
                    "pub const thread_limit: usize = 0;\n",
                    encoding="utf-8",
                )
                output = temp / "source-zig-consumer"
                compile_command = run_command(
                    (
                        "zig",
                        "build-exe",
                        "-lc",
                        "-mcpu=baseline",
                        "--dep",
                        "zynum",
                        "-Mroot=examples/zig/matrix_multiply.zig",
                        "--dep",
                        "zynum-core",
                        "-Mzynum=src/facades/explicit.zig",
                        "--dep",
                        "zynum-build-options",
                        "--dep",
                        "zynum-execution",
                        "--dep",
                        "zynum-numerics-resources",
                        "-Mzynum-core=src/zynum.zig",
                        "--dep",
                        "zynum-build-options",
                        "--dep",
                        "zynum-numerics-resources",
                        "-Mzynum-execution=src/numerics/execution/root.zig",
                        "-Mzynum-numerics-resources=src/numerics/resources.zig",
                        "-Mzynum-build-options=" + str(options),
                        "--cache-dir",
                        str(source_cache),
                        "--global-cache-dir",
                        str(source_global_cache),
                        "-femit-bin=" + str(output),
                    ),
                    cwd=cwd,
                    timeout=timeout,
                )
                steps = [compile_command.observation(root, transient)]
                if compile_command.status == "tool_missing":
                    result = _consumer_result(
                        zig_row, "not_observed", "Zig compiler was not found", steps
                    )
                elif command_failed(compile_command):
                    result = _consumer_result(
                        zig_row, "fail", "source consumer compile failed", steps
                    )
                else:
                    runtime_roots: tuple[Path, ...] = ()
                    dependencies_failed = False
                    if sys.platform == "darwin":
                        dependency_query, runtime_roots = (
                            _darwin_runtime_dependency_roots(
                                output,
                                cwd=temp,
                                timeout=timeout,
                            )
                        )
                        steps.append(dependency_query.observation(root, transient))
                        dependencies_failed = command_failed(dependency_query)
                    if dependencies_failed:
                        result = _consumer_result(
                            zig_row, "fail", "runtime dependency query failed", steps
                        )
                    else:
                        execute = run_candidate_executable(
                            (str(output),),
                            cwd=temp,
                            timeout=timeout,
                            read_roots=runtime_roots,
                            observation_root=root,
                            observation_transient_roots=transient,
                        )
                        steps.append(execute.observation(root, transient))
                        if execute.status == "containment_unavailable":
                            result = _consumer_result(
                                zig_row,
                                "not_observed",
                                execute.reason or "runtime containment unavailable",
                                steps,
                            )
                        else:
                            failed = command_failed(execute)
                            result = _consumer_result(
                                zig_row,
                                "fail" if failed else "pass",
                                "source consumer execution failed"
                                if failed
                                else "completed",
                                steps,
                            )
                results.append(result)
            except (tarfile.TarError, ObservationError) as exc:
                results.append(_consumer_result(zig_row, "fail", str(exc), []))
        for row in consumer_rows()[1:]:
            if install_prefix is None:
                results.append(
                    _consumer_result(
                        row, "not_observed", "install prefix was not supplied", []
                    )
                )
                continue
            include_dir = install_prefix / "include"
            lib_dir = install_prefix / "lib"
            if not include_dir.is_dir() or not lib_dir.is_dir():
                results.append(
                    _consumer_result(
                        row, "not_observed", "install prefix is incomplete", []
                    )
                )
                continue
            language = row["language"]
            source = {
                "C": root / "examples/cblas/dgemm.c",
                "C++": root / "test/abi/baseline/consumers/cpp_main.cpp",
                "Fortran": root / "examples/fortran/dgemm.f90",
            }[language]
            if not source.is_file():
                results.append(
                    _consumer_result(
                        row, "not_observed", "consumer source was not found", []
                    )
                )
                continue
            source_copy = temp / (
                "source-" + language.replace("+", "p") + source.suffix
            )
            shutil.copyfile(source, source_copy)
            compiler = {"C": "cc", "C++": "c++", "Fortran": "gfortran"}[language]
            output = temp / f"consumer-{language.replace('+', 'p')}-{row['linkage']}"
            library = None
            if row["linkage"] == "static":
                candidates = sorted(lib_dir.glob("libzynum_blas.a"))
                library = candidates[0] if candidates else None
                if library is None:
                    results.append(
                        _consumer_result(
                            row, "not_observed", "static library was not found", []
                        )
                    )
                    continue
            pkg_env = {
                "PKG_CONFIG_PATH": str(lib_dir / "pkgconfig"),
                "PKG_CONFIG_LIBDIR": str(lib_dir / "pkgconfig"),
            }
            cflags_result = run_command(
                ("pkg-config", "--cflags", "zynum_blas"),
                cwd=temp,
                timeout=timeout,
                env=pkg_env,
            )
            libs_argv = ["pkg-config"]
            if row["linkage"] == "static":
                libs_argv.append("--static")
            libs_argv.extend(("--libs", "zynum_blas"))
            libs_result = run_command(libs_argv, cwd=temp, timeout=timeout, env=pkg_env)
            steps = [
                cflags_result.observation(root, transient),
                libs_result.observation(root, transient),
            ]
            if (
                cflags_result.status == "tool_missing"
                or libs_result.status == "tool_missing"
            ):
                results.append(
                    _consumer_result(
                        row, "not_observed", "pkg-config was not found", steps
                    )
                )
                continue
            pkg_failed = any(
                command_failed(result) for result in (cflags_result, libs_result)
            )
            if pkg_failed:
                results.append(
                    _consumer_result(
                        row, "fail", "installed package metadata query failed", steps
                    )
                )
                continue
            try:
                cflags = shlex.split(cflags_result.stdout.decode("utf-8", "strict"))
                link_flags = shlex.split(libs_result.stdout.decode("utf-8", "strict"))
            except (UnicodeDecodeError, ValueError):
                results.append(
                    _consumer_result(
                        row,
                        "fail",
                        "installed package metadata output was invalid",
                        steps,
                    )
                )
                continue
            if any(str(root.resolve()) in flag for flag in cflags + link_flags):
                results.append(
                    _consumer_result(
                        row,
                        "fail",
                        "installed package metadata referenced the checkout",
                        steps,
                    )
                )
                continue
            compile_sources = [source_copy]
            if language == "Fortran":
                module_source = include_dir / "zynum/blas/blas.f90"
                if module_source.is_file():
                    compile_sources.insert(0, module_source)
            argv = [
                compiler,
                *(str(item) for item in compile_sources),
                *cflags,
                "-o",
                str(output),
            ]
            if language == "Fortran":
                argv.extend(("-I", str(include_dir / "zynum/blas")))
            if library is not None:
                argv.append(str(library))
                prefix_library_flag = "-L" + str(lib_dir)
                argv.extend(
                    flag
                    for flag in link_flags
                    if flag not in ("-lzynum_blas", prefix_library_flag)
                )
            else:
                argv.extend(link_flags)
                if os.name != "nt":
                    argv.append(f"-Wl,-rpath,{lib_dir}")
            compile_result = run_command(argv, cwd=temp, timeout=timeout)
            steps.append(compile_result.observation(root, transient))
            compile_failed = command_failed(compile_result)
            if compile_result.status == "tool_missing":
                results.append(
                    _consumer_result(
                        row, "not_observed", "compiler was not found", steps
                    )
                )
            elif compile_failed:
                results.append(
                    _consumer_result(row, "fail", "compile or link failed", steps)
                )
            else:
                runtime_roots = (lib_dir,)
                dependencies_failed = False
                if sys.platform == "darwin":
                    dependency_query, dependency_roots = (
                        _darwin_runtime_dependency_roots(
                            output,
                            cwd=temp,
                            timeout=timeout,
                        )
                    )
                    steps.append(dependency_query.observation(root, transient))
                    runtime_roots = (*runtime_roots, *dependency_roots)
                    dependencies_failed = command_failed(dependency_query)
                if dependencies_failed:
                    result = _consumer_result(
                        row, "fail", "runtime dependency query failed", steps
                    )
                else:
                    execute = run_candidate_executable(
                        (str(output),),
                        cwd=temp,
                        timeout=timeout,
                        read_roots=runtime_roots,
                        observation_root=root,
                        observation_transient_roots=transient,
                    )
                    steps.append(execute.observation(root, transient))
                    if execute.status == "containment_unavailable":
                        result = _consumer_result(
                            row,
                            "not_observed",
                            execute.reason or "runtime containment unavailable",
                            steps,
                        )
                    else:
                        failed = command_failed(execute)
                        result = _consumer_result(
                            row,
                            "fail" if failed else "pass",
                            "execution failed" if failed else "completed",
                            steps,
                        )
                results.append(result)
        for result in results:
            result.setdefault("runtime_assurance", runtime_assurance)
            result.setdefault("candidate_build_scripts_executed", False)
    return results


def _architecture_matches(value: Any, expected: set[str]) -> bool:
    return isinstance(value, str) and value in expected


def _artifact_matches_target(artifact: dict[str, Any], target: str) -> bool:
    if artifact.get("status") != "observed":
        return False
    binding = TARGET_BINDINGS[target]
    if (
        artifact.get("kind") == "dynamic"
        and artifact.get("format") != binding["format"]
    ):
        return False
    if artifact.get("kind") == "static" and artifact.get("format") != "archive":
        return False
    if not _architecture_matches(
        artifact.get("architecture"), binding["architectures"]
    ):
        return False
    if artifact.get("kind") == "static":
        archive = artifact.get("archive")
        if not isinstance(archive, dict) or archive.get("object_formats") != [
            binding["format"]
        ]:
            return False
        if archive.get("object_architectures") != sorted(binding["architectures"]):
            return False
    expected_platform = binding.get("platform")
    if expected_platform is not None and artifact.get("kind") == "dynamic":
        metadata = artifact.get("metadata")
        if (
            not isinstance(metadata, dict)
            or metadata.get("platform") != expected_platform
        ):
            return False
    return True


def observe_platforms(
    targets: Sequence[str], artifacts: Mapping[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    rows = []
    for platform in PLATFORMS:
        if platform not in targets:
            rows.append(
                {
                    "target": platform,
                    **not_observed("target was not explicitly requested"),
                }
            )
        elif all(
            _artifact_matches_target(artifact, platform)
            for artifact in artifacts.values()
        ):
            rows.append(
                {
                    "target": platform,
                    "status": "observed",
                    "reason": "both artifacts match the explicit target",
                }
            )
        else:
            rows.append(
                {
                    "target": platform,
                    "status": "failed",
                    "reason": "artifact format, architecture, or platform metadata did not match the explicit target",
                }
            )
    return rows


def validate_policy(policy: Any) -> None:
    if not isinstance(policy, dict):
        raise ObservationError("policy must be a JSON object")
    if policy.get("role") != "observer_not_abi_authority":
        raise ObservationError("policy role must be observer_not_abi_authority")
    if policy.get("schema_version") != SCHEMA_VERSION:
        raise ObservationError("policy schema version does not match the observer")
    if policy.get("artifact_build_configuration") != ARTIFACT_BUILD_CONFIGURATION:
        raise ObservationError(
            "policy artifact build configuration does not match the observer"
        )
    if tuple(policy.get("platform_matrix", ())) != PLATFORMS:
        raise ObservationError("policy platform matrix does not match the schema")
    if policy.get("consumer_matrix") != consumer_rows():
        raise ObservationError("policy consumer matrix does not match the schema")
    if policy.get("installed_zig_module_abi") is not False:
        raise ObservationError("policy must not introduce an installed Zig module ABI")
    if policy.get("artifact_policy", {}).get("required_kinds") != ["dynamic", "static"]:
        raise ObservationError("policy must require both dynamic and static artifacts")
    expected_bindings = {
        target: {
            "architectures": sorted(binding["architectures"]),
            "dynamic_format": binding["format"],
            "static_member_format": binding["format"],
            **(
                {"dynamic_platform": binding["platform"]}
                if "platform" in binding
                else {}
            ),
        }
        for target, binding in TARGET_BINDINGS.items()
    }
    if policy.get("artifact_policy", {}).get("target_bindings") != expected_bindings:
        raise ObservationError("policy target bindings do not match the observer")
    expected_archive_limits = {
        "max_members": MAX_ARCHIVE_MEMBERS,
        "max_file_bytes": MAX_ARCHIVE_FILE_BYTES,
        "max_total_bytes": MAX_ARCHIVE_TOTAL_BYTES,
        "max_compression_ratio": MAX_ARCHIVE_COMPRESSION_RATIO,
        "hard_timeout": True,
        "links_sparse_and_special_entries": "rejected",
    }
    if (
        policy.get("source_archive_policy", {}).get("extraction_limits")
        != expected_archive_limits
    ):
        raise ObservationError(
            "policy source archive extraction limits do not match the observer"
        )
    if (
        policy.get("artifact_policy", {}).get("max_archive_members")
        != MAX_ARTIFACT_ARCHIVE_MEMBERS
    ):
        raise ObservationError(
            "policy artifact archive limit does not match the observer"
        )
    expected_execution_policy = {
        "candidate_build_scripts_executed": False,
        "compile_and_link_tools": "trusted_toolchain",
        "runtime": {
            "darwin": {
                "backend": "sandbox-exec",
                "environment": "scrubbed",
                "fork": "denied",
                "network": "denied",
                "file_writes": "denied",
                "file_data_reads": "default_denied",
                "read_allowlist": [
                    "system_runtime",
                    "consumer_workspace",
                    "explicit_runtime_dependencies",
                ],
            },
            "windows": "not_observed_without_filesystem_and_network_isolation",
            "other": "not_observed_without_strict_runtime_containment",
        },
    }
    if policy.get("consumer_execution_policy") != expected_execution_policy:
        raise ObservationError(
            "policy consumer execution boundary does not match the observer"
        )
    allowed = set(policy.get("classification", {}).get("allowed", ()))
    required = {"unclassified", *NON_BLAS_ARTIFACT_CATEGORIES}
    if not required <= allowed or not policy.get("classification", {}).get("unknown_is_failure"):
        raise ObservationError("policy must fail closed for unknown classifications")


def observe_source_projection(
    root: Path, source_declarations: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, str]], dict[str, int]]:
    projection, projection_inputs, projection_counts = observe_projections(root)
    generator_declarations = [
        item
        for item in source_declarations
        if item["source_path"] in ("src/blas/abi/cblas.zig", "src/blas/abi/fortran.zig")
    ]
    generator_names = {item["exported_name"] for item in generator_declarations}
    manifest_names = {item["symbol"] for item in projection["cross_reference"]}
    for item in projection["cross_reference"]:
        item["source_declarations"] = [
            entry
            for entry in generator_declarations
            if entry["exported_name"] == item["symbol"]
        ]
        if not item["source_declarations"]:
            item["missing"].append("source")
    projection["source_missing"] = sorted(manifest_names - generator_names)
    projection["source_extra"] = sorted(generator_names - manifest_names)
    projection["missing"] = sorted(
        set(projection["missing"]) | set(projection["source_missing"])
    )
    return projection, projection_inputs, projection_counts


def source_classification(args: argparse.Namespace) -> dict[str, Any]:
    if (
        args.target or args.dynamic_library or args.static_library or args.install_prefix
        or args.source_archive or args.run_consumers or args.public_zig_contract_digest
    ):
        raise ObservationError("source-only classification cannot accept artifact or consumer inputs")
    root = args.root.resolve()
    policy_path = args.policy.resolve()
    policy_data = policy_path.read_bytes()
    validate_policy(json.loads(policy_data))
    declarations = scan_repository_exports(root)
    if any(row["category"] == "unclassified" for row in declarations):
        raise ObservationError("unknown_is_not_pass: unclassified source declarations")
    projections, inputs, counts = observe_source_projection(root, declarations)
    if (
        projections["unclassified"] or projections["missing"] or projections["source_extra"]
        or any(projections["extra"].values())
    ):
        raise ObservationError("source projection is incomplete or unclassified")
    expected_cpu = {(path, name) for path, names in CPU_SOURCE_EXPORTS.items() for name in names}
    cpu = [(row["source_path"], row["exported_name"]) for row in declarations
           if row["category"] == "separate_cpu_interface"]
    if set(cpu) != expected_cpu or len(cpu) != len(expected_cpu):
        raise ObservationError("separate CPU source declarations do not match the reviewed set")
    return {
        "schema": {"name": "zynum.abi-source-classification", "version": 1},
        "observer": {"path": OBSERVER_ID, "sha256": sha256_file(root / OBSERVER_ID)},
        "policy": {"path": relative_display(policy_path, root), "sha256": sha256_bytes(policy_data)},
        "source_files": repository_source_commitment(root),
        "declarations": declarations,
        "projections": projections,
        "projection_inputs": inputs,
        "projection_counts": counts,
    }


def require_artifact_source_toolchain(root: Path) -> None:
    manifest = (root / "build.zig.zon").read_text(encoding="utf-8")
    versions = re.findall(r'(?m)^\s*\.minimum_zig_version\s*=\s*"([^"]+)"\s*,', manifest)
    historical = ARTIFACT_BUILD_CONFIGURATION["resolved"]["zig_version"]
    if versions != [historical]:
        raise ObservationError(
            f"current source does not declare the artifact policy's historical Zig {historical}"
        )


def build_observation(args: argparse.Namespace) -> dict[str, Any]:
    root = args.root.resolve()
    policy_path = args.policy.resolve()
    if not (root / "src").is_dir():
        raise ObservationError("root does not contain src")
    policy_data = policy_path.read_bytes()
    policy = json.loads(policy_data)
    validate_policy(policy)
    requested_targets = sorted(set(args.target))
    unknown_targets = sorted(set(requested_targets) - set(PLATFORMS))
    if unknown_targets:
        raise ObservationError(
            "requested target is outside the declared platform matrix"
        )
    if len(requested_targets) > 1:
        raise ObservationError("one observation may bind at most one platform target")
    artifacts_requested = (
        args.dynamic_library is not None or args.static_library is not None
    )
    if artifacts_requested and (
        args.dynamic_library is None or args.static_library is None
    ):
        raise ObservationError(
            "whole-artifact observation requires both dynamic and static libraries"
        )
    if artifacts_requested != bool(requested_targets):
        raise ObservationError(
            "artifact observation and one declared platform target must be requested together"
        )
    artifact_build_configuration = copy.deepcopy(ARTIFACT_BUILD_CONFIGURATION)
    configured_target = artifact_build_configuration["declared_target"]
    if artifacts_requested and requested_targets != [configured_target]:
        raise ObservationError(
            "artifact target does not match the canonical artifact build configuration"
        )
    if artifacts_requested:
        require_artifact_source_toolchain(root)
    source_declarations = scan_repository_exports(root)
    public_source_names, hidden_source_names = artifact_source_symbol_sets(source_declarations)
    projection, projection_inputs, projection_counts = observe_source_projection(root, source_declarations)
    dynamic = observe_artifact(
        args.dynamic_library.resolve() if args.dynamic_library else None,
        "dynamic",
        root,
        public_source_names,
        hidden_source_names,
    )
    static = observe_artifact(
        args.static_library.resolve() if args.static_library else None,
        "static",
        root,
        public_source_names,
        hidden_source_names,
    )
    artifacts = {"dynamic": dynamic, "static": static}
    platform_rows = observe_platforms(args.target, artifacts)
    if args.run_consumers:
        consumers = run_consumers(
            root,
            args.install_prefix.resolve() if args.install_prefix else None,
            args.source_archive.resolve() if args.source_archive else None,
            args.timeout,
        )
    else:
        consumers = [
            {**row, **not_observed("consumer execution was not requested"), "steps": []}
            for row in consumer_rows()
        ]
    unclassified = [
        item for item in source_declarations if item["category"] == "unclassified"
    ]
    source_counts = {
        "declaration_sites": len(source_declarations),
        "generator_visible": sum(
            item["source_path"]
            in ("src/blas/abi/cblas.zig", "src/blas/abi/fortran.zig")
            for item in source_declarations
        ),
        "fortran_generator_visible": sum(
            item["source_path"] == "src/blas/abi/fortran.zig"
            for item in source_declarations
        ),
        "cblas_generator_visible": sum(
            item["source_path"] == "src/blas/abi/cblas.zig"
            for item in source_declarations
        ),
        "default_architecture_extension": sum(
            item["visibility"] == "default"
            and item["category"] == "architecture_extension"
            for item in source_declarations
        ),
        "explicit_hidden_sites": sum(
            item["visibility"] == "hidden" for item in source_declarations
        ),
        "unclassified": len(unclassified),
    }
    observer_path = root / OBSERVER_ID
    git = git_observation(root)
    inputs = sorted(
        projection_inputs
        + [
            {
                "path": relative_display(policy_path, root),
                "sha256": sha256_bytes(policy_data),
            },
            {"path": OBSERVER_ID, "sha256": sha256_file(observer_path)},
            *(
                {"path": path, "sha256": sha256_file(root / path)}
                for path in CONSUMER_SOURCE_PATHS + PACKAGE_REPRODUCTION_PATHS
            ),
        ],
        key=lambda item: item["path"],
    )
    source_commitment = repository_source_commitment(root)
    consumer_input_commitment = []
    if args.source_archive and args.source_archive.is_file():
        consumer_input_commitment.append(
            {
                "path": "source-archive/" + args.source_archive.name,
                "sha256": sha256_file(args.source_archive),
            }
        )
    if args.install_prefix and args.install_prefix.is_dir():
        for path in sorted(
            item for item in args.install_prefix.rglob("*") if item.is_file()
        ):
            consumer_input_commitment.append(
                {
                    "path": "install-prefix/"
                    + path.relative_to(args.install_prefix).as_posix(),
                    "sha256": sha256_file(path),
                }
            )
    commitment_subject = {
        "git": git,
        "inputs": inputs,
        "source_files": source_commitment,
        "targets": sorted(set(args.target)),
        "artifact_digests": sorted(
            item["sha256"]
            for item in artifacts.values()
            if item.get("status") == "observed"
        ),
        "consumer_inputs": consumer_input_commitment,
    }
    invariant_results = {
        "policy_role_is_observer": policy["role"] == "observer_not_abi_authority",
        "artifact_target_matches_build_configuration": (
            requested_targets == [configured_target] if artifacts_requested else True
        ),
        "source_only_build_configuration_declared": (
            artifacts_requested
            or artifact_build_configuration == ARTIFACT_BUILD_CONFIGURATION
        ),
        "unknown_is_not_pass": len(unclassified) == 0,
        "artifact_unknown_is_not_pass": all(
            not isinstance(item.get("unclassified_symbols"), list)
            or not item["unclassified_symbols"]
            for item in artifacts.values()
        ),
        "artifact_observations_complete": (
            all(item.get("status") == "observed" for item in artifacts.values())
            if artifacts_requested
            else all(
                item.get("status") == "not_observed" for item in artifacts.values()
            )
        ),
        "artifact_public_surface_complete": (
            all(
                item.get("source_missing_symbols") == []
                and item.get("unclassified_symbols") == []
                for item in artifacts.values()
            )
            if artifacts_requested
            else True
        ),
        "platform_binding_complete": (
            sum(item["status"] == "observed" for item in platform_rows) == 1
            if artifacts_requested
            else all(item["status"] == "not_observed" for item in platform_rows)
        ),
        "consumer_matrix_complete": (
            all(item["status"] in ("pass", "fail") for item in consumers)
            if args.run_consumers
            else all(item["status"] == "not_observed" for item in consumers)
        ),
        "git_observation_complete": all(
            _field_observed(git[field])
            for field in ("head", "index_sha256", "status_sha256")
        ),
        "projection_unknown_is_not_pass": not projection["unclassified"],
        "projection_cross_map_complete": not projection["missing"]
        and not projection["source_extra"]
        and not projection["extra"]["c"]
        and not projection["extra"]["fortran"],
        "not_observed_has_reason": _not_observed_values_have_reasons(
            [artifacts, platform_rows, consumers, projection, git]
        ),
        "source_site_records_are_not_deduplicated": len(source_declarations)
        == source_counts["declaration_sites"],
    }
    summary = {
        "sources": source_counts,
        "projections": projection_counts,
        "artifacts_observed": sum(
            item.get("status") == "observed" for item in artifacts.values()
        ),
        "platforms_observed": sum(
            item["status"] == "observed" for item in platform_rows
        ),
        "consumer_statuses": {
            status: sum(item["status"] == status for item in consumers)
            for status in ("pass", "fail", "not_observed")
        },
        "invariants_pass": all(invariant_results.values()),
    }
    observation = {
        "schema": {"name": SCHEMA_NAME, "version": SCHEMA_VERSION},
        "observer": {
            "identity": OBSERVER_ID,
            "sha256": sha256_file(observer_path),
            "role": policy["role"],
        },
        "subject": {
            "commitment_sha256": sha256_bytes(canonical_json_bytes(commitment_subject)),
            "inputs": commitment_subject,
        },
        "artifact_build_configuration": artifact_build_configuration,
        "accepted_public_zig_digest_reference": args.public_zig_contract_digest
        if args.public_zig_contract_digest
        else not_observed("digest reference was not supplied"),
        "installed_zig_module_abi": {"exists": False, "policy": "not_introduced"},
        "sources": {
            "declarations": source_declarations,
            "counts": source_counts,
            "unclassified": unclassified,
        },
        "projections": projection,
        "artifacts": artifacts,
        "platforms": platform_rows,
        "consumers": consumers,
        "summary": summary,
        "invariants": invariant_results,
    }
    failed_invariants = sorted(
        name for name, passed in invariant_results.items() if not passed
    )
    if failed_invariants:
        raise ObservationError(
            "observation invariants failed: " + ", ".join(failed_invariants)
        )
    return observation


def validate_observation(value: Any) -> None:
    if not isinstance(value, dict) or value.get("schema") != {
        "name": SCHEMA_NAME,
        "version": SCHEMA_VERSION,
    }:
        raise ObservationError("invalid observation schema")
    if value.get("observer", {}).get("role") != "observer_not_abi_authority":
        raise ObservationError("invalid observer role")
    if value.get("artifact_build_configuration") != ARTIFACT_BUILD_CONFIGURATION:
        raise ObservationError("invalid artifact build configuration")

    def walk(item: Any) -> None:
        if isinstance(item, dict):
            if item.get("status") == "not_observed" and not item.get("reason"):
                raise ObservationError("not_observed value has no reason")
            for child in item.values():
                walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)

    walk(value)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dynamic-library", type=Path)
    parser.add_argument("--static-library", type=Path)
    parser.add_argument("--install-prefix", type=Path)
    parser.add_argument("--source-archive", type=Path)
    parser.add_argument("--target", action="append", default=[])
    parser.add_argument("--public-zig-contract-digest")
    parser.add_argument("--run-consumers", action="store_true")
    parser.add_argument("--source-only", action="store_true",
                        help="classify source without issuing a Git or artifact observation")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    args = parser.parse_args(argv)
    if args.timeout <= 0 or args.timeout > 600:
        parser.error("--timeout must be greater than zero and at most 600 seconds")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if raw_args[:1] == ["--internal-windows-supervisor"]:
        if os.name != "nt" or len(raw_args) < 2:
            return 1
        try:
            if sys.stdin.buffer.read(1) != b"1":
                return 1
            child = subprocess.Popen(raw_args[1:], stdin=subprocess.DEVNULL)
            return child.wait()
        except OSError:
            return 1
    if raw_args[:1] == ["--internal-extract-archive"]:
        if len(raw_args) != 8:
            print(
                "source archive extraction failed: invalid internal arguments",
                file=sys.stderr,
            )
            return 1
        try:
            _extract_tar_contents(
                Path(raw_args[1]),
                Path(raw_args[2]),
                float(raw_args[3]),
                int(raw_args[4]),
                int(raw_args[5]),
                int(raw_args[6]),
                int(raw_args[7]),
            )
            return 0
        except (ObservationError, OSError, ValueError, tarfile.TarError) as exc:
            print(f"source archive extraction failed: {exc}", file=sys.stderr)
            return 1
    try:
        args = parse_args(raw_args)
        if args.source_only:
            observation = source_classification(args)
        else:
            observation = build_observation(args)
            validate_observation(observation)
        output = args.output.resolve()
        if not output.parent.is_dir():
            raise ObservationError("output parent directory does not exist")
        output.write_bytes(canonical_json_bytes(observation))
        return 0 if args.source_only or observation["summary"]["invariants_pass"] else 2
    except (ObservationError, OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"observation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
