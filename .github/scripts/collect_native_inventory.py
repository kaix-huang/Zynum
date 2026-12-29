# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

"""Capture the canonical Zig test-name inventory on a matching GitHub-hosted runner."""

import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile


TARGETS = {
    "aarch64-linux-gnu": (
        "Linux", "ARM64", "aarch64", "env:aarch64-linux-gnu-baseline",
        "enumeration-class:aarch64-linux-gnu-elf",
    ),
    "x86_64-windows-gnu": (
        "Windows", "X64", "AMD64", "env:x86-64-windows-gnu-baseline",
        "enumeration-class:x86-64-windows-gnu-coff",
    ),
}
MODES = ("debug", "safe", "fast")
SOURCE_FILES = (
    "build.zig",
    "tools/check_test_inventory.py",
    "tools/test_inventory.json",
    "tools/test_inventory_runner.zig",
    ".github/scripts/collect_native_inventory.py",
    ".github/workflows/ci.yml",
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha256(path):
    with path.open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def checked_native(target):
    os_name, arch, machine, _, _ = TARGETS[target]
    require(os.environ.get("RUNNER_ENVIRONMENT") == "github-hosted", "Expected hosted runner")
    require(os.environ.get("RUNNER_OS") == os_name and os.environ.get("RUNNER_ARCH") == arch,
            "Hosted runner OS/architecture mismatch")
    require(platform.system() == os_name and platform.machine().upper() == machine.upper(),
            "Python host OS/architecture mismatch")
    require(struct.calcsize("P") == 8, "Native 64-bit Python required")
    if os_name == "Windows":
        process_machine = ctypes.c_ushort()
        native_machine = ctypes.c_ushort()
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        query = kernel.IsWow64Process2
        query.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ushort),
                          ctypes.POINTER(ctypes.c_ushort)]
        query.restype = ctypes.c_int
        require(query(kernel.GetCurrentProcess(), ctypes.byref(process_machine),
                      ctypes.byref(native_machine)) != 0, "Cannot determine native Windows machine")
        require(process_machine.value == 0 and native_machine.value == 0x8664,
                "Windows x86-64 native process required")


def executable(name, root):
    path = shutil.which(name)
    require(path is not None, f"Missing required tool {name}")
    resolved = Path(path).resolve(strict=True)
    require(resolved.is_file() and not resolved.is_relative_to(root),
            f"Required tool {name} must resolve outside the checkout")
    return resolved


def child_environment():
    # Compiler/test subprocesses receive no CI token, Git override, Python
    # startup hook, or GitHub workflow command destination.
    allowed = {
        "PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR",
        "COMSPEC", "PATHEXT", "TMP", "TEMP", "TMPDIR", "APPDATA", "LOCALAPPDATA",
        "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMDATA",
    }
    result = {key: value for key, value in os.environ.items() if key.upper() in allowed}
    result.update({"LC_ALL": "C", "LANG": "C", "PYTHONDONTWRITEBYTECODE": "1"})
    return result


def run(args, root, environment, timeout=180):
    return subprocess.run(args, cwd=root, env=environment, stdin=subprocess.DEVNULL,
                          capture_output=True, timeout=timeout, check=False)


def verify_checkout(git, root, environment, commit):
    actual = run([git, "rev-parse", "HEAD"], root, environment)
    require(actual.returncode == 0 and actual.stdout.strip().decode("ascii") == commit,
            "Checkout HEAD differs from dispatched commit")
    status = run([git, "status", "--porcelain", "--untracked-files=all"], root, environment)
    require(status.returncode == 0 and not status.stdout, "Checkout must remain clean")


def native_binary(path, target):
    with path.open("rb") as source:
        header = source.read(64)
        if target == "aarch64-linux-gnu":
            # ELF64 little-endian AArch64 (e_machine = EM_AARCH64).
            return (len(header) == 64 and header[:6] == b"\x7fELF\x02\x01"
                    and struct.unpack_from("<H", header, 18)[0] == 183)
        # A Windows native runner must execute its own PE32+ AMD64 binaries.
        if len(header) != 64 or header[:2] != b"MZ":
            return False
        source.seek(struct.unpack_from("<I", header, 60)[0])
        pe = source.read(26)
        return (len(pe) == 26 and pe[:4] == b"PE\x00\x00"
                and struct.unpack_from("<H", pe, 4)[0] == 0x8664
                and struct.unpack_from("<H", pe, 24)[0] == 0x20B)


def rows_for_mode(inventory, target, mode):
    _, _, _, environment_id, class_id = TARGETS[target]
    rows = {}
    for row in inventory["test_mode_rows"]:
        if (row["environment_id"] != environment_id
                or row["optimize_mode_id"] != f"mode:{mode}"
                or not row["root_id"].startswith("zig-root:")
                or row["disposition"] != "execute"):
            continue
        name = row["root_id"].removeprefix("zig-root:")
        require(re.fullmatch("[a-z0-9-]+", name) and name not in rows
                and row["enumeration_class_id"] == class_id, "Malformed native inventory row")
        require(row["expectation_state"] in
                {"frozen-compiler-enumeration", "requires-native-enumeration"},
                "Unexpected expectation state")
        rows[name] = row
    require(rows, "No applicable native inventory rows")
    return rows


def protocol_count(data, mode, root_id, class_id):
    head = [
        b"ZYNUM-TEST-INVENTORY-V2",
        f"mode:{mode}".encode("ascii"),
    ]
    for label, value in (("root", root_id), ("class", class_id)):
        encoded = value.encode("ascii")
        head.append(f"{label}:{len(encoded)}:{encoded.hex()}".encode("ascii"))
    lines = data.splitlines()
    if lines[:4] != head or len(lines) < 5:
        return None
    count_field = re.fullmatch(rb"count:([0-9]+)", lines[4])
    if count_field is None:
        return None
    # Compare canonical text first to avoid conversion of unbounded integers.
    count = len(lines) - 5
    if count_field[1] != str(count).encode("ascii"):
        return None
    for index, line in enumerate(lines[5:]):
        match = re.fullmatch(rb"test:([0-9]+):([0-9]+):([0-9a-f]*)", line)
        if match is None or match[1] != str(index).encode("ascii"):
            return None
        if len(match[3]) % 2 or match[2] != str(len(match[3]) // 2).encode("ascii"):
            return None
    return count


def collect_root(binary, row, root, target, mode, environment, raw):
    root_id = row["root_id"]
    _, _, _, environment_id, class_id = TARGETS[target]
    prefix = raw / f"{mode}-{root_id.removeprefix('zig-root:')}"
    digest = sha256(binary)
    result = run([binary, "tools/test_inventory.json", "--inventory-root", root_id,
                  "--inventory-mode", mode, "--inventory-environment", environment_id,
                  "--inventory-class", class_id], root, environment)
    require(sha256(binary) == digest, "Enumeration executable changed during execution")
    count = protocol_count(result.stdout, mode, root_id, class_id)
    # Official enumerators emit only protocol syntax and a single named
    # error. Withhold unexpected arbitrary diagnostic bytes from the artifact.
    safe_stderr = (not result.stderr or
                   re.fullmatch(rb"test inventory runner: [A-Za-z0-9_]+\r?\n", result.stderr))
    stderr = result.stderr if safe_stderr else b"Unexpected diagnostic withheld.\n"
    stdout = result.stdout if count is not None else b""
    prefix.with_suffix(".protocol").write_bytes(stdout)
    prefix.with_suffix(".stderr").write_bytes(stderr)
    prefix.with_suffix(".exit").write_text(f"{result.returncode}\n", encoding="ascii")
    status = "failed"
    if row["expectation_state"] == "frozen-compiler-enumeration":
        if result.returncode == 0 and count is not None and not result.stderr:
            status = "verified"
    elif (result.returncode == 1 and count is not None
          and result.stderr.rstrip(b"\r\n") == b"test inventory runner: NativeEnumerationRequired"):
        status = "pending-observed"
    return {
        "row_id": row["id"], "root_id": root_id, "mode": mode,
        "status": status, "expected_state": row["expectation_state"],
        "binary_sha256": digest, "count": count, "exit": result.returncode,
        "raw_stdout_sha256": hashlib.sha256(result.stdout).hexdigest(),
        "raw_stderr_sha256": hashlib.sha256(result.stderr).hexdigest(),
        "stdout_retained": count is not None or not result.stdout,
        "stderr_retained": bool(safe_stderr),
    }


def unavailable(row, mode, raw, status):
    prefix = raw / f"{mode}-{row['root_id'].removeprefix('zig-root:')}"
    prefix.with_suffix(".protocol").write_bytes(b"")
    prefix.with_suffix(".stderr").write_bytes(b"")
    prefix.with_suffix(".exit").write_text("not-completed\n", encoding="ascii")
    return {"row_id": row["id"], "root_id": row["root_id"], "mode": mode,
            "status": status, "exit": None, "expected_state": row["expectation_state"]}


def collect_mode(zig, root, target, mode, inventory, environment, scratch, raw):
    rows = rows_for_mode(inventory, target, mode)
    cache = scratch / mode
    environment = dict(environment, ZIG_LOCAL_CACHE_DIR=str(cache))
    windows = target == "x86_64-windows-gnu"
    step = "test-inventory-link-windows-native-smoke" if windows else "test-inventory-link"
    args = [zig, "build", "-j1" if windows else "-j2", step,
            f"-Dtarget={target}", "-Dcpu=baseline", f"-Dtest-optimize={mode}",
            "--summary", "failures"]
    if mode != "debug":
        args.append(f"--release={mode}")
    build = run(args, root, environment, timeout=75 * 60)
    # The build output can contain local runner paths. Publish only the
    # exit status and digest, while keeping the enumeration evidence exact.
    report = {
        "mode": mode, "build_exit": build.returncode,
        "build_stdout_sha256": hashlib.sha256(build.stdout).hexdigest(),
        "build_stderr_sha256": hashlib.sha256(build.stderr).hexdigest(),
        "rows": [],
    }
    if build.returncode:
        report["rows"] = [unavailable(row, mode, raw, "not-executed") for row in rows.values()]
        # Preserve simple compiler diagnostics such as undefined symbols.
        # Path-bearing or other unconstrained output stays on the runner.
        simple_errors = re.findall(rb"(?m)^error: [A-Za-z0-9_ .:'(),+-]{1,200}\r?$",
                                  build.stdout + b"\n" + build.stderr)
        report["build_diagnostics"] = [line.rstrip(b"\r").decode("ascii")
                                       for line in simple_errors[:20]]
        if cache.is_dir():
            shutil.rmtree(cache)
        return report
    extension = ".exe" if windows else ""
    for name, row in rows.items():
        candidates = list(cache.rglob(f"inventory-zig-root-{name}{extension}"))
        if len(candidates) != 1 or not candidates[0].is_file() or not native_binary(candidates[0], target):
            report["rows"].append(unavailable(row, mode, raw, "invalid-binary"))
            continue
        try:
            report["rows"].append(collect_root(candidates[0], row, root, target, mode,
                                                environment, raw))
        except (OSError, subprocess.TimeoutExpired):
            report["rows"].append(unavailable(row, mode, raw, "execution-error"))
    shutil.rmtree(cache)
    return report


def collect(root, target, evidence):
    require(os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch", "Manual dispatch required")
    require(target in TARGETS, "Unsupported native collection target")
    checked_native(target)
    require(not Path(sys.executable).resolve().is_relative_to(root),
            "Python must resolve outside the checkout")
    environment = child_environment()
    zig, git = executable("zig", root), executable("git", root)
    commit = os.environ.get("GITHUB_SHA", "")
    require(re.fullmatch("[0-9a-f]{40}", commit), "Invalid dispatched commit")
    verify_checkout(git, root, environment, commit)
    version = run([zig, "version"], root, environment)
    require(version.returncode == 0 and version.stdout.strip() == b"0.17.1",
            "Zig 0.17.1 is required")
    sources = {name: sha256(root / name) for name in SOURCE_FILES}
    inventory = json.loads((root / "tools/test_inventory.json").read_bytes())
    raw = evidence / "raw"
    raw.mkdir()
    write_json(evidence / "metadata.json", {
        "schema": "zynum-native-inventory-capture-v1",
        "commit": commit, "target": target, "cpu": "baseline",
        "runner_os": platform.system(), "runner_arch": platform.machine(),
        "declared_runner_arch": os.environ["RUNNER_ARCH"],
        "zig_version": "0.17.1", "zig_sha256": sha256(zig),
        "native_enumeration_only": True,
        "source_sha256": sources,
    })
    with tempfile.TemporaryDirectory(prefix="zynum-native-", dir=evidence.parent) as temporary:
        scratch = Path(temporary)
        environment["ZIG_GLOBAL_CACHE_DIR"] = str(scratch / "global")
        reports = []
        for mode in MODES:
            try:
                report = collect_mode(zig, root, target, mode, inventory, environment, scratch, raw)
            except subprocess.TimeoutExpired:
                report = {"mode": mode, "build_status": "timeout",
                          "rows": [unavailable(row, mode, raw, "not-executed")
                                   for row in rows_for_mode(inventory, target, mode).values()]}
            reports.append(report)
            write_json(evidence / "modes.json", reports)
            print(f"{target} {mode}: {len(report['rows'])} rows recorded", flush=True)
    verify_checkout(git, root, environment, commit)
    require(sources == {name: sha256(root / name) for name in SOURCE_FILES},
            "Source file changed during enumeration")
    require(all(report.get("build_exit") == 0 and report["rows"]
                and all(row["status"] in {"verified", "pending-observed"} for row in report["rows"])
                for report in reports), "At least one enumeration failed")
    return "captured"


def main():
    root = Path(os.environ["GITHUB_WORKSPACE"]).resolve(strict=True)
    runner_temp = Path(os.environ["RUNNER_TEMP"]).resolve(strict=True)
    require(not runner_temp.is_relative_to(root), "Evidence directory must be outside the checkout")
    evidence = runner_temp / "zynum-native-inventory-evidence"
    evidence.mkdir(exist_ok=False)
    success = False
    status = "Collection interrupted"
    try:
        status = collect(root, os.environ.get("NATIVE_INVENTORY_TARGET", ""), evidence)
        success = True
    except RuntimeError as error:
        # All messages passed to require() describe the failed contract,
        # with no local path, credential, or environment content.
        status = str(error)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        status = f"Collection failed: {type(error).__name__}"
    finally:
        write_json(evidence / "status.json", {"success": success, "status": status})
        files = {path.relative_to(evidence).as_posix(): sha256(path)
                 for path in sorted(evidence.rglob("*")) if path.is_file()}
        write_json(evidence / "sha256.json", files)
    print(status)
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())
