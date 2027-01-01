# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import sys
import tarfile
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[3]
MODULE_PATH = ROOT / "tools/observe_abi_baseline.py"
SPEC = importlib.util.spec_from_file_location("observe_abi_baseline", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("unable to load observer")
observer = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = observer
SPEC.loader.exec_module(observer)
FIXTURES = Path(__file__).with_name("fixtures")
STANDALONE_SOURCE_PACKAGE = (ROOT / "SOURCE-SHA256SUMS").is_file()


def arguments(**overrides: object) -> argparse.Namespace:
    values: dict[str, object] = {
        "root": ROOT,
        "policy": ROOT / "tools/abi_baseline_observation.json",
        "output": Path("unused.json"),
        "dynamic_library": None,
        "static_library": None,
        "install_prefix": None,
        "source_archive": None,
        "target": [],
        "public_zig_contract_digest": None,
        "run_consumers": False,
        "timeout": 1.0,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def policy() -> dict[str, object]:
    return json.loads(
        (ROOT / "tools/abi_baseline_observation.json").read_text(encoding="utf-8")
    )


class PolicyTests(unittest.TestCase):
    def test_historical_artifact_policy_rejects_newer_source_toolchain(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "build.zig.zon"
            manifest.write_text('.{\n    .minimum_zig_version = "0.17.1",\n}\n', encoding="utf-8")
            with self.assertRaisesRegex(observer.ObservationError, "historical Zig 0.16.0"):
                observer.require_artifact_source_toolchain(root)
            manifest.write_text('.{\n    .minimum_zig_version = "0.16.0",\n}\n', encoding="utf-8")
            observer.require_artifact_source_toolchain(root)

    def test_artifact_build_configuration_is_exact(self) -> None:
        value = policy()
        observer.validate_policy(value)
        self.assertEqual(
            observer.ARTIFACT_BUILD_CONFIGURATION, value["artifact_build_configuration"]
        )

    def test_missing_or_wrong_artifact_build_configuration_is_rejected(self) -> None:
        cases = {
            "missing": None,
            "wrong": {
                **observer.ARTIFACT_BUILD_CONFIGURATION,
                "configuration_id": "not-canonical",
            },
        }
        for label, replacement in cases.items():
            with self.subTest(label=label):
                value = policy()
                if replacement is None:
                    value.pop("artifact_build_configuration")
                else:
                    value["artifact_build_configuration"] = replacement
                with self.assertRaisesRegex(
                    observer.ObservationError, "artifact build configuration"
                ):
                    observer.validate_policy(value)

    def test_canonical_command_is_explicit_releasefast_and_path_free(self) -> None:
        command = observer.ARTIFACT_BUILD_CONFIGURATION["command_template"]
        self.assertEqual(
            [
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
            command,
        )
        self.assertFalse(any(Path(argument).is_absolute() for argument in command))
        self.assertNotIn(
            "ReleaseSafe", json.dumps(observer.ARTIFACT_BUILD_CONFIGURATION)
        )

    def test_resolved_configuration_and_build_input_identities_are_exact(self) -> None:
        configuration = observer.ARTIFACT_BUILD_CONFIGURATION
        self.assertEqual(
            {
                "optimize": "ReleaseFast",
                "cpu": "apple_m1",
                "cpu_resolution": "Zig 0.16.0 explicit-target default",
                "strip_debug_info": False,
                "minimum_platform": "13.0",
                "artifact_sdk": "26.4",
                "zig_version": "0.16.0",
            },
            configuration["resolved"],
        )
        self.assertEqual(
            {
                "dynamic_library": "87a6d1418ffc4acad526edf9f21836a937a0456a868ed521cee9c264d5f30c78",
                "static_library": "9c61cd4da525518fd5660ac7b84c3750781ad2ef5ad2e93d364b04421bcf9498",
            },
            configuration["resolved_build_inputs"]["generated_builtin_zig_sha256"],
        )
        encoded = json.dumps(configuration, sort_keys=True)
        self.assertNotIn(
            "e6d6e63d5498623a821935479418bcb52541b36a66f2c87362d5bae9b6f4ae09", encoded
        )

    def test_installed_artifact_provenance_binding_is_exact(self) -> None:
        build_inputs = observer.ARTIFACT_BUILD_CONFIGURATION["resolved_build_inputs"]
        self.assertTrue(build_inputs["matched_across_two_independent_cache_roots"])
        self.assertEqual(
            {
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
            build_inputs["installed_artifact_provenance_binding"],
        )
        self.assertNotIn("installed_artifact_inference_or_verification", build_inputs)
        self.assertEqual(
            {
                "independent_parser": "tools/abi_artifact_parity.py",
                "build_and_verify_cli": "tools/verify_abi_artifact_parity.py",
                "local_receipt_cross_check": True,
            },
            build_inputs["verification_boundary"],
        )

    def test_wrong_static_artifact_provenance_binding_is_rejected(self) -> None:
        value = policy()
        build_inputs = value["artifact_build_configuration"]["resolved_build_inputs"]
        binding = build_inputs["installed_artifact_provenance_binding"][
            "static_library"
        ]
        binding["binding_chain"][1]["via"] = "cache_presence"
        with self.assertRaisesRegex(
            observer.ObservationError, "artifact build configuration"
        ):
            observer.validate_policy(value)

    def test_raw_hash_claim_and_volatility_classes_are_exact(self) -> None:
        raw = observer.ARTIFACT_BUILD_CONFIGURATION["raw_artifacts"]
        self.assertTrue(raw["sha256_retained"])
        self.assertFalse(raw["cross_cache_raw_byte_equality_claimed"])
        self.assertEqual(
            [
                "Mach-O LC_UUID",
                "N_OSO cache path/object mtime",
                "derived adhoc signature",
                "static-object DWARF global-cache path",
            ],
            raw["allowed_volatility_classes"],
        )

    def test_fresh_rebuild_artifact_and_archive_parity_fields_are_exact(self) -> None:
        parity = observer.ARTIFACT_BUILD_CONFIGURATION["fresh_rebuild_parity"]
        self.assertEqual(
            [
                "artifact_metadata",
                "archive_structure",
                "symbol_sets",
                "source_symbol_accounting",
                "generated_build_input_provenance",
            ],
            parity["required_parity_axes"],
        )
        self.assertEqual(
            [
                "format",
                "architecture",
                "platform",
                "minimum_platform",
                "sdk",
                "install_name",
                "dependencies",
                "rpaths",
            ],
            parity["required_artifact_fields"],
        )
        self.assertEqual(
            ["members", "index", "normalized_metadata"],
            parity["required_archive_fields"],
        )

    def test_fresh_rebuild_symbol_and_source_accounting_are_exact(self) -> None:
        parity = observer.ARTIFACT_BUILD_CONFIGURATION["fresh_rebuild_parity"]
        self.assertEqual(
            [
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
                {"scope": "local", "exclude": "STABS", "fields": ["name", "type"]},
            ],
            parity["required_symbol_sets"],
        )
        self.assertEqual(
            ["public", "hidden"], parity["required_source_symbol_accounting"]
        )

    def test_observation_validation_rejects_wrong_build_configuration(self) -> None:
        value = {
            "schema": {
                "name": observer.SCHEMA_NAME,
                "version": observer.SCHEMA_VERSION,
            },
            "observer": {"role": "observer_not_abi_authority"},
            "artifact_build_configuration": {"configuration_id": "not-canonical"},
        }
        with self.assertRaisesRegex(
            observer.ObservationError, "artifact build configuration"
        ):
            observer.validate_observation(value)


class SourceTests(unittest.TestCase):
    def test_real_repository_counts_and_cross_map(self) -> None:
        declarations = observer.scan_repository_exports(ROOT)
        self.assertEqual(
            161,
            sum(
                item["source_path"] == "src/blas/abi/fortran.zig"
                for item in declarations
            ),
        )
        self.assertEqual(
            157,
            sum(
                item["source_path"] == "src/blas/abi/cblas.zig" for item in declarations
            ),
        )
        self.assertEqual(
            8,
            sum(
                item["category"] == "architecture_extension"
                and item["visibility"] == "default"
                for item in declarations
            ),
        )
        self.assertEqual(
            21, sum(item["visibility"] == "hidden" for item in declarations)
        )
        self.assertEqual(0 if STANDALONE_SOURCE_PACKAGE else 140, sum(item["category"] == "separate_checked_interface" for item in declarations))
        self.assertEqual(0 if STANDALONE_SOURCE_PACKAGE else 1, sum(item["category"] == "test_probe" for item in declarations))
        self.assertEqual(
            [{
                "source_path": "src/blas/reference_cache_hook.zig",
                "line": 16,
                "source_target": "releaseWorkerCaches",
                "exported_name": "zynum_internal_reference_release_worker_caches",
                "callconv": "c",
                "visibility": "hidden",
                "declaration_kind": "at_export",
                "category": "internal_bridge",
            }],
            [
                item for item in declarations
                if item["exported_name"] == "zynum_internal_reference_release_worker_caches"
            ],
        )
        public, hidden = observer.artifact_source_symbol_sets(declarations)
        cpu = [item for item in declarations if item["category"] == "separate_cpu_interface"]
        self.assertEqual(30, len(cpu))
        self.assertTrue(all(item["callconv"] == "c" and item["visibility"] == "default" for item in cpu))
        self.assertEqual(
            {(path, name) for path, names in observer.CPU_SOURCE_EXPORTS.items() for name in names},
            {(item["source_path"], item["exported_name"]) for item in cpu},
        )
        device = [item for item in declarations
                  if item["category"] == "separate_device_interface" and item["declaration_kind"] == "at_export"]
        planner = [item for item in declarations
                   if item["category"] == "separate_device_interface" and item["declaration_kind"] == "export_fn"]
        planner_paths = {
            **{name: observer._GEMM_PLANNER_SOURCE for name in (
                "zynum_device_gemm_f32_v1", "zynum_device_gemm_f64_v1",
                "zynum_device_gemm_tn_f64_v1", "zynum_device_gemm_nt_f64_v1",
                "zynum_device_gemm_nt_split_f64_v1",
            )},
            "zynum_device_stencil_f64_v1": observer._STENCIL_PLANNER_SOURCE,
            "zynum_device_stencil_block8_f64_v1": observer._STENCIL_PLANNER_SOURCE,
            "zynum_device_csr_f64_v1": observer._CSR_PLANNER_SOURCE,
            "zynum_device_panel_f64_v1": observer._PANEL_PLANNER_SOURCE,
            "zynum_device_rademacher_f64_v1": observer._PANEL_PLANNER_SOURCE,
            "zynum_device_mix_f64_v1": observer._PANEL_PLANNER_SOURCE,
            "zynum_device_products_f64_v1": observer._PRODUCTS_PLANNER_SOURCE,
            "zynum_device_vector_f64_v1": observer._VECTOR_PLANNER_SOURCE,
        }
        self.assertEqual(0 if STANDALONE_SOURCE_PACKAGE else 13, len(planner))
        self.assertEqual({} if STANDALONE_SOURCE_PACKAGE else planner_paths,
                         {item["exported_name"]: item["source_path"] for item in planner})
        self.assertTrue(all(item["callconv"] == "c" and item["visibility"] == "default" for item in planner))
        self.assertTrue(set(planner_paths).isdisjoint(public | hidden))
        self.assertEqual(67, len(device))
        self.assertEqual(377 if STANDALONE_SOURCE_PACKAGE else 518,
                         len(declarations) - len(device) - len(planner))
        self.assertTrue(all(item["visibility"] == "default" for item in device))
        generated = [item for item in device if item["exported_name"] == "not_observed"]
        self.assertEqual(61, len(generated))
        self.assertEqual(
            [(observer._STENCIL_SOURCE, "kernel.name()")],
            [(item["source_path"], item["name_expression"]) for item in generated
             if item["source_target"] == "Block8(kernel).run"],
        )
        self.assertEqual(
            [("src/gpu/kernels/blas/gemm_tn.zig", "variant.kernel().name"),
             ("src/gpu/kernels/blas/mma.zig", "variant.kernel().name")],
            [(item["source_path"], item["name_expression"]) for item in generated
             if item["source_target"] == "Kernel(variant).entry"],
        )
        self.assertEqual(
            [("src/gpu/kernels/blas/gemv.zig", "tree.symbol(T)")],
            [(item["source_path"], item["name_expression"]) for item in generated
             if item["source_target"] == "RegisterN(T, tree).entry"],
        )
        self.assertIn("name(T, .n_tile32)", {item["name_expression"] for item in generated})
        self.assertIn("name(T, .n_packed)", {item["name_expression"] for item in generated})
        self.assertIn("fft.kernel(f32, 512, .narrow).name", {item["name_expression"] for item in generated})
        self.assertIn(
            (observer._PRODUCTS_SOURCE, "hermitian", "policy.hermitian"),
            {(item["source_path"], item["source_target"], item["name_expression"])
             for item in generated},
        )
        self.assertTrue(all(item["name_expression"] and item["reason"] for item in generated))
        device_names = {item["exported_name"] for item in device if item not in generated}
        self.assertEqual(6, len(device_names))
        self.assertTrue(device_names.isdisjoint(public | hidden))
        self.assertEqual(
            {(path, target, name) for path, sites in observer.DEVICE_EXPORT_SITES.items()
             for target, name in sites},
            {
                (
                    item["source_path"],
                    "&" + item["source_target"],
                    item.get("name_expression", json.dumps(item["exported_name"])),
                )
                for item in device
            },
        )
        names = {item["exported_name"] for item in cpu}
        self.assertTrue(names.isdisjoint(public | hidden))
        spec = importlib.util.spec_from_file_location(
            "_cpu_exports", ROOT / "bindings/cpu/export_names.py"
        )
        sdk = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sdk)
        self.assertEqual(sdk.expected_exports(), names)
        self.assertNotIn("main", public)
        self.assertFalse(any(name.startswith("zynum_checked_") for name in public | hidden))
        self.assertIn("dgemm_", public)
        dynamic_export = next(
            item for item in declarations
            if item["source_path"] == "src/blas/kernels/multiversion/object.zig"
        )
        self.assertEqual("execute", dynamic_export["source_target"])
        self.assertEqual("not_observed", dynamic_export["exported_name"])
        self.assertEqual("options.kernel_entry", dynamic_export["name_expression"])
        self.assertEqual("internal_bridge", dynamic_export["category"])
        self.assertEqual(
            {
                "execute": ('"zynum_internal_panels_" ++ tier', "not_observed", "internal_bridge"),
                "ordered": ('"zynum_internal_ordered_f64_" ++ tier', "not_observed", "internal_bridge"),
                "certify": ('"zynum_internal_certify_f64_" ++ tier', "not_observed", "internal_bridge"),
                "solveQl": ('"zynum_internal_ql_f64_" ++ tier', "not_observed", "internal_bridge"),
                "orderedTn": (None, "zynum_internal_stream_tn_f64_aarch64_sme2", "internal_bridge"),
            },
            {
                item["source_target"]: (item.get("name_expression"), item["exported_name"], item["category"])
                for item in declarations if item["source_path"] == "src/panel_object_root.zig"
            },
        )
        self.assertFalse(
            [item for item in declarations if item["category"] == "unclassified"]
        )

        projection, _, counts = observer.observe_projections(ROOT)
        self.assertEqual(161, counts["manifest_fortran"])
        self.assertEqual(157, counts["manifest_cblas"])
        self.assertEqual(318, counts["c_prototypes"])
        self.assertEqual(161, counts["fortran_procedures"])
        self.assertEqual([], projection["missing"])
        self.assertEqual({"c": [], "fortran": []}, projection["extra"])
        self.assertTrue(
            all(item["manifest_mapping"] for item in projection["cross_reference"])
        )

    def test_gemm_device_exports_reject_changes_to_indirect_bindings(self) -> None:
        plan_path = "src/gpu/plan/gemm.zig"
        aligned_path = "src/gpu/kernels/blas/gemm_aligned.zig"
        warp_path = "src/gpu/kernels/blas/mma_warp.zig"
        tensor_path = "src/gpu/kernels/blas/mma.zig"
        plan = (ROOT / plan_path).read_text(encoding="utf-8")
        aligned = (ROOT / aligned_path).read_text(encoding="utf-8")
        warp = (ROOT / warp_path).read_text(encoding="utf-8")
        tensor = (ROOT / tensor_path).read_text(encoding="utf-8")
        for source, text, old, replacement in (
            (aligned_path, aligned, "Aligned(.f64_aligned, 2)", "Aligned(.f32_aligned, 2)"),
            (aligned_path, aligned, "plan.Variant.f64_aligned.kernel()", "plan.Variant.f32_aligned.kernel()"),
            (aligned_path, aligned, "n: u32, k: u32, lda: u32", "k: u32, n: u32, lda: u32"),
            (aligned_path, aligned, "fn entry(a: [*]allowzero", "fn entry(a: [*]"),
            (warp_path, warp, "plan.Variant.warp_16 })", "plan.Variant.warp_8 })"),
            (warp_path, warp, "&Kernel(tile.rows).entry", "&Kernel(8).entry"),
            (warp_path, warp, "callconv(.nvptx_kernel)", "callconv(.c)"),
            (tensor_path, tensor, "plan.Variant.tensor, ", ""),
            (tensor_path, tensor, "plan.Variant.streamed })", "plan.Variant.tensor })"),
            (tensor_path, tensor, "&Kernel(variant).entry", "&Kernel(.tensor).entry"),
            (tensor_path, tensor, "variant.kernel().name", "plan.Variant.tensor.kernel().name"),
            (tensor_path, tensor, "const tile = variant.kernel().tile;", "const tile = plan.Variant.tensor.kernel().tile;"),
            (tensor_path, tensor, "beta: f64,", "beta: f32,"),
        ):
            with self.subTest(source=source, replacement=replacement):
                self.assertIn(old, text)
                with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                    observer.scan_device_exports(text.replace(old, replacement), source, gemm_plan=plan)

        for source_path, text, old, replacement in (
            (aligned_path, aligned, "zynum_gemm_nn_f32_async_64_32", "changed_f32"),
            (aligned_path, aligned, "zynum_gemm_nn_f64_async_64_32", "changed_f64"),
            (warp_path, warp, "zynum_gemm_nn_f64_mma_8_16", "changed_warp_8"),
            (warp_path, warp, "zynum_gemm_nn_f64_mma_16_16", "changed_warp_16"),
            (warp_path, warp, '"zynum_gemm_nn_f64"', '"zynum_gemm_nn_f64_mma_8_16"'),
            (tensor_path, tensor, '"zynum_gemm_nn_f64_tensor"', '"changed_tensor"'),
            (tensor_path, tensor, '"zynum_gemm_nn_f64_mma_stream_32_32"', '"changed_streamed"'),
            (tensor_path, tensor, ".init(64, 64, 16, 128) }", ".init(64, 64, 16, 64) }"),
            (tensor_path, tensor, ".init(32, 32, 16, 128), .legacy = .tensor", ".init(32, 64, 16, 128), .legacy = .tensor"),
            (tensor_path, tensor, ".init(32, 32, 16, 128), .legacy = .tensor", ".init(32, 32, 16, 128), .legacy = .warp_16"),
        ):
            with self.subTest(symbol=old):
                self.assertIn(old, plan)
                with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                    observer.scan_device_exports(text, source_path, gemm_plan=plan.replace(old, replacement))

        with self.assertRaisesRegex(observer.ObservationError, "missing reviewed GEMM export plan"):
            observer.scan_device_exports(aligned, aligned_path)

    def test_ordered_and_split_device_exports_reject_abi_drift(self) -> None:
        plan = (ROOT / observer._GEMM_PLAN_SOURCE).read_text(encoding="utf-8")
        split = (ROOT / observer._GEMM_SPLIT_PLAN_SOURCE).read_text(encoding="utf-8")
        for source, plan_change, old, replacement in (
            (observer._GEMM_TN_SOURCE, False, "plan.Variant.tn48", "plan.Variant.tn40"),
            (observer._GEMM_TN_SOURCE, False, "variant.kernel().tile", "plan.Variant.tn16.kernel().tile"),
            (observer._GEMM_TN_SOURCE, True, "zynum_gemm_tn_f64_24", "zynum_changed"),
            (observer._GEMM_TN_SOURCE, True, ".tn16 => .{", ".extra => .{ .name = \"extra\" }, .tn16 => .{"),
            (observer._GEMM_NT_SOURCE, False, "plan.Variant.nt.kernel()", "plan.Variant.tn16.kernel()"),
            (observer._GEMM_NT_SOURCE, False, "[*]allowzero const f64", "[*]const f64"),
            (observer._GEMM_NT_SOURCE, True, ".init(2, 2, 64, 32)", ".init(2, 2, 64, 64)"),
            (observer._GEMM_SPLIT_SOURCE, False, "values(Split.Width)", "values(Wrong.Width)"),
            (observer._GEMM_SPLIT_SOURCE, False, "Kernel(width).entry", "Kernel(.w16).entry"),
            (observer._GEMM_SPLIT_SOURCE, False, "tmp: [*]const f64", "tmp: [*]f64"),
            (observer._GEMM_SPLIT_SOURCE, True, "w48 = 48", "w48 = 56"),
            (observer._GEMM_SPLIT_SOURCE, True, "zynum_nt_partials_f64_64", "zynum_changed"),
            (observer._GEMM_SPLIT_SOURCE, True, 'merge = "zynum_nt_merge_f64"', 'merge = "zynum_changed"'),
        ):
            text = (ROOT / source).read_text(encoding="utf-8")
            kwargs = {"gemm_plan": plan, "split_plan": split}
            key = "split_plan" if source == observer._GEMM_SPLIT_SOURCE else "gemm_plan"
            fixture = kwargs[key] if plan_change else text
            self.assertIn(old, fixture)
            if plan_change:
                kwargs[key] = fixture.replace(old, replacement)
            else:
                text = fixture.replace(old, replacement)
            with self.subTest(source=source, replacement=replacement):
                with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                    observer.scan_device_exports(text, source, **kwargs)

    def test_gpu_catalog_rejects_parameter_and_image_drift(self) -> None:
        original = observer._reviewed_text
        for source, old, replacement in (
            ("src/gpu/signature.zig", "self.add(width.name(), split.threads, &.{ u64,",
             "self.add(width.name(), split.threads, &.{ u32,"),
            ("src/gpu/image.zig", "kernels/blas/gemm_nt_split.zig", "kernels/blas/gemm_nt.zig"),
            ("src/gpu/image.zig", "kernels/periodic_stencil.zig", "plan/periodic_stencil.zig"),
            ("src/gpu/image.zig", "kernels/sparse/csr.zig", "plan/csr.zig"),
            ("src/gpu/image.zig", "kernels/blas/column_products.zig", "plan/column_products.zig"),
            ("src/gpu/image.zig", "kernels/blas/panel.zig", "plan/panel.zig"),
            ("src/gpu/signature.zig", "operation.name(), panel.threads, &.{ u64, u64, u32, u32, f64, f64 }",
             "operation.name(), panel.threads, &.{ u64, u64, u32, u32, f32, f64 }"),
            ("src/gpu/signature.zig", "return csr.validPanelLaunch(kernel, grid, args);", "return true;"),
            ("src/gpu/signature.zig", "return products.validPartialLaunch(grid, args);", "return true;"),
            ("src/gpu/signature.zig", "return products.validContiguousLaunch(grid, args);", "return true;"),
            ("src/gpu/signature.zig", "return products.validHermitianLaunch(grid, args);", "return true;"),
            ("src/gpu/signature.zig", "return products.validFinishLaunch(grid, args);", "return true;"),
            ("src/gpu/signature.zig", "return panel.validLaunch(operation, grid, args);", "return true;"),
            ("src/gpu/signature.zig", "return panel.validMixLaunch(variant, grid, args);", "return true;"),
            ("src/gpu/signature.zig", "variant.name(), panel.threads, variant.parameters()",
             "variant.name(), panel.threads, &.{ u64 }"),
            ("src/gpu/signature.zig", "operation.fusedName(), panel.threads, &.{ u64,",
             "operation.fusedName(), panel.threads, &.{ u32,"),
            ("src/gpu/signature.zig", "variant.fusedName(), panel.threads, variant.parameters()",
             "variant.fusedName(), panel.threads, &.{ u64 }"),
            ("src/gpu/signature.zig", "operation.supportsFused() and std.mem.eql",
             "std.mem.eql"),
            ("src/gpu/signature.zig", "variant.supportsFused() and std.mem.eql",
             "std.mem.eql"),
            ("src/gpu/signature.zig", "products.finish, products.threads, &.{ u64, u64, u32, u32 }",
             "products.finish, products.threads, &.{ u64, u64, u64, u32 }"),
            ("src/gpu/signature.zig", "products.partial, products.threads, &.{ u64,",
             "products.partial, products.threads, &.{ u32,"),
            ("src/gpu/signature.zig", "products.contiguous, products.threads, &.{ u64,",
             "products.contiguous, products.threads, &.{ u32,"),
            ("src/gpu/signature.zig", "products.hermitian, products.threads, &.{ u64,",
             "products.hermitian, products.threads, &.{ u32,"),
            ("src/gpu/signature.zig", "std.enums.values(csr.PanelKernel)", ".{csr.PanelKernel.product}"),
            ("src/gpu/signature.zig", "7 => self.add(k.name(), csr.threads, &.{ u64,",
             "7 => self.add(k.name(), csr.threads, &.{ u32,"),
            ("src/gpu/signature.zig", "u32, u32, u32, u32, u32, f64 });", "u32, u32, u32, u32, u32, u64 });"),
            (observer._STENCIL_SOURCE, "std.enums.values(plan.Kernel)", ".{plan.Kernel.fused}"),
            (observer._STENCIL_SOURCE, "output: [*]f64", "output: [*]const f64"),
            (observer._STENCIL_SOURCE, "output: [*]align(16) f64", "output: [*]align(8) f64"),
            (observer._STENCIL_PLAN_SOURCE, "const block8_threads = 128;", "const block8_threads = 256;"),
            (observer._STENCIL_SOURCE, "const per_row = width / kernel.lanes();", "const per_row = width / 2;"),
            (observer._STENCIL_PLAN_SOURCE, ".quad8 => 8,", ".quad8 => 16,"),
            (observer._STENCIL_PLAN_SOURCE, "16 => .quad16,", "16 => .quad32,"),
            (observer._STENCIL_PLAN_SOURCE, '++ "_w32"', '++ "_w16"'),
            (observer._STENCIL_PLAN_SOURCE, "(block8_threads * kernel.lanes())", "(block8_threads * 2)"),
            (observer._STENCIL_PLAN_SOURCE, "if (self == .pair32) 2 else 4", "4"),
            (observer._STENCIL_PLAN_SOURCE, '.quad4 => block8_name ++ "_w4"', '.quad4 => block8_name ++ "_w8"'),
            (observer._STENCIL_PLAN_SOURCE, ".quad4 => 4,", ".quad4 => 8,"),
            (observer._STENCIL_PLAN_SOURCE, "4 => .quad4,", "4 => .quad8,"),
            (observer._STENCIL_PLAN_SOURCE, "    quad4,", "    quad4,\n    pair2,"),
            (observer._STENCIL_PLAN_SOURCE, "4 => .quad4,", "2 => .quad4, 4 => .quad4,"),
            (observer._STENCIL_SOURCE, "if (x >= nx) return;", "if (x > nx) return;"),
            (observer._STENCIL_SOURCE, "const lane = 2 * (thread % per_row);", "const lane = 2 * thread;"),
            (observer._STENCIL_SOURCE, "const base = @as(u64, indices[block]) * 8 * width + lane;",
             "const base = @as(u64, indices[block]) * 8 * 32 + lane;"),
            (observer._STENCIL_SOURCE, "base + j * width + p * gap", "base + j * width + p * 16"),
            (observer._STENCIL_SOURCE, "columns: u32, entries: u32, divisor: f64",
             "columns: u32, entries: u64, divisor: f64"),
            (observer._STENCIL_SOURCE, '@export(&Block8(kernel).run, .{ .name = kernel.name() });', ""),
            ("src/gpu/signature.zig", "kernel.name(), stencil.block8_threads, &.{ u64,",
             "kernel.name(), stencil.block8_threads, &.{ u32,"),
            ("src/gpu/signature.zig", "return stencil.validBlock8KernelLaunch(kernel, grid, args);", "return true;"),
            (observer._STENCIL_PLAN_SOURCE, "pub const fast_order = 6;", "pub const fast_order = 7;"),
            (observer._STENCIL_PLAN_SOURCE, "!scalar.isPositiveFinite(s.divisor)",
             "!(s.divisor > 0) or !std.math.isFinite(s.divisor)"),
            (observer._PANEL_PLAN_SOURCE, "!scalar.isPositiveFinite(magnitude)",
             "!(magnitude > 0) or !std.math.isFinite(magnitude)"),
            (observer._PANEL_PLAN_SOURCE, 'const scalar = @import("scalar.zig");',
             'const scalar = @import("other.zig");'),
            (observer._SCALAR_PLAN_SOURCE, "*const volatile U", "*const U"),
            (observer._SCALAR_PLAN_SOURCE, "const raw = bitsOf(x);", "const raw: u64 = @bitCast(x);"),
            (observer._SCALAR_PLAN_SOURCE, "return raw != 0 and raw <", "return raw <"),
            (observer._SCALAR_PLAN_SOURCE, "raw < @as(u64", "raw <= @as(u64"),
            (observer._STENCIL_PLAN_SOURCE, "values <= std.math.maxInt(u32)", "values <= std.math.maxInt(u64)"),
            (observer._STENCIL_PLAN_SOURCE, "@max(ny, nz) <= std.math.maxInt(u16)", "true"),
            (observer._STENCIL_PLAN_SOURCE, "1 + (nx * s.width - 1) / threads, ny, nz",
             "1 + (nx * s.width - 1) / threads, nz, ny"),
            (observer._STENCIL_PLAN_SOURCE, 'pub const block8_name = "zynum_stencil_f64_chebyshev_block8";',
             'pub const block8_name = "zynum_stencil_f64_other";'),
            (observer._STENCIL_PLAN_SOURCE, "pub const block8_width = 32;", "pub const block8_width = 16;"),
            (observer._STENCIL_PLAN_SOURCE, ".{ 16, 16, 8, 8, 8, 4, 4, 16, 16, 16 }",
             ".{ 8, 16, 8, 8, 8, 4, 4, 16, 16, 16 }"),
            (observer._STENCIL_PLAN_SOURCE, "s.columns < 8 or s.entries == 0", "s.columns == 0"),
            (observer._STENCIL_PLAN_SOURCE, ".operation = .chebyshev,", ".operation = .add,"),
            (observer._STENCIL_PLAN_SOURCE, "@as(u64, s.entries) * 8 * 8", "@as(u64, s.entries) * 8"),
            (observer._STENCIL_PLAN_SOURCE, "base % block8_alignments[i] != 0", "false"),
            (observer._STENCIL_PLAN_SOURCE, "if (i != 1 and (if (base <= output)",
             "if (i == 1 and (if (base <= output)"),
            (observer._STENCIL_PLAN_SOURCE, "++ @tagName(k)", '++ "only_one"'),
            (observer._STENCIL_PLAN_SOURCE, "    separate6,", ""),
            (observer._STENCIL_PLAN_SOURCE, "    fused_neighbors6,", "    renamed6,"),
        ):
            text = original(ROOT, source)
            self.assertIn(old, text)
            changed = text.replace(old, replacement)
            with self.subTest(source=source, replacement=replacement):
                with mock.patch.object(observer, "_reviewed_text", side_effect=lambda root, path:
                                       changed if path == source else original(root, path)):
                    with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                        observer._verify_gpu_catalog(ROOT)

    def test_host_planner_rejects_exports_aliases_and_descriptor_drift(self) -> None:
        if STANDALONE_SOURCE_PACKAGE:
            self.assertFalse((ROOT / observer._GEMM_PLANNER_SOURCE).exists())
            self.assertFalse((ROOT / observer._GEMM_PLANNER_HEADER).exists())
            return
        text = (ROOT / observer._GEMM_PLANNER_SOURCE).read_text(encoding="utf-8")
        header = (ROOT / observer._GEMM_PLANNER_HEADER).read_text(encoding="utf-8")
        provider = observer._planner_header_provider(header, observer._GEMM_PLANNER_HEADER)
        for old, changed in (
            ("build(f64, .tn, d", "build(f64, .nt, d"),
            ("const Desc = c.zynum_device_gemm_desc_v1;", "const Desc = c.zynum_device_gemm_split_plan_v1;"),
            ("invocations: ?[*]align(1) Invocation", "invocations: ?*align(1) Invocation"),
            ("initManifest(partials, width.name()", "initManifest(partials, Split.Width.w16.name()"),
            ("value(d.lda),                      value(d.ldb)", "value(d.ldb), value(d.lda)"),
            ("const Split = plan.Split;", 'const Split = @import("other");'),
            ("const Range = abi.Range;", "const Range = plan.Range;"),
            ("partials.params[2] = param(", "partials.params[1] = param("),
        ):
            self.assertIn(old, text)
            with self.subTest(replacement=changed):
                with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                    observer._scan_gemm_planner(text.replace(old, changed), header, provider)
        for other_text, other_header in (
            (text + "\nexport fn unknown() void {}", header),
            (text + "\nexport threadlocal var unknown: u32 = 0;", header),
            (text, header.replace("#ifdef __cplusplus\n}", "int unreviewed_entry(void);\n#ifdef __cplusplus\n}")),
            (text, header.replace("#ifdef __cplusplus\n}", "extern int unreviewed_data;\n#ifdef __cplusplus\n}")),
            (text + "\n" + text[text.index("export fn zynum_device_gemm_f32_v1"):], header),
            (text, header.replace("partials_call, merge_call", "merge_call, partials_call")),
            (text, header.replace("uint32_t *count", "uint64_t *count")),
        ):
            with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                observer._scan_gemm_planner(other_text, other_header, provider)

    def test_stencil_planner_rejects_exports_aliases_and_descriptor_drift(self) -> None:
        source = ROOT / observer._STENCIL_PLANNER_SOURCE
        if STANDALONE_SOURCE_PACKAGE:
            self.assertFalse(source.exists())
            return
        text = source.read_text(encoding="utf-8")
        header = (ROOT / observer._STENCIL_PLANNER_HEADER).read_text(encoding="utf-8")
        provider = observer._planner_header_provider(header, observer._STENCIL_PLANNER_HEADER)
        constants = f"{provider.upper()}_KERNEL"
        self.assertEqual({observer._STENCIL_PLANNER_SYMBOL, observer._STENCIL_BLOCK8_PLANNER_SYMBOL},
                         {row["exported_name"] for row in observer._scan_stencil_planner(text, header, provider)})
        for old, changed in (
            ("const Desc = c.zynum_device_stencil_desc_v1;", "const Desc = c.zynum_device_gemm_desc_v1;"),
            ('@import("zynum-device-plan").stencil', '@import("zynum-device-plan").gemm'),
            ("invocation: ?*align(1) Invocation", "invocation: ?[*]align(1) Invocation"),
            ("abi.value(d.nx), abi.value(d.ny)", "abi.value(d.ny), abi.value(d.nx)"),
            (f"else c.{constants}_READ_WRITE", f"else c.{constants}_OVERWRITE"),
            ("const Block8Desc = c.zynum_device_stencil_block8_desc_v1;",
             "const Block8Desc = c.zynum_device_stencil_desc_v1;"),
            ("offset_count: usize,", "offset_count: u32,"),
            ("@alignCast(indices.?[0..index_count])", "@alignCast(indices.?[0..offset_count])"),
            ("d.struct_size != @sizeOf(Block8Desc) or d.reserved != 0", "d.struct_size != @sizeOf(Block8Desc)"),
            ("if (range.overlaps(other)) return invalid;", "if (false) return invalid;"),
            ("plan.planBlock8", "plan.plan"),
            ("c.ZYNUM_DEVICE_STENCIL_CHEBYSHEV_BLOCK8, 16", "c.ZYNUM_DEVICE_STENCIL_FUSED, 16"),
            ("plan.block8_threads, c.ZYNUM_DEVICE_STENCIL_CHEBYSHEV_BLOCK8, 16",
             "plan.block8_threads, c.ZYNUM_DEVICE_STENCIL_CHEBYSHEV_BLOCK8, 15"),
            ("abi.param(if (i == 1) c." + constants + "_OVERWRITE else",
             "abi.param(if (i == 0) c." + constants + "_OVERWRITE else"),
            ("abi.buffer(@intCast(i), 0, bytes)", "abi.buffer(@intCast(i), 8, bytes)"),
            ("abi.value(d.columns), abi.value(d.entries)", "abi.value(d.entries), abi.value(d.columns)"),
        ):
            self.assertIn(old, text)
            with self.subTest(replacement=changed):
                with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                    observer._scan_stencil_planner(text.replace(old, changed), header, provider)
        for old, changed in (
            ("uint32_t bindings[5]", "uint32_t bindings[4]"),
            ("double divisor;", "float divisor;"),
            ("#define ZYNUM_DEVICE_STENCIL_CHEBYSHEV_BLOCK8 4u",
             "#define ZYNUM_DEVICE_STENCIL_CHEBYSHEV_BLOCK8 3u"),
            ("#define ZYNUM_DEVICE_STENCIL_BLOCK8_W4_V1 1u",
             "#define ZYNUM_DEVICE_STENCIL_BLOCK8_W4_V1 0u"),
            ("#define ZYNUM_DEVICE_STENCIL_BLOCK8_W4_V1 1u", ""),
            ("#define ZYNUM_DEVICE_STENCIL_BLOCK8_W4_V1 1u",
             "#define ZYNUM_DEVICE_STENCIL_BLOCK8_NARROW_V1 1u"),
            ("width, order, columns, entries, reserved", "width, order, entries, columns, reserved"),
            ("const uint32_t *row_offsets, size_t offset_count", "const uint32_t *row_offsets, uint32_t offset_count"),
            ("const uint32_t *indices, size_t index_count", "uint32_t *indices, size_t index_count"),
            ("#include <stddef.h>", ""),
            (f"{provider}_kernel_invocation_v1 *", f"const {provider}_kernel_invocation_v1 *"),
            ('#ifdef __cplusplus\nextern "C" {', '#ifdef __cplusplus extern "C" {'),
        ):
            self.assertIn(old, header)
            with self.subTest(replacement=changed):
                with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                    observer._scan_stencil_planner(text, header.replace(old, changed), provider)
        with self.assertRaisesRegex(observer.ObservationError, "unreviewed or duplicate planner export"):
            observer._scan_stencil_planner(text + '\ncomptime { @export(&other, .{ .name = "extra" }); }', header, provider)


    def test_csr_planner_rejects_exports_interface_and_range_drift(self) -> None:
        source = ROOT / observer._CSR_PLANNER_SOURCE
        if STANDALONE_SOURCE_PACKAGE:
            self.assertFalse(source.exists())
            return
        text = source.read_text(encoding="utf-8")
        header = (ROOT / observer._CSR_PLANNER_HEADER).read_text(encoding="utf-8")
        provider = observer._planner_header_provider(header, observer._CSR_PLANNER_HEADER)
        constants = f"{provider.upper()}_KERNEL"
        declarations = observer._scan_csr_planner(text, header, provider)
        self.assertEqual([observer._CSR_PLANNER_SYMBOL], [row["exported_name"] for row in declarations])
        self.assertEqual("separate_device_interface", declarations[0]["category"])
        for old, changed in (
            ('@import("zynum-device-plan").csr', '@import("zynum-device-plan").stencil'),
            ("row_offsets: ?[*]align(1) const u32", "row_offsets: ?[*]align(1) const u64"),
            ("index_count: usize", "index_count: u32"),
            ("d.bindings[4]", "d.bindings[3]"),
            ("if (a.overlaps(other)) return invalid;", "if (a.overlaps(other)) continue;"),
            ("c.ZYNUM_DEVICE_CSR_CHEBYSHEV_BLOCK8 => .chebyshev", "c.ZYNUM_DEVICE_CSR_CHEBYSHEV_BLOCK8 => .scaled"),
            ("c.ZYNUM_DEVICE_CSR_CHEBYSHEV_BLOCK8 => 8", "c.ZYNUM_DEVICE_CSR_CHEBYSHEV_BLOCK8 => 1"),
            ("p.kernel.alignment(i)", "8"),
            ("@alignCast(row_offsets.?[0..offset_count])", "@alignCast(indices.?[0..offset_count])"),
            (f"else c.{constants}_READ_WRITE", f"else c.{constants}_OVERWRITE"),
            ("abi.value(d.rows);", "abi.value(d.columns);"),
            ("abi.value(d.width);", "abi.value(d.rows);"),
        ):
            self.assertIn(old, text)
            with self.subTest(replacement=changed):
                with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                    observer._scan_csr_planner(text.replace(old, changed), header, provider)
        for old, changed in (
            ("#include <stddef.h>", ""),
            ("uint32_t bindings[7]", "uint32_t bindings[6]"),
            ("uint64_t offsets[7]", "uint32_t offsets[7]"),
            ("size_t index_count", "uint32_t index_count"),
            ("const uint32_t *indices", "const uint64_t *indices"),
            ("#define ZYNUM_DEVICE_CSR_CHEBYSHEV 4u", "#define ZYNUM_DEVICE_CSR_CHEBYSHEV 3u"),
            ("#define ZYNUM_DEVICE_CSR_ADD_BLOCK8 5u", "#define ZYNUM_DEVICE_CSR_ADD_BLOCK8 3u"),
            (f"{provider}_kernel_invocation_v1 *", f"const {provider}_kernel_invocation_v1 *"),
        ):
            self.assertIn(old, header)
            with self.subTest(replacement=changed):
                with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                    observer._scan_csr_planner(text, header.replace(old, changed), provider)
        with self.assertRaisesRegex(observer.ObservationError, "unreviewed or duplicate planner export"):
            observer._scan_csr_planner(text + '\nexport fn extra() void {}', header, provider)

    def test_csr_panel_image_abi_rejects_mapping_and_parameter_drift(self) -> None:
        text = (ROOT / observer._CSR_SOURCE).read_text(encoding="utf-8")
        plan = (ROOT / observer._CSR_PLAN_SOURCE).read_text(encoding="utf-8")
        observer._verify_csr_panel_exports(text, plan)
        for old, changed in (
            ("offsets: [*]const u32, indices: [*]const u32", "offsets: [*]const u64, indices: [*]const u32"),
            ("bias: [*]const f64, previous: [*]const f64", "previous: [*]const f64, bias: [*]const f64"),
            ("run(offsets, indices, values, x, y, aux, null, rows, width);",
             "run(offsets, indices, values, x, y, null, aux, rows, width);"),
            (".product => @export(&M.product", ".product => @export(&M.recurrence"),
            ("const shared_tile = 32;", "const shared_tile = 16;"),
            ("inline for (0..tile / 8) |step| {", "inline for (0..2) |step| {"),
            ("inline for (0..tile / 16) |step| {", "inline for (0..1) |step| {"),
            ("@intFromPtr(y)) % 16 == 0", "@intFromPtr(y)) % 8 == 0"),
            ("x, y, aux, tid, bid);", "x, y, aux, bid, tid);"),
            ("&M.cooperativeProduct", "&M.cooperativeScaled"),
            ("const tile = 32;", "const tile = 16;"),
            ("if (runtime_width != width) return;", "if (runtime_width == width) return;"),
            ("k += @min(tile, limit - k);", "k += tile;"),

        ):
            self.assertIn(old, text)
            with self.subTest(replacement=changed):
                with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                    observer._verify_csr_panel_exports(text.replace(old, changed), plan)
        for old, changed in (
            ("pub const threads = 128;", "pub const threads = 256;"),
            (".product8, .scaled8 => 8", ".product8, .scaled8 => 4"),
            ("width == 2 or width == 4", "width == 2 or width == 8"),
            ("grid[0] == preferred", "grid[0] >= preferred"),
            ("grid[0] == rows / self.group()", "grid[0] <= rows / self.group()"),
            ("self.group() == 8 and width == 32", "self.group() == 8 and width == 16"),
            ("self.entries / groups >= 16", "self.entries / groups > 16"),
            ("const minimum_terms = 32;", "const minimum_terms = 31;"),
            (".product8_cta32_w8, .scaled8_cta32_w8 => 8", ".product8_cta32_w8, .scaled8_cta32_w8 => 16"),
            ("if (width != w) return null;", "if (width == w) return null;"),

            ("if (self.preferCooperativeGrid(k)) groups", "if (self.preferCooperativeGrid(k)) 1"),
            ("if (!kind.validGrid(rows, width, grid))", "if (false)"),
            (".scaled, .add => 6", ".scaled, .add => 7"),
            ('"zynum_csr_panel_f64_" ++ @tagName(k)', '"zynum_csr_panel_f32_" ++ @tagName(k)'),
            ("(@as(u64, groups) + 1) * 4", "(@as(u64, groups) + 1) * 8"),
            ("@as(u64, self.entries) * k.group() * k.blockColumns() * 8", "@as(u64, self.entries) * 8"),
            (".add_block8, .chebyshev_block8 => 8", ".add_block8, .chebyshev_block8 => 1"),
            ("self.columns / k.blockColumns()", "self.columns"),
            ("@max(1, width / 2)", "@max(1, width / 4)"),
            ("column >= complete_columns", "column > complete_columns"),
        ):
            self.assertIn(old, plan)
            with self.subTest(replacement=changed):
                with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                    observer._verify_csr_panel_exports(text, plan.replace(old, changed))


    def test_products_planner_rejects_sequence_and_abi_drift(self) -> None:
        source = ROOT / observer._PRODUCTS_PLANNER_SOURCE
        if STANDALONE_SOURCE_PACKAGE:
            self.assertFalse(source.exists())
            return
        text = source.read_text(encoding="utf-8")
        header = (ROOT / observer._PRODUCTS_PLANNER_HEADER).read_text(encoding="utf-8")
        provider = observer._planner_header_provider(header, observer._PRODUCTS_PLANNER_HEADER)
        constants = f"{provider.upper()}_KERNEL"
        rows = observer._scan_products_planner(text, header, provider)
        self.assertEqual([observer._PRODUCTS_PLANNER_SYMBOL], [row["exported_name"] for row in rows])
        self.assertEqual("separate_device_interface", rows[0]["category"])
        for old, changed in (
            ('@import("zynum-device-plan").products', '@import("zynum-device-plan").csr'),
            ("manifests: ?[*]align(1) Manifest", "manifests: ?*align(1) Manifest"),
            ("@intFromPtr(manifests), Manifest, 2", "@intFromPtr(manifests), Manifest, 1"),
            ("@intFromPtr(calls), Invocation, 2", "@intFromPtr(calls), Invocation, 1"),
            ("d.bindings[2] != d.bindings[0]", "d.bindings[2] != d.bindings[1]"),
            ("binding == d.bindings[3]", "binding == d.bindings[4]"),
            ("products.plan(d.rows, d.width, d.fields, d.parts, d.weight)",
             "products.plan(d.rows, d.width, d.parts, d.fields, d.weight)"),
            ("&m[0], products.partial", "&m[0], products.finish"),
            ("&m[0], products.contiguous", "&m[0], products.partial"),
            ("&m[0], products.hermitian", "&m[0], products.partial"),
            ("c.ZYNUM_DEVICE_PRODUCTS_HERMITIAN_STRIPED => products.planHermitian",
             "c.ZYNUM_DEVICE_PRODUCTS_HERMITIAN_STRIPED => products.plan"),
            ("products.planHermitian(d.rows, d.width, d.fields, d.parts, d.weight)",
             "products.planHermitian(d.rows, d.width, d.parts, d.fields, d.weight)"),
            ("products.planContiguous(d.rows, d.width, d.fields, d.parts, d.weight)",
             "products.plan(d.rows, d.width, d.fields, d.parts, d.weight)"),
            ("d.bindings[3], 0, plan.scratch_bytes", "d.bindings[4], 0, plan.scratch_bytes"),
            ("d.rows, d.width, d.fields, d.parts", "d.rows, d.width, d.parts, d.fields"),
            ("@bitCast(d.weight)", "@bitCast(@as(f64, 1.0))"),
            (f"else c.{constants}_READ_WRITE", f"else c.{constants}_OVERWRITE"),
            ("call[1].args[0] = call[0].args[3];", "call[1].args[0] = call[0].args[2];"),
            ("d.bindings[4], d.output_offset, plan.output_bytes", "d.bindings[4], 0, plan.output_bytes"),
        ):
            self.assertIn(old, text)
            with self.subTest(replacement=changed):
                with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                    observer._scan_products_planner(text.replace(old, changed), header, provider)
        for old, changed in (
            ("uint32_t bindings[5]", "uint32_t bindings[6]"),
            ("rows, width, fields, parts", "rows, width, parts, fields"),
            ("double weight;", "float weight;"),
            ("uint64_t output_offset", "uint32_t output_offset"),
            ("#define ZYNUM_DEVICE_PRODUCTS_TRIPLE 3u", "#define ZYNUM_DEVICE_PRODUCTS_TRIPLE 2u"),
            ("#define ZYNUM_DEVICE_PRODUCTS_CONTIGUOUS 2u", "#define ZYNUM_DEVICE_PRODUCTS_CONTIGUOUS 1u"),
            ("#define ZYNUM_DEVICE_PRODUCTS_HERMITIAN_STRIPED 3u",
             "#define ZYNUM_DEVICE_PRODUCTS_HERMITIAN_STRIPED 2u"),
            (f"{provider}_kernel_invocation_v1 *", f"const {provider}_kernel_invocation_v1 *"),
        ):
            self.assertIn(old, header)
            with self.subTest(replacement=changed):
                with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                    observer._scan_products_planner(text, header.replace(old, changed), provider)
        with self.assertRaisesRegex(observer.ObservationError, "unreviewed or duplicate planner export"):
            observer._scan_products_planner(text + '\nexport fn extra() void {}', header, provider)

    def test_products_image_rejects_sequence_and_striped_policy_drift(self) -> None:
        text = (ROOT / observer._PRODUCTS_SOURCE).read_text(encoding="utf-8")
        plan = (ROOT / observer._PRODUCTS_PLAN_SOURCE).read_text(encoding="utf-8")
        observer._verify_products_exports(text, plan)
        for old, changed in (
            ("c: [*]const f64, sums: [*]f64", "c: [*]f64, sums: [*]const f64"),
            ("cross += scaled * b[j ^ 1]", "cross += scaled * b[j]"),
            ("fields: u32, parts: u32, weight: f64", "parts: u32, fields: u32, weight: f64"),
            ("width: u32, parts: u32) callconv(.nvptx_kernel)", "parts: u32, width: u32) callconv(.nvptx_kernel)"),
            ("@export(&partial, .{ .name = policy.partial })", "@export(&finish, .{ .name = policy.partial })"),
            ("@export(&contiguous, .{ .name = policy.contiguous })", "@export(&partial, .{ .name = policy.contiguous })"),
            ("@export(&hermitian, .{ .name = policy.hermitian })", "@export(&partial, .{ .name = policy.hermitian })"),
            ("const at = 2 * (block * threads + tid);", "const at = block * threads + tid;"),
            ("const ai = weight * a[i + 1];", "const ai = weight * a[i];"),
            ("const bi = b[i + 1];", "const bi = b[i];"),
            ("const ar = weight * a[i];", "const ar = a[i];"),
            ("real += ar * br + ai * bi;", "real += ar * br - ai * bi;"),
            ("imag += ar * bi - ai * br;", "imag += ar * bi + ai * br;"),
            ("real += ar * br + ai * bi;", "real += @mulAdd(f64, ar, br, ai * bi);"),
            ("sums[at + 1] = imag;", "sums[at + 1] = real;"),
            ("const length = rows / parts;", "const length = rows % parts;"),
            ("var i = @as(u64, part) * length * width + column;", "var i = @as(u64, part) * width + column;"),
            ("while (i < end) : (i += width)", "while (i < end) : (i += stride)"),
            ("@setFloatMode(.strict);", "@setFloatMode(.optimized);"),
            ("direct += (weight * a[i]) * x;", "direct += weight * (a[i] * x);"),
            ("sums[stride + at] = cross;", "sums[stride + at] = square;"),
            (".{ 16, 8, 4, 2, 1 }", ".{ 1, 2, 4, 8, 16 }"),
        ):
            self.assertIn(old, text)
            with self.subTest(replacement=changed):
                with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                    observer._verify_products_exports(text.replace(old, changed), plan)
        for old, changed in (
            ("fields == 2 and width % 4 != 0", "fields == 2 and width % 2 != 0"),
            ('"zynum_column_products_f64"', '"zynum_column_products_f32"'),
            ('"zynum_column_products_contiguous_f64"', '"zynum_column_products_contiguous_f32"'),
            ('"zynum_column_products_hermitian_f64"', '"zynum_column_products_hermitian_f32"'),
            ("if (fields != 1) return error.Unsupported;", "if (fields == 3) return error.Unsupported;"),
            ("if (width % 2 != 0) return error.InvalidShape;", "if (width % 2 == 0) return error.InvalidShape;"),
            ("p.partial_blocks = (parts * (width / 2) + threads - 1) / threads;",
             "p.partial_blocks = (parts * width + threads - 1) / threads;"),
            ("const p = planHermitian(args[4]", "const p = plan(args[4]"),
            ("args[2] == args[0] and validPartialSpans(p, grid, args)", "validPartialSpans(p, grid, args)"),
            ("base % @alignOf(f64) == 0", "base % 4 == 0"),
            ("base <= std.math.maxInt(u64) - bytes", "base <= std.math.maxInt(u64)"),
            ("return if (a <= b) b - a >= a_bytes else a - b >= b_bytes;", "return true;"),
            ("if (rows % parts != 0)", "if (rows % parts == 0)"),
            ("if (fields == 2) return error.Unsupported;", "if (fields == 3) return error.Unsupported;"),
            ("const p = planContiguous(args[4]", "const p = plan(args[4]"),
            ("!disjoint(base, p.panel_bytes, scratch, p.scratch_bytes)", "false"),
            ("pub const threads = 256;", "pub const threads = 128;"),
            ("pub const max_parts = 65536;", "pub const max_parts = 32768;"),
            ("(fields != 1 and fields != 2 and fields != 3)", "(fields != 1 and fields != 2)"),
            (".scratch_bytes = @as(u64, parts) * width * fields * 8",
             ".scratch_bytes = @as(u64, parts) * width * 8"),
            (".output_bytes = width * fields * 8", ".output_bytes = width * 8"),
        ):
            self.assertIn(old, plan)
            with self.subTest(replacement=changed):
                with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                    observer._verify_products_exports(text, plan.replace(old, changed))

    def test_panel_planner_rejects_weight_grant_extent_and_abi_drift(self) -> None:
        source = ROOT / observer._PANEL_PLANNER_SOURCE
        if STANDALONE_SOURCE_PACKAGE:
            self.assertFalse(source.exists())
            return
        text = source.read_text(encoding="utf-8")
        header = (ROOT / observer._PANEL_PLANNER_HEADER).read_text(encoding="utf-8")
        provider = observer._planner_header_provider(header, observer._PANEL_PLANNER_HEADER)
        rows = observer._scan_panel_planner(text, header, provider)
        self.assertEqual([observer._PANEL_PLANNER_SYMBOL, observer._RADEMACHER_PLANNER_SYMBOL, observer._MIX_PLANNER_SYMBOL],
                         [row["exported_name"] for row in rows])
        for old, changed in (
            ('@import("zynum-device-plan").panel', '@import("zynum-device-plan").csr'),
            ("d.bindings[0] == d.bindings[1]", "false"),
            ("d.rows, d.width, d.even, d.odd", "d.rows, d.width, d.odd, d.even"),
            ("d.rows, d.width, d.first_index, d.magnitude", "d.rows, d.width, 0, d.magnitude"),
            ("call.args[5 + i] = abi.value(d.round_xor[i]);", "call.args[5 + i] = abi.value(d.round_xor[0]);"),
            ("call.args[9] = abi.value(@bitCast(d.magnitude));", "call.args[9] = abi.value(0);"),
            ("offset % 8 != 0", "offset % 4 != 0"),
            ("offset > std.math.maxInt(u64) - p.bytes", "false"),
            ("d.offsets[1] + p.bytes > d.output_bytes", "false"),
            ("operation == .scale and (d.offsets[1] != 0 or p.bytes != d.output_bytes)", "false"),
            (f"c.{provider.upper()}_KERNEL_OVERWRITE else c.{provider.upper()}_KERNEL_READ_WRITE",
             f"c.{provider.upper()}_KERNEL_READ_WRITE else c.{provider.upper()}_KERNEL_OVERWRITE"),
            ("call.args[4] = abi.value(@bitCast(d.even));", "call.args[4] = abi.value(@bitCast(d.odd));"),
            ("call.args[5] = abi.value(@bitCast(d.odd));", "call.args[5] = abi.value(@bitCast(d.even));"),
            ('const signature = @import("zynum-device-plan");', 'const signature = @import("other");'),
            ("fused and !operation.supportsFused()", "false"),
            ("fused and !variant.supportsFused()", "false"),
            ("if (fused) abi.initManifest(m, op.fusedName()", "if (fused) abi.initManifest(m, op.name()"),
            ("if (fused) abi.initManifest(m, v.fusedName()", "if (fused) abi.initManifest(m, v.name()"),
            ("d.policy == c.ZYNUM_DEVICE_PANEL_FUSED", "false"),
            ("d.reserved != 0", "false"),
            ("c.ZYNUM_DEVICE_MIX_ASSIGN4 => .assign4", "c.ZYNUM_DEVICE_MIX_ASSIGN4 => .assign"),
            ("panel.mixVariant(operation, d.outputs)", "panel.mixVariant(operation, 1)"),
            ("d.coefficient_offset % @sizeOf(f64) != 0", "false"),
            ("d.coefficient_offset > std.math.maxInt(u64) - bytes", "false"),
            ("else if (d.coefficient_offset != 0)", "else if (false)"),
            ("const reads = variant.readBuffers();", "const reads = variant.buffers();"),
            ("if (variant.overwrites())", "if (!variant.overwrites())"),
            ("if (i < reads) c.", "if (i <= reads) c."),
            ("variant.coefficientBinding() == @as(u32, @intCast(i))", "true"),
            ("offset, panel.mixBufferBytes(variant, p.bytes, @intCast(i))", "offset, p.bytes"),
            ("call.args[buffers + 2] = abi.value(@bitCast(d.weight));",
             "call.args[buffers + 2] = abi.value(0);"),
        ):
            self.assertIn(old, text)
            with self.subTest(replacement=changed):
                with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                    observer._scan_panel_planner(text.replace(old, changed), header, provider)
        for old, changed in (
            ("#define ZYNUM_DEVICE_PANEL_SCALE 1u", "#define ZYNUM_DEVICE_PANEL_SCALE 2u"),
            ("#define ZYNUM_DEVICE_PANEL_SEPARATE 1u", "#define ZYNUM_DEVICE_PANEL_SEPARATE 2u"),
            ("#define ZYNUM_DEVICE_PANEL_FUSED 2u", "#define ZYNUM_DEVICE_PANEL_FUSED 1u"),
            ("double even, odd;", "double odd, even;"),
            ("uint64_t offsets[2], output_bytes;", "uint32_t offsets[2], output_bytes;"),
            ("const zynum_device_panel_desc_v1 *", "const void *"),
            ("#define ZYNUM_DEVICE_MIX_ASSIGN4 5u", "#define ZYNUM_DEVICE_MIX_ASSIGN4 1u"),
            ("#define ZYNUM_DEVICE_MIX_ADD4 6u", "#define ZYNUM_DEVICE_MIX_ADD4 2u"),
            ("uint64_t coefficient_offset;", "uint32_t coefficient_offset;"),
            ("const zynum_device_mix_desc_v1 *", "const void *"),
        ):
            self.assertIn(old, header)
            with self.subTest(replacement=changed):
                with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                    observer._scan_panel_planner(text, header.replace(old, changed), provider)
        with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
            observer._scan_panel_planner(text + "\nexport fn extra() void {}", header, provider)

    def test_panel_image_rejects_parity_arithmetic_and_address_drift(self) -> None:
        text = (ROOT / observer._PANEL_SOURCE).read_text(encoding="utf-8")
        plan = (ROOT / observer._PANEL_PLAN_SOURCE).read_text(encoding="utf-8")
        observer._verify_panel_exports(text, plan)
        for old, changed in (
            ("std.enums.values(policy.Operation)", ".{policy.Operation.scale}"),
            ("even: f64, odd: f64", "even: f32, odd: f64"),
            ("@setFloatMode(.strict)", "@setFloatMode(.optimized)"),
            ("@as(u64, block) * policy.threads + tid", "@as(u64, block) * 32 + tid"),
            ("at >= @as(u64, rows) * width", "at > @as(u64, rows) * width"),
            ("policy.columnWeight(at, width, even, odd)", "policy.columnWeight(at, width, odd, even)"),
            ("if (operation == .scale) 0.0 else y[at]", "y[at]"),
            ("at ^ 1 else at", "at else at"),
            ("if (comptime variant.overwrites()) 0.0 else ys[y][at]", "ys[y][at]"),
            ("inline for (0..inputs) |i|", "inline for (0..inputs) |i| if (i != 0)"),
            ("coefficients[inputs * y + i]", "coefficients[i * outputs + y]"),
            ("policy.mixTerm(sums[y], coefficients[inputs * y + i], x)",
             "@mulAdd(f64, coefficients[inputs * y + i], x, sums[y])"),
            ("policy.fusedMixTerm(sums[y], coefficients[inputs * y + i], x)",
             "policy.mixTerm(sums[y], coefficients[inputs * y + i], x)"),
            ("policy.rademacherBits(prefixes[column], first_index + row,", "policy.rademacherBits(prefixes[0], first_index + row,"),
            ("at - row * width", "at - row"),
            ("policy.fusedUpdate(operation, x[at], previous, weight)",
             "policy.update(operation, x[at], previous, weight)"),
            ("if (operation.supportsFused())", "if (true)"),
            ("if (!variant.supportsFused()) continue;", "if (false) continue;"),
            ("const K = MixKernel(variant, true)", "const K = MixKernel(variant, false)"),
            ("operation.fusedName()", "operation.name()"),
            ("variant.fusedName()", "variant.name()"),
            ("noalias coefficients: [*]const f64", "coefficients: [*]const f64"),
            ("run(.{ x0, x1, x2, x3 }, coefficients", "run(.{ x0, x2, x1, x3 }, coefficients"),
            ("@export(&K.entry4x1, .{ .name = variant.name() })",
             "@export(&K.entry1, .{ .name = variant.name() })"),
            ("policy.square(x[at])", "x[at]"),
            ("policy.addNormsq(x[at], z[at], y[at], weight)", "policy.addNormsq(x[at], x[at], y[at], weight)"),
        ):
            self.assertIn(old, text)
            with self.subTest(replacement=changed):
                with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                    observer._verify_panel_exports(text.replace(old, changed), plan)
        for old, changed in (
            ("pub const threads = 256;", "pub const threads = 128;"),
            ("pub const max_width = 32;", "pub const max_width = 64;"),
            ('"zynum_panel_f64_" ++ @tagName(operation)', '"zynum_panel_f32_" ++ @tagName(operation)'),
            ("(elements - 1) / threads", "elements / threads"),
            ("(index % width) % 2", "index % 2"),
            (".axpy, .swap_axpy => y + product,", ".axpy => @mulAdd(f64, weight, x, y),"),
            ("return self == .scale or self == .axpy;", "return true;"),
            ("return self.mixInputs() != 0;", "return true;"),
            ("first_index > std.math.maxInt(u64) - @as(u64, rows - 1)", "false"),
            ("x = splitMix64(x ^ round)", "x = splitMix64(x +% round)"),
            ("at >> @as(u6, @intCast(@ctz(width)))", "at / 2"),
            ("(1 - (x & 1)) << 63", "(x & 1) << 63"),
            (".scale => @mulAdd(f64, weight, x, 0.0)", ".scale => weight * x"),
            (".axpy => @mulAdd(f64, weight, x, y)", ".axpy => y + weight * x"),
            ("return @mulAdd(f64, coefficient, value, sum);", "return coefficient * value + sum;"),
            ('@tagName(operation) ++ "_fused"',  "@tagName(operation)"),
            ('@tagName(variant) ++ "_fused"',  "@tagName(variant)"),
            ("return (if (x < y) y - x else x - y) >= p.bytes;", "return true;"),
            ("pub const mix_inputs = 8;", "pub const mix_inputs = 4;"),
            (".assign4, .add4 => 4,", ".assign4, .add4 => 8,"),
            (".assign, .assign4, .square => true,", ".assign, .assign4, .square => false,"),
            ("variant.outputs() == outputs", "variant.outputs() >= outputs"),
            ("variant.operation() != .add_normsq and weight != 0.0", "false"),
            ("const product = coefficient * value;", "const product = value;"),
            ("const norm_sq = square(x) + square(z);", "const norm_sq = square(x);"),
            ("@as(u64, variant.outputs()) * variant.mixInputs() * @sizeOf(f64)", "panel_bytes"),
            ("begin < previous.end and previous.begin < spans[i].end", "false"),
            ("begin > std.math.maxInt(u64) - bytes", "false"),
        ):
            self.assertIn(old, plan)
            with self.subTest(replacement=changed):
                with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                    observer._verify_panel_exports(text, plan.replace(old, changed))

    def test_planner_repository_checks_optional_file_set_and_source_commitments(self) -> None:
        sources = (*observer._DEVICE_PLANNER_SOURCES, *observer._DEVICE_PLANNER_HEADERS)
        if STANDALONE_SOURCE_PACKAGE:
            self.assertTrue(all(not (ROOT / source).exists() for source in sources))
            self.assertEqual([], observer._scan_repository_planners(ROOT))
            return
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for source in sources:
                path = root / source
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes((ROOT / source).read_bytes())
            self.assertEqual(13, len(observer._scan_repository_planners(root)))
            self.assertEqual(
                {source: observer.sha256_file(root / source) for source in sources},
                {row["path"]: row["sha256"] for row in observer.repository_source_commitment(root)},
            )
            gemm_header = (root / observer._GEMM_PLANNER_HEADER).read_text(encoding="utf-8")
            provider = observer._planner_header_provider(gemm_header, observer._GEMM_PLANNER_HEADER)
            include = f"#include <{provider}_device_kernel.h>"
            for source, old, changed in (
                (observer._GEMM_PLANNER_HEADER, include, ""),
                (observer._GEMM_PLANNER_HEADER, include, include + "\n#include <other_sdk_device_kernel.h>"),
                (observer._STENCIL_PLANNER_HEADER, include, "#include <other_sdk_device_kernel.h>"),
                (observer._CSR_PLANNER_HEADER, include, "#include <other_sdk_device_kernel.h>"),
                (observer._PANEL_PLANNER_HEADER, include, "#include <other_sdk_device_kernel.h>"),
                (observer._PRODUCTS_PLANNER_HEADER, include, "#include <other_sdk_device_kernel.h>"),
                (observer._VECTOR_PLANNER_HEADER, include, "#include <other_sdk_device_kernel.h>"),
                (observer._DEVICE_PLANNER_ABI, f"c.{provider}_kernel_arg_v1", "c.other_sdk_kernel_arg_v1"),
                (observer._DEVICE_PLANNER_ROOT, '_ = @import("stencil.zig");', ''),
                (observer._DEVICE_PLANNER_ROOT, '_ = @import("csr.zig");', ''),
                (observer._DEVICE_PLANNER_ROOT, '_ = @import("panel.zig");', ''),
                (observer._DEVICE_PLANNER_ROOT, '_ = @import("products.zig");', ''),
                (observer._DEVICE_PLANNER_ABI, 'return a.lo < b.hi and b.lo < a.hi;', 'return false;'),
                (observer._DEVICE_PLANNER_ABI, '.value = offset, .bytes = len', '.value = len, .bytes = offset'),
                (observer._DEVICE_PLANNER_HEADER, '#include "zynum_device_stencil.h"', ''),
                (observer._DEVICE_PLANNER_HEADER, '#include "zynum_device_csr.h"', ''),
                (observer._DEVICE_PLANNER_HEADER, '#include "zynum_device_panel.h"', ''),
                (observer._DEVICE_PLANNER_HEADER, '#include "zynum_device_products.h"', ''),
                (observer._DEVICE_PLANNER_HEADER, '#endif\n', '#endif\nint unreviewed(void);\n'),
            ):
                path = root / source
                original = path.read_text(encoding="utf-8")
                self.assertIn(old, original)
                with self.subTest(source=source, replacement=changed):
                    path.write_text(original.replace(old, changed), encoding="utf-8")
                    with self.assertRaisesRegex(observer.ObservationError, source):
                        observer._scan_repository_planners(root)
                    path.write_text(original, encoding="utf-8")

            extra = root / observer._DEVICE_PLANNER_DIR / "unreviewed.zig"
            extra.write_text("export fn unreviewed() void {}\n", encoding="utf-8")
            with self.assertRaisesRegex(observer.ObservationError, "unreviewed planner sources"):
                observer._scan_repository_planners(root)
            extra.unlink()

            (root / "SOURCE-SHA256SUMS").touch()
            (root / observer._STENCIL_PLANNER_HEADER).unlink()
            with self.assertRaisesRegex(observer.ObservationError, observer._STENCIL_PLANNER_HEADER):
                observer._scan_repository_planners(root)

    def test_source_only_classification_runs_without_git_or_external_commands(self) -> None:
        with mock.patch.object(observer, "run_command", side_effect=AssertionError("subprocess")):
            observation = observer.source_classification(arguments())
        self.assertEqual("zynum.abi-source-classification", observation["schema"]["name"])
        self.assertEqual(318, observation["projection_counts"]["c_prototypes"])
        self.assertEqual([], observation["projections"]["missing"])
        self.assertNotIn("artifact_build_configuration", observation)
        self.assertNotIn("artifacts", observation)
        self.assertNotIn("git", observation)

    def test_source_only_refuses_artifact_inputs_and_missing_sdk_source(self) -> None:
        with self.assertRaisesRegex(observer.ObservationError, "cannot accept artifact"):
            observer.source_classification(arguments(target=["aarch64-macos"]))
        declarations = observer.scan_repository_exports(ROOT)
        first_cpu = next(row for row in declarations if row["category"] == "separate_cpu_interface")
        declarations.remove(first_cpu)
        with (
            mock.patch.object(observer, "scan_repository_exports", return_value=declarations),
            self.assertRaisesRegex(observer.ObservationError, "reviewed set"),
        ):
            observer.source_classification(arguments())

    def test_register_gemv_export_is_specific_to_one_kernel_and_plan(self) -> None:
        path = "src/gpu/kernels/blas/gemv.zig"
        source = (ROOT / path).read_text(encoding="utf-8")
        for token in ("&RegisterN(T, tree).entry", "tree.symbol(T)"):
            with self.subTest(replaced=token):
                with self.assertRaisesRegex(observer.ObservationError, "missing reviewed device"):
                    observer.scan_device_exports(source.replace(token, "other"), path)
        duplicate = '@export(&RegisterN(T, tree).entry, .{ .name = tree.symbol(T) });'
        rows = observer.scan_device_exports(source + "\n" + duplicate, path)
        self.assertEqual("unclassified", rows[-1]["category"])

    def test_synthetic_unknown_default_hidden_and_duplicate_sites(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            source = root / "src"
            source.mkdir()
            (source / "one.zig").write_text(
                textwrap.dedent("""
                pub export fn mystery() callconv(.c) void {}
                fn hiddenTarget() callconv(.c) void {}
                comptime {
                    @export(&hiddenTarget, .{
                        .name = "zynum_internal_duplicate",
                        .visibility = .hidden,
                    });
                }
            """),
                encoding="utf-8",
            )
            (source / "two.zig").write_text(
                textwrap.dedent("""
                fn otherTarget() callconv(.c) void {}
                comptime { @export(&otherTarget, .{ .name = "zynum_internal_duplicate", .visibility = .hidden }); }
            """),
                encoding="utf-8",
            )
            declarations = observer.scan_zig_exports(source, root)
            self.assertEqual(3, len(declarations))
            unknown = next(
                item for item in declarations if item["exported_name"] == "mystery"
            )
            self.assertEqual("default", unknown["visibility"])
            self.assertEqual("unclassified", unknown["category"])
            duplicates = [
                item
                for item in declarations
                if item["exported_name"] == "zynum_internal_duplicate"
            ]
            self.assertEqual(2, len(duplicates))
            self.assertTrue(all(item["visibility"] == "hidden" for item in duplicates))

            (source / "dynamic.zig").write_text(
                "fn execute() callconv(.c) void {}\n"
                "comptime {\n"
                "@export(&execute, .{ .name = options.kernel_entry, .visibility = .hidden });\n"
                "@export(&execute, .{ .name = options.kernel_entry, .visibility = .default });\n"
                "@export(&execute, .{ .name = unknown_name, .visibility = .hidden });\n"
                "}\n",
                encoding="utf-8",
            )
            dynamic = [
                item for item in observer.scan_zig_exports(source, root)
                if item["source_path"] == "src/dynamic.zig"
            ]
            self.assertEqual(3, len(dynamic))
            self.assertEqual("internal_bridge", dynamic[0]["category"])
            self.assertEqual("not_observed", dynamic[0]["exported_name"])
            self.assertEqual("c", dynamic[0]["callconv"])
            self.assertEqual("unclassified", dynamic[1]["category"])
            self.assertEqual("unclassified", dynamic[2]["category"])
            fft = "zynum_fft_execute_v1"
            self.assertEqual("unclassified", observer.classify_symbol(fft, "src/cpu.zig", "default"))
            self.assertEqual("unclassified", observer.classify_symbol(fft + "_extra", "src/cpu_fourier.zig", "default"))
            self.assertEqual("unclassified", observer.classify_symbol(fft, "src/cpu_fourier.zig", "hidden"))
            checked = "zynum_checked_csr_spmm_complex_f64_i64_i32"
            self.assertEqual("separate_checked_interface", observer.classify_symbol(checked, "src/checked/sparse_exports.zig", "default"))
            self.assertEqual("unclassified", observer.classify_symbol(checked, "src/unreviewed.zig", "default"))
            self.assertEqual("unclassified", observer.classify_symbol(checked + "_extra", "src/checked/sparse_exports.zig", "default"))
            self.assertEqual("test_probe", observer.classify_symbol("main", "src/blas/runtime_lifecycle_probe.zig", "default"))
            self.assertEqual("unclassified", observer.classify_symbol("main", "src/unreviewed.zig", "default"))
            unknown["category"] = "unclassified"
            public, _ = observer.artifact_source_symbol_sets([unknown])
            self.assertEqual({"mystery"}, public)


            device_source = source / "gpu"
            device_source.mkdir(parents=True)
            csr = device_source / "kernels/sparse/csr.zig"
            csr.parent.mkdir(parents=True)
            reviewed = '@export(&module.entry, .{ .name = v.name(T) });'
            panel_exports = "\n".join(
                f'@export(&M.{entry}, .{{ .name = k.name() }});'
                for entry in ("product", "withAux", "recurrence", "cooperativeProduct", "cooperativeScaled")
            )
            complete = reviewed + "\n" + panel_exports
            extra = (
                reviewed,
                '@export(&M.withAux, .{ .name = k.name() });',
                '@export(&other, .{ .name = "dgemm_" });',
                '@export(&module.entry, .{ .name = v.name(U) });',
                '@export(&module.entry, .{ .name = v.name(T), .visibility = .hidden });',
            )
            for text in extra:
                with self.subTest(extra_device_export=text):
                    csr.write_text(complete + "\n" + text, encoding="utf-8")
                    rows = observer.scan_zig_exports(device_source, root)
                    self.assertEqual(
                        ["separate_device_interface"] * 6 + ["unclassified"],
                        [row["category"] for row in rows],
                    )
                    self.assertEqual(("v.name(T)", "not_observed"),
                                     (rows[0]["name_expression"], rows[0]["exported_name"]))
                    self.assertEqual("not_observed", rows[-1]["exported_name"])
            for text in (
                "// " + reviewed,
                r'const example = "@export(&module.entry, .{ .name = v.name(T) });";',
                r"\\ " + reviewed,
                '@export(&module.fake, .{ .name = v.name(T) });',
            ):
                with self.subTest(replaced_device_export=text):
                    csr.write_text(text + "\n" + panel_exports, encoding="utf-8")
                    with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                        observer.scan_zig_exports(device_source, root)
            csr.write_text(complete + "\n", encoding="utf-8")
            marker = device_source / "image.zig"
            plain = "export fn zynum_gpu_module_v1() callconv(.nvptx_kernel) void {}"
            marker.write_text(plain + "\n", encoding="utf-8")
            self.assertEqual(6, len(observer.scan_zig_exports(device_source, root)))
            for text in (
                plain + "\n" + plain,
                plain.replace(".nvptx_kernel", ".c"),
                'export fn @"dgemm_"() callconv(.nvptx_kernel) void {}',
                'pub export fn zynum_gpu_module_v1() callconv(.nvptx_kernel) void {}',
                plain + "\nexport threadlocal var unknown: u32 = 0;",
            ):
                with self.subTest(plain_device_export=text):
                    marker.write_text(text + "\n", encoding="utf-8")
                    with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                        observer.scan_zig_exports(device_source, root)
            marker.write_text(plain + "\n", encoding="utf-8")
            (source / "gpu/vulkan.zig").write_text(
                "export fn newKernel() callconv(.spirv_kernel) void {}\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(observer.ObservationError, "unknown_is_not_pass"):
                observer.scan_zig_exports(source, root)

    def test_projection_preserves_type_and_fortran_details(self) -> None:
        projection, _, _ = observer.observe_projections(ROOT)
        cblas = projection["c_headers"]["cblas"]
        self.assertTrue(
            any(
                item["name"] == "zynum_blas_complex_float" and len(item["fields"]) == 2
                for item in cblas["structs"]
            )
        )
        self.assertTrue(
            any(
                item["alias"] == "CBLAS_TRANSPOSE" and len(item["constants"]) == 3
                for item in cblas["enums"]
            )
        )
        procedure = next(
            item
            for item in projection["fortran_module"]["procedures"]
            if item["bind_name"] == "dgemm_"
        )
        self.assertEqual("subroutine", procedure["procedure_kind"])
        self.assertTrue(procedure["imports"])
        self.assertTrue(
            all(item["declaration"] != "not_observed" for item in procedure["params"])
        )
        self.assertTrue(any(item["array"] == "(*)" for item in procedure["params"]))


class MetadataTests(unittest.TestCase):
    def test_architecture_aliases_are_canonical_and_universal_is_preserved(
        self,
    ) -> None:
        self.assertEqual(["arm64"], observer._canonical_architectures("aarch64 arm64"))
        self.assertEqual(["x86_64"], observer._canonical_architectures("x86-64 x86_64"))
        self.assertEqual(
            ["arm64", "x86_64"],
            observer._canonical_architectures("Mach-O universal x86_64 and arm64"),
        )

    def test_object_magic_binds_archive_members_to_platform_formats(self) -> None:
        self.assertEqual(
            ("ELF", "x86_64"),
            observer._detect_object_format(b"\x7fELF\x02\x01" + b"\0" * 12 + b"\x3e\0"),
        )
        self.assertEqual(
            ("ELF", "arm64"),
            observer._detect_object_format(b"\x7fELF\x02\x01" + b"\0" * 12 + b"\xb7\0"),
        )
        self.assertEqual(
            ("Mach-O", "arm64"),
            observer._detect_object_format(b"\xcf\xfa\xed\xfe\x0c\0\0\x01"),
        )
        self.assertEqual(
            ("PE/COFF", "x86_64"), observer._detect_object_format(b"\x64\x86")
        )
        self.assertEqual(
            ("unknown", "not_observed"),
            observer._detect_object_format(b"not-an-object"),
        )

    def test_nm_symbol_fields_are_explicit_or_fail_closed(self) -> None:
        parsed = observer.parse_nm_symbols(
            "00000000 (__TEXT,__text) external _function\n"
            "         (undefined) external _dependency\n"
            "00000010 D _gnu_data\n"
        )
        by_name = {item["name"]: item for item in parsed}
        self.assertEqual("section:__TEXT,__text", by_name["_function"]["type"])
        self.assertEqual("undefined", by_name["_dependency"]["type"])
        self.assertFalse(by_name["_dependency"]["defined"])
        self.assertEqual("D", by_name["_gnu_data"]["type"])
        self.assertTrue(
            all(item["visibility"] in ("default", "hidden", "local") for item in parsed)
        )

    def test_binary_header_detection_is_independent_of_file_description(self) -> None:
        cases = {
            "elf": (
                b"\x7fELF\x02\x01" + b"\0" * 12 + b"\x3e\0",
                ("ELF", "x86_64"),
            ),
            "macho": (b"\xcf\xfa\xed\xfe\x0c\0\0\x01", ("Mach-O", "arm64")),
        }
        for label, (contents, expected) in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as name:
                artifact = Path(name) / "library"
                artifact.write_bytes(contents)
                self.assertEqual(expected, observer._detect_binary_header(artifact))

        for magic in observer.MACHO_FAT_MAGICS:
            with (
                self.subTest(fat_magic=magic.hex()),
                tempfile.TemporaryDirectory() as name,
            ):
                artifact = Path(name) / "library"
                artifact.write_bytes(magic + b"\0" * 64)
                self.assertEqual(
                    ("Mach-O", "not_observed"), observer._detect_format(artifact, "")
                )
                self.assertEqual(
                    ("unknown", "not_observed"),
                    observer._detect_binary_header(artifact),
                )
                self.assertTrue(observer._is_fat_or_universal_macho(artifact, ""))

        with tempfile.TemporaryDirectory() as name:
            artifact = Path(name) / "library.dll"
            contents = bytearray(70)
            contents[:2] = b"MZ"
            contents[60:64] = (64).to_bytes(4, "little")
            contents[64:68] = b"PE\0\0"
            contents[68:70] = (0x8664).to_bytes(2, "little")
            artifact.write_bytes(contents)
            self.assertEqual(
                ("PE/COFF", "x86_64"), observer._detect_binary_header(artifact)
            )

    def test_elf_fixture(self) -> None:
        parsed = observer.parse_elf_metadata(
            (FIXTURES / "elf_readelf.txt").read_text(encoding="utf-8")
        )
        self.assertEqual("libzynum_blas.so.1", parsed["soname"])
        self.assertEqual(["libc.so.6"], parsed["needed"])
        self.assertEqual(["$ORIGIN"], parsed["runpath"])
        self.assertIn("ZYNUM_BLAS_1.0", parsed["symbol_versions"])

    def test_macho_fixture(self) -> None:
        parsed = observer.parse_macho_metadata(
            (FIXTURES / "macho_load_commands.txt").read_text(encoding="utf-8"),
            (FIXTURES / "macho_libraries.txt").read_text(encoding="utf-8"),
        )
        self.assertEqual("@rpath/libzynum_blas.1.dylib", parsed["id"])
        self.assertEqual("1.2.0", parsed["current_version"])
        self.assertEqual("1.0.0", parsed["compatibility_version"])
        self.assertEqual("macOS", parsed["platform"])
        self.assertEqual("13.0", parsed["minimum_platform"])
        self.assertEqual("15.0", parsed["sdk"])
        self.assertEqual(["@loader_path"], parsed["rpath"])
        self.assertEqual(1, len(parsed["dependencies"]))
        self.assertEqual(
            "/usr/lib/libSystem.B.dylib", parsed["dependencies"][0]["name"]
        )

    def test_pe_fixture(self) -> None:
        parsed = observer.parse_pe_metadata(
            (FIXTURES / "pe_objdump.txt").read_text(encoding="utf-8")
        )
        self.assertEqual("zynum_blas.dll", parsed["dll_name"])
        self.assertEqual(["KERNEL32.dll", "ucrtbase.dll"], parsed["imports"])
        self.assertEqual(["ucrtbase.dll"], parsed["crt"])
        self.assertEqual("decorated", parsed["exports"][1]["decoration"])
        self.assertEqual("not_observed", parsed["import_library"]["status"])


class BoundaryTests(unittest.TestCase):
    def test_windows_supervisor_preserves_argv_behind_internal_gate(self) -> None:
        wrapped = observer._windows_supervisor_argv(("tool", "argument with spaces"))
        self.assertEqual(sys.executable, wrapped[0])
        self.assertEqual("--internal-windows-supervisor", wrapped[2])
        self.assertEqual(("tool", "argument with spaces"), wrapped[3:])

    def test_windows_supervisor_is_bound_before_gate_release(self) -> None:
        events: list[str] = []

        class Gate(io.BytesIO):
            def write(self, data: bytes) -> int:
                self.assert_bound()
                events.append("release")
                return super().write(data)

            def flush(self) -> None:
                events.append("flush")
                super().flush()

            def close(self) -> None:
                events.append("close")
                super().close()

            @staticmethod
            def assert_bound() -> None:
                if events != ["bind"]:
                    raise AssertionError(
                        "supervisor gate was released before Job binding"
                    )

        class Process:
            stdin = Gate()

        class Job:
            def __init__(self, _: object) -> None:
                events.append("bind")

            def terminate(self) -> bool:
                return True

            def close(self) -> bool:
                return True

        with mock.patch.object(observer, "_WindowsJob", Job):
            observer._bind_and_release_windows_supervisor(Process())  # type: ignore[arg-type]
        self.assertEqual(["bind", "release", "flush", "close"], events)

    def test_missing_artifact_and_tool_are_observations(self) -> None:
        missing = observer.observe_artifact(
            Path("does-not-exist"), "dynamic", ROOT, set()
        )
        self.assertEqual("not_observed", missing["status"])
        command = observer.run_command(
            ("command-that-cannot-exist-abi-observer",), cwd=ROOT
        )
        self.assertEqual("tool_missing", command.status)

    def test_timeout_and_output_bound(self) -> None:
        timeout = observer.run_command(
            (sys.executable, "-c", "import time; time.sleep(1)"), cwd=ROOT, timeout=0.01
        )
        self.assertEqual("timeout", timeout.status)
        bounded = observer.run_command(
            (sys.executable, "-c", "print('x' * 10000)"), cwd=ROOT, max_output=64
        )
        self.assertEqual(64, len(bounded.stdout))
        self.assertTrue(bounded.stdout_truncated)

    @unittest.skipUnless(os.name == "posix", "POSIX process-group behavior")
    def test_parent_exit_still_cleans_descendant_before_return(self) -> None:
        script = (
            "import subprocess,sys;"
            "subprocess.Popen([sys.executable,'-c','import time;time.sleep(5)']);"
            "raise SystemExit(7)"
        )
        started = time.monotonic()
        result = observer.run_command(
            (sys.executable, "-c", script), cwd=ROOT, timeout=0.2
        )
        elapsed = time.monotonic() - started
        self.assertEqual("exited", result.status)
        self.assertEqual(7, result.exit_code)
        self.assertLess(elapsed, 0.5)

    def test_candidate_runtime_refuses_platform_without_strict_containment(
        self,
    ) -> None:
        with (
            mock.patch.object(observer.os, "name", "posix"),
            mock.patch.object(observer.sys, "platform", "unsupported"),
            mock.patch.object(observer, "run_command") as run,
        ):
            result = observer.run_candidate_executable(
                ("candidate",), cwd=ROOT, timeout=1.0
            )
        self.assertEqual("containment_unavailable", result.status)
        run.assert_not_called()

    @unittest.skipUnless(sys.platform == "darwin", "Darwin runtime sandbox integration")
    def test_darwin_candidate_runtime_denies_escape_and_host_access(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            marker = root / "marker"
            source = root / "sandbox_probe.c"
            helper = root / "sandbox_probe"
            source.write_text(
                textwrap.dedent("""
                #include <arpa/inet.h>
                #include <errno.h>
                #include <fcntl.h>
                #include <netinet/in.h>
                #include <sys/socket.h>
                #include <sys/types.h>
                #include <unistd.h>

                static int denied(void) {
                    return errno == EPERM || errno == EACCES;
                }

                int main(void) {
                    errno = 0;
                    pid_t child = fork();
                    if (child >= 0 || errno != EPERM) return 10;

                    errno = 0;
                    int output = open("marker", O_WRONLY | O_CREAT, 0600);
                    if (output >= 0 || !denied()) return 11;

                    errno = 0;
                    int input = open("/etc/hosts", O_RDONLY);
                    if (input >= 0 || !denied()) return 12;

                    errno = 0;
                    int network = socket(AF_INET, SOCK_STREAM, 0);
                    if (network < 0) return denied() ? 0 : 13;
                    struct sockaddr_in address = {0};
                    address.sin_family = AF_INET;
                    address.sin_port = htons(9);
                    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
                    errno = 0;
                    int connected = connect(network, (struct sockaddr *)&address, sizeof(address));
                    close(network);
                    return connected < 0 && denied() ? 0 : 14;
                }
            """),
                encoding="utf-8",
            )
            compile_result = observer.run_command(
                ("cc", str(source), "-o", str(helper)),
                cwd=root,
                timeout=10.0,
            )
            self.assertTrue(
                observer.command_observed(compile_result),
                compile_result.observation(ROOT, (root,)),
            )
            result = observer.run_candidate_executable(
                (str(helper),),
                cwd=root,
                timeout=2.0,
            )
            self.assertTrue(
                observer.command_observed(result), result.observation(ROOT, (root,))
            )
            self.assertFalse(marker.exists())

    @unittest.skipUnless(sys.platform == "darwin", "Darwin runtime sandbox integration")
    def test_darwin_candidate_runtime_denies_non_allowlisted_file_data(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            result = observer.run_candidate_executable(
                ("/bin/cat", "/etc/hosts"),
                cwd=root,
                timeout=2.0,
            )
        self.assertTrue(observer.command_failed(result))
        self.assertEqual(b"", result.stdout)
        self.assertNotEqual(0, result.exit_code)

    def test_volatile_addresses_are_normalized_before_hashing(self) -> None:
        first = observer.CommandResult(
            ("tool",), "exited", 0, None, b"at 0x1234 in call\n", b"", False, False
        )
        second = observer.CommandResult(
            ("tool",), "exited", 0, None, b"at 0xABCDEF in call\n", b"", False, False
        )
        self.assertEqual(
            first.observation(ROOT)["stdout"], second.observation(ROOT)["stdout"]
        )

    def test_composite_arguments_normalize_transient_paths(self) -> None:
        transient = Path(tempfile.gettempdir()) / "observer-prefix"
        argument = f"-Wl,-rpath,{transient}/lib"
        self.assertEqual(
            "-Wl,-rpath,<temporary>/lib",
            observer.normalized_arg(argument, ROOT, (transient,)),
        )

    @unittest.skipUnless(
        sys.platform == "darwin", "Darwin sandbox profile normalization"
    )
    def test_darwin_sandbox_profile_is_transient_root_deterministic(self) -> None:
        transient_roots = (
            Path("/var/folders/zz/example/T/zynum-abi-observe-fixed"),
            Path("/tmp/zynum-abi-observe-fixed"),
        )
        observed_argv = []
        for transient in transient_roots:
            with self.subTest(transient=transient):
                executable = transient / "consumer-C-shared"
                runtime_root = transient / "runtime"
                profile = observer._darwin_runtime_sandbox_profile(
                    transient,
                    (str(executable),),
                    (runtime_root,),
                    observation_root=ROOT,
                    observation_transient_roots=(transient,),
                )
                for path in {
                    observer._sandbox_path(transient),
                    observer._sandbox_path(transient, resolve=False),
                    observer._sandbox_path(runtime_root),
                    observer._sandbox_path(runtime_root, resolve=False),
                }:
                    self.assertIn(f'(subpath "{path}")', profile)
                for path in {
                    observer._sandbox_path(executable),
                    observer._sandbox_path(executable, resolve=False),
                }:
                    self.assertIn(f'(literal "{path}")', profile)
                self.assertNotIn("<temporary>", profile)
                result = observer.CommandResult(
                    ("sandbox-exec", "-p", profile, str(executable)),
                    "exited",
                    0,
                    None,
                    b"",
                    b"",
                    False,
                    False,
                )
                observed_argv.append(result.observation(ROOT, (transient,))["argv"])
        self.assertEqual(observed_argv[0], observed_argv[1])
        self.assertEqual(4, observed_argv[0][2].count('(subpath "<temporary>'))

    def test_archive_observer_only_uses_read_only_queries(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            archive = Path(name) / "libsample.a"
            archive.write_bytes(b"!<arch>\n")
            seen: list[tuple[str, ...]] = []

            def fake(argv: object, **_: object) -> object:
                command = tuple(argv)  # type: ignore[arg-type]
                seen.append(command)
                stdout = b"object.o\n" if command[:2] == ("ar", "-t") else b""
                return observer.CommandResult(
                    command, "exited", 0, None, stdout, b"", False, False
                )

            with mock.patch.object(observer, "run_command", side_effect=fake):
                result = observer.observe_artifact(archive, "static", ROOT, set())
            self.assertEqual(["object.o"], result["archive"]["members"])
            self.assertIn(("ar", "-t", str(archive)), seen)
            self.assertFalse(
                any(command and command[0] == "ranlib" for command in seen)
            )

    def test_artifact_visibility_matching_and_wrong_kind_are_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            artifact = Path(name) / "wrong.a"
            artifact.write_bytes(b"\xcf\xfa\xed\xfe")

            def fake(argv: object, **_: object) -> object:
                command = tuple(argv)  # type: ignore[arg-type]
                if command[:4] == ("nm", "-g", "-m", str(artifact)):
                    stdout = (
                        b"00000000 (__TEXT,__text) external _public_api\n"
                        b"00000010 (__TEXT,__text) private external _hidden_bridge\n"
                        b"00000020 (__DATA,__data) external ___dso_handle\n"
                    )
                elif command[:2] == ("nm", "-m"):
                    stdout = (
                        b"00000000 (__TEXT,__text) external _public_api\n"
                        b"00000010 (__TEXT,__text) private external _hidden_bridge\n"
                        b"00000020 (__DATA,__data) external ___dso_handle\n"
                    )
                else:
                    stdout = b""
                return observer.CommandResult(
                    command, "exited", 0, None, stdout, b"", False, False
                )

            with mock.patch.object(observer, "run_command", side_effect=fake):
                result = observer.observe_artifact(
                    artifact,
                    "static",
                    ROOT,
                    {"public_api"},
                    {"hidden_bridge"},
                )
            self.assertEqual("failed", result["status"])
            self.assertIn("unexpected Mach-O format", result["reason"])
            self.assertEqual(["public_api"], result["source_matched_symbols"])
            self.assertEqual(["hidden_bridge"], result["hidden_source_matched_symbols"])
            self.assertEqual(["___dso_handle"], result["toolchain_symbols"])
            self.assertEqual([], result["unclassified_symbols"])

    def test_failed_consumers_never_become_pass(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            prefix = Path(name) / "prefix"
            (prefix / "include").mkdir(parents=True)
            (prefix / "lib").mkdir()
            (prefix / "lib/libzynum_blas.a").write_bytes(b"archive")
            failed = observer.CommandResult(
                ("cc",), "exited", 1, None, b"", b"error: failed", False, False
            )
            with mock.patch.object(observer, "run_command", return_value=failed):
                results = observer.run_consumers(ROOT, prefix, None, 1.0)
            self.assertEqual("not_observed", results[0]["status"])
            self.assertTrue(all(item["status"] == "fail" for item in results[1:]))
            self.assertFalse(any(item["status"] == "pass" for item in results))

    def test_installed_consumers_forward_observation_roots_to_runtime_profile(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as name:
            prefix = Path(name) / "prefix"
            (prefix / "include").mkdir(parents=True)
            (prefix / "lib").mkdir()
            (prefix / "lib/libzynum_blas.a").write_bytes(b"archive")

            def fake(argv: object, **_: object) -> object:
                command = tuple(argv)  # type: ignore[arg-type]
                return observer.CommandResult(
                    command, "exited", 0, None, b"", b"", False, False
                )

            executed = observer.CommandResult(
                ("candidate",), "exited", 0, None, b"", b"", False, False
            )
            with (
                mock.patch.object(observer, "run_command", side_effect=fake),
                mock.patch.object(
                    observer, "run_candidate_executable", return_value=executed
                ) as run_candidate,
            ):
                results = observer.run_consumers(ROOT, prefix, None, 1.0)
            self.assertTrue(all(item["status"] == "pass" for item in results[1:]))
            self.assertEqual(6, run_candidate.call_count)
            for call in run_candidate.call_args_list:
                self.assertEqual(ROOT, call.kwargs["observation_root"])
                self.assertIn(
                    prefix,
                    call.kwargs["observation_transient_roots"],
                )

    def test_truncated_successful_consumer_steps_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            prefix = root / "prefix"
            (prefix / "include").mkdir(parents=True)
            (prefix / "lib").mkdir()
            (prefix / "lib/libzynum_blas.a").write_bytes(b"archive")
            archive = root / "source.tar"
            with tarfile.open(archive, "w"):
                pass

            def truncated(argv: object, **_: object) -> object:
                command = tuple(argv)  # type: ignore[arg-type]
                return observer.CommandResult(
                    command, "exited", 0, None, b"output", b"", True, False
                )

            with mock.patch.object(observer, "run_command", side_effect=truncated):
                results = observer.run_consumers(ROOT, prefix, archive, 1.0)
            self.assertTrue(all(item["status"] == "fail" for item in results))
            self.assertFalse(any(item["status"] == "pass" for item in results))

    def test_clean_source_row_runs_the_zig_consumer_example(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            archive = Path(name) / "source.tar"
            with tarfile.open(archive, "w"):
                pass
            seen: list[tuple[str, ...]] = []

            def fake(argv: object, **_: object) -> object:
                command = tuple(argv)  # type: ignore[arg-type]
                seen.append(command)
                return observer.CommandResult(
                    command, "exited", 0, None, b"", b"", False, False
                )

            executed = observer.CommandResult(
                ("candidate",), "exited", 0, None, b"", b"", False, False
            )
            with (
                mock.patch.object(observer, "run_command", side_effect=fake),
                mock.patch.object(
                    observer, "run_candidate_executable", return_value=executed
                ) as run_candidate,
            ):
                results = observer.run_consumers(ROOT, None, archive, 1.0)
            self.assertEqual("pass", results[0]["status"])
            command = next(
                command for command in seen if command[:2] == ("zig", "build-exe")
            )
            self.assertIn("-Mroot=examples/zig/matrix_multiply.zig", command)
            self.assertIn("-mcpu=baseline", command)
            self.assertIn("-Mzynum=src/facades/explicit.zig", command)
            self.assertIn("-Mzynum-core=src/zynum.zig", command)
            self.assertIn("-Mzynum-execution=src/numerics/execution/root.zig", command)
            self.assertIn("-Mzynum-numerics-resources=src/numerics/resources.zig", command)
            self.assertIn("--cache-dir", command)
            self.assertIn("--global-cache-dir", command)
            self.assertFalse(any("build.zig" in argument for argument in command))
            self.assertFalse(results[0]["candidate_build_scripts_executed"])
            run_candidate.assert_called_once()
            self.assertEqual(ROOT, run_candidate.call_args.kwargs["observation_root"])
            observation_transient_roots = run_candidate.call_args.kwargs[
                "observation_transient_roots"
            ]
            self.assertEqual(Path.home(), observation_transient_roots[-1])
            self.assertTrue(
                observation_transient_roots[0].name.startswith("zynum-abi-observe-")
            )

    def test_every_consumer_row_records_runtime_assurance(self) -> None:
        with mock.patch.object(
            observer,
            "_runtime_assurance",
            return_value={"status": "not_observed", "reason": "test"},
        ):
            results = observer.run_consumers(ROOT, None, None, 1.0)
        self.assertEqual(7, len(results))
        self.assertTrue(
            all(
                item["runtime_assurance"]["status"] == "not_observed"
                for item in results
            )
        )
        self.assertTrue(
            all(item["candidate_build_scripts_executed"] is False for item in results)
        )

    def test_archive_extraction_rejects_file_count_size_and_sparse_budgets(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            oversized = root / "oversized.tar"
            with tarfile.open(oversized, "w") as archive:
                payload = b"x" * 32
                member = tarfile.TarInfo("oversized")
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
            destination = root / "oversized-out"
            destination.mkdir()
            with mock.patch.object(observer, "MAX_ARCHIVE_FILE_BYTES", 16):
                with self.assertRaisesRegex(
                    observer.ObservationError, "per-file budget"
                ):
                    observer._safe_extract_tar(oversized, destination, 1.0)
            self.assertEqual([], list(destination.iterdir()))

            crowded = root / "crowded.tar"
            with tarfile.open(crowded, "w") as archive:
                for filename in ("one", "two"):
                    payload = filename.encode()
                    member = tarfile.TarInfo(filename)
                    member.size = len(payload)
                    archive.addfile(member, io.BytesIO(payload))
            destination = root / "crowded-out"
            destination.mkdir()
            with mock.patch.object(observer, "MAX_ARCHIVE_MEMBERS", 1):
                with self.assertRaisesRegex(
                    observer.ObservationError, "member-count budget"
                ):
                    observer._safe_extract_tar(crowded, destination, 1.0)
            self.assertEqual([], list(destination.iterdir()))

            sparse = tarfile.TarInfo("sparse")
            sparse.size = 1
            sparse.pax_headers = {"GNU.sparse.map": "0,1"}
            with self.assertRaisesRegex(observer.ObservationError, "sparse"):
                observer._validate_archive_member(sparse, root, set())

    def test_archive_extraction_rejects_total_ratio_and_time_budgets(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            expanded = root / "expanded.tar"
            with tarfile.open(expanded, "w") as archive:
                for filename in ("one", "two"):
                    payload = b"x" * 8
                    member = tarfile.TarInfo(filename)
                    member.size = len(payload)
                    archive.addfile(member, io.BytesIO(payload))
            destination = root / "expanded-out"
            destination.mkdir()
            with mock.patch.object(observer, "MAX_ARCHIVE_TOTAL_BYTES", 10):
                with self.assertRaisesRegex(
                    observer.ObservationError, "expanded-size budget"
                ):
                    observer._safe_extract_tar(expanded, destination, 1.0)
            self.assertEqual([], list(destination.iterdir()))

            compressed = root / "compressed.tar.gz"
            with tarfile.open(compressed, "w:gz") as archive:
                payload = b"x" * 4096
                member = tarfile.TarInfo("payload")
                member.size = len(payload)
                archive.addfile(member, io.BytesIO(payload))
            destination = root / "compressed-out"
            destination.mkdir()
            with mock.patch.object(observer, "MAX_ARCHIVE_COMPRESSION_RATIO", 1):
                with self.assertRaisesRegex(
                    observer.ObservationError, "compression-ratio budget"
                ):
                    observer._safe_extract_tar(compressed, destination, 1.0)
            self.assertEqual([], list(destination.iterdir()))

            timeout_result = observer.CommandResult(
                (sys.executable,),
                "timeout",
                None,
                9,
                b"",
                b"",
                False,
                False,
                "timeout after 0.1 seconds",
            )
            destination = root / "timeout-out"
            destination.mkdir()
            with mock.patch.object(
                observer, "run_command", return_value=timeout_result
            ) as run:
                with self.assertRaisesRegex(observer.ObservationError, "timeout after"):
                    observer._safe_extract_tar(expanded, destination, 0.1)
            self.assertEqual(0.1, run.call_args.kwargs["timeout"])

            truncated_result = observer.CommandResult(
                (sys.executable,), "exited", 0, None, b"partial", b"", True, False
            )
            destination = root / "truncated-out"
            destination.mkdir()
            with mock.patch.object(
                observer, "run_command", return_value=truncated_result
            ):
                with self.assertRaisesRegex(
                    observer.ObservationError, "source archive extraction failed"
                ):
                    observer._safe_extract_tar(expanded, destination, 0.1)

    def test_platform_matrix_is_fail_closed(self) -> None:
        artifacts = {
            "dynamic": {
                "kind": "dynamic",
                "status": "observed",
                "format": "Mach-O",
                "architecture": "arm64",
                "metadata": {"platform": "macOS"},
            },
            "static": {
                "kind": "static",
                "status": "observed",
                "format": "archive",
                "architecture": "arm64",
                "archive": {
                    "object_formats": ["Mach-O"],
                    "object_architectures": ["arm64"],
                },
            },
        }
        rows = observer.observe_platforms(("aarch64-macos",), artifacts)
        self.assertEqual("observed", rows[0]["status"])
        self.assertTrue(all(item["status"] == "not_observed" for item in rows[1:]))
        mismatch = observer.observe_platforms(("x86_64-linux-gnu",), artifacts)
        self.assertEqual("failed", mismatch[1]["status"])
        artifacts["static"]["architecture"] = "x86_64"
        artifacts["static"]["archive"] = {
            "object_formats": ["Mach-O"],
            "object_architectures": ["x86_64"],
        }
        artifacts["dynamic"] = {
            "kind": "dynamic",
            "status": "observed",
            "format": "ELF",
            "architecture": "x86_64",
            "metadata": {"machine": "Advanced Micro Devices X86-64"},
        }
        wrong_static_format = observer.observe_platforms(
            ("x86_64-linux-gnu",), artifacts
        )
        self.assertEqual("failed", wrong_static_format[1]["status"])

    def test_artifacts_require_one_known_target(self) -> None:
        for targets in (
            ["unknown-target"],
            ["aarch64-macos", "x86_64-linux-gnu"],
            ["aarch64-macos"],
        ):
            with self.subTest(targets=targets):
                with self.assertRaises(observer.ObservationError):
                    observer.build_observation(arguments(target=targets))

    def test_artifact_target_must_match_canonical_build_configuration(self) -> None:
        with self.assertRaisesRegex(
            observer.ObservationError, "canonical artifact build configuration"
        ):
            observer.build_observation(
                arguments(
                    dynamic_library=Path("libzynum_blas.dylib"),
                    static_library=Path("libzynum_blas.a"),
                    target=["x86_64-linux-gnu"],
                )
            )

    def test_missing_symbol_or_metadata_query_marks_artifact_failed(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            artifact = Path(name) / "library.dylib"
            artifact.write_bytes(b"\xcf\xfa\xed\xfe")

            def fake(argv: object, **_: object) -> object:
                command = tuple(argv)  # type: ignore[arg-type]
                if command[0] == "file":
                    return observer.CommandResult(
                        command,
                        "exited",
                        0,
                        None,
                        b"Mach-O 64-bit arm64",
                        b"",
                        False,
                        False,
                    )
                if command[0] == "nm":
                    return observer.CommandResult(
                        command,
                        "exited",
                        0,
                        None,
                        b"0000 (__TEXT,__text) external _public_api\n",
                        b"",
                        False,
                        False,
                    )
                return observer.CommandResult(
                    command, "exited", 1, None, b"", b"query failed", False, False
                )

            with mock.patch.object(observer, "run_command", side_effect=fake):
                result = observer.observe_artifact(
                    artifact, "dynamic", ROOT, {"public_api"}
                )
            self.assertEqual("failed", result["status"])
            self.assertIn("format metadata query failed", result["issues"])

    def test_universal_dynamic_artifact_fails_closed(self) -> None:
        descriptions = (
            (
                b"Mach-O universal binary with 2 architectures: [x86_64] [arm64]",
                ["arm64", "x86_64"],
            ),
            (b"Mach-O universal binary with 2 architectures: [arm64] [ppc64]", "arm64"),
        )
        for description, expected_architecture in descriptions:
            with (
                self.subTest(description=description),
                tempfile.TemporaryDirectory() as name,
            ):
                artifact = Path(name) / "library.dylib"
                artifact.write_bytes(b"\xca\xfe\xba\xbe")

                def fake(argv: object, **_: object) -> object:
                    command = tuple(argv)  # type: ignore[arg-type]
                    if command[0] == "file":
                        stdout = description
                    elif command[:2] == ("otool", "-l"):
                        stdout = (FIXTURES / "macho_load_commands.txt").read_bytes()
                    elif command[:2] == ("otool", "-L"):
                        stdout = (FIXTURES / "macho_libraries.txt").read_bytes()
                    else:
                        stdout = b"0000 (__TEXT,__text) external _public_api\n"
                    return observer.CommandResult(
                        command, "exited", 0, None, stdout, b"", False, False
                    )

                with mock.patch.object(observer, "run_command", side_effect=fake):
                    result = observer.observe_artifact(
                        artifact, "dynamic", ROOT, {"public_api"}
                    )
                self.assertEqual("failed", result["status"])
                self.assertEqual(expected_architecture, result["architecture"])
                self.assertIn(
                    "fat or universal Mach-O artifact is not a single-target observation",
                    result["issues"],
                )
                self.assertFalse(
                    observer._artifact_matches_target(result, "aarch64-macos")
                )

    def test_dynamic_artifact_rejects_file_description_header_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            artifact = Path(name) / "library.dylib"
            artifact.write_bytes(b"\xcf\xfa\xed\xfe\x0c\0\0\x01")

            def fake(argv: object, **_: object) -> object:
                command = tuple(argv)  # type: ignore[arg-type]
                if command[0] == "file":
                    stdout = b"Mach-O 64-bit dynamically linked shared library x86_64"
                elif command[:2] == ("otool", "-l"):
                    stdout = (FIXTURES / "macho_load_commands.txt").read_bytes()
                elif command[:2] == ("otool", "-L"):
                    stdout = (FIXTURES / "macho_libraries.txt").read_bytes()
                else:
                    stdout = b"0000 (__TEXT,__text) external _public_api\n"
                return observer.CommandResult(
                    command, "exited", 0, None, stdout, b"", False, False
                )

            with mock.patch.object(observer, "run_command", side_effect=fake):
                result = observer.observe_artifact(
                    artifact, "dynamic", ROOT, {"public_api"}
                )
            self.assertEqual("failed", result["status"])
            self.assertIn(
                "binary header architecture did not match the file description",
                result["issues"],
            )
            self.assertFalse(observer._artifact_matches_target(result, "aarch64-macos"))

    def test_dynamic_artifact_rejects_unrecognized_symbol_fields(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            artifact = Path(name) / "library.dylib"
            artifact.write_bytes(b"\xcf\xfa\xed\xfe\x0c\0\0\x01")

            def fake(argv: object, **_: object) -> object:
                command = tuple(argv)  # type: ignore[arg-type]
                if command[0] == "file":
                    stdout = b"Mach-O 64-bit dynamically linked shared library arm64"
                elif command[:2] == ("otool", "-l"):
                    stdout = (FIXTURES / "macho_load_commands.txt").read_bytes()
                elif command[:2] == ("otool", "-L"):
                    stdout = (FIXTURES / "macho_libraries.txt").read_bytes()
                else:
                    stdout = b"0000 external _public_api\n"
                return observer.CommandResult(
                    command, "exited", 0, None, stdout, b"", False, False
                )

            with mock.patch.object(observer, "run_command", side_effect=fake):
                result = observer.observe_artifact(
                    artifact, "dynamic", ROOT, {"public_api"}
                )
            self.assertEqual("failed", result["status"])
            self.assertIn(
                "a symbol declaration field was not recognized", result["issues"]
            )
            self.assertFalse(observer._artifact_matches_target(result, "aarch64-macos"))

    def test_dynamic_artifact_rejects_multiple_described_architectures(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            artifact = Path(name) / "library.dylib"
            artifact.write_bytes(b"\xcf\xfa\xed\xfe\x0c\0\0\x01")

            def fake(argv: object, **_: object) -> object:
                command = tuple(argv)  # type: ignore[arg-type]
                if command[0] == "file":
                    stdout = b"Mach-O 64-bit arm64 x86_64"
                elif command[:2] == ("otool", "-l"):
                    stdout = (FIXTURES / "macho_load_commands.txt").read_bytes()
                elif command[:2] == ("otool", "-L"):
                    stdout = (FIXTURES / "macho_libraries.txt").read_bytes()
                else:
                    stdout = b"0000 (__TEXT,__text) external _public_api\n"
                return observer.CommandResult(
                    command, "exited", 0, None, stdout, b"", False, False
                )

            with mock.patch.object(observer, "run_command", side_effect=fake):
                result = observer.observe_artifact(
                    artifact, "dynamic", ROOT, {"public_api"}
                )
            self.assertEqual("failed", result["status"])
            self.assertIn(
                "file description reported multiple architectures", result["issues"]
            )
            self.assertFalse(observer._artifact_matches_target(result, "aarch64-macos"))

    def test_fat_archive_with_unknown_slice_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            artifact = Path(name) / "library.a"
            artifact.write_bytes(b"!<arch>\n")

            def fake(argv: object, **_: object) -> object:
                command = tuple(argv)  # type: ignore[arg-type]
                if command[0] == "file":
                    stdout = b"current ar archive"
                elif command[:2] == ("lipo", "-info"):
                    stdout = (
                        b"Architectures in the fat file: library.a are: arm64 ppc64\n"
                    )
                elif command[:2] == ("ar", "-t"):
                    stdout = b"__.SYMDEF\nobject.o\n"
                elif command[:2] == ("ar", "-p"):
                    stdout = b"\xcf\xfa\xed\xfe\x0c\0\0\x01"
                else:
                    stdout = b"0000 T public_api\n"
                return observer.CommandResult(
                    command, "exited", 0, None, stdout, b"", False, False
                )

            with mock.patch.object(observer, "run_command", side_effect=fake):
                result = observer.observe_artifact(
                    artifact, "static", ROOT, {"public_api"}
                )
            self.assertEqual("failed", result["status"])
            self.assertEqual("arm64", result["architecture"])
            self.assertIn(
                "fat or universal archive is not a single-target observation",
                result["issues"],
            )
            self.assertFalse(observer._artifact_matches_target(result, "aarch64-macos"))

    def test_static_archive_rejects_mixed_unknown_and_duplicate_members(self) -> None:
        def elf(machine: int) -> bytes:
            return b"\x7fELF\x02\x01" + b"\0" * 12 + machine.to_bytes(2, "little")

        cases = {
            "mixed": (b"x86.o\narm.o\n", {"x86.o": elf(62), "arm.o": elf(183)}),
            "unknown": (b"x86.o\nriscv.o\n", {"x86.o": elf(62), "riscv.o": elf(243)}),
            "duplicate": (b"same.o\nsame.o\n", {"same.o": elf(62)}),
        }
        for label, (listing, members) in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as name:
                artifact = Path(name) / "library.a"
                artifact.write_bytes(b"!<arch>\n")

                def fake(argv: object, **_: object) -> object:
                    command = tuple(argv)  # type: ignore[arg-type]
                    if command[0] == "file":
                        return observer.CommandResult(
                            command,
                            "exited",
                            0,
                            None,
                            b"current ar archive",
                            b"",
                            False,
                            False,
                        )
                    if command[:2] == ("lipo", "-info"):
                        return observer.CommandResult(
                            command, "tool_missing", None, None, b"", b"", False, False
                        )
                    if command[:2] == ("ar", "-t"):
                        return observer.CommandResult(
                            command, "exited", 0, None, listing, b"", False, False
                        )
                    if command[:2] == ("ar", "-p"):
                        return observer.CommandResult(
                            command,
                            "exited",
                            0,
                            None,
                            members[command[-1]],
                            b"",
                            False,
                            False,
                        )
                    if command[:2] == ("nm", "--print-armap"):
                        return observer.CommandResult(
                            command,
                            "exited",
                            0,
                            None,
                            b"Archive index:\n",
                            b"",
                            False,
                            False,
                        )
                    stdout = b"0000 T public_api\n"
                    return observer.CommandResult(
                        command, "exited", 0, None, stdout, b"", False, False
                    )

                with mock.patch.object(observer, "run_command", side_effect=fake):
                    result = observer.observe_artifact(
                        artifact, "static", ROOT, {"public_api"}
                    )
                self.assertEqual("failed", result["status"])
                if label == "mixed":
                    self.assertIn(
                        "archive contains multiple object architectures",
                        result["issues"],
                    )
                elif label == "unknown":
                    self.assertIn(
                        "an archive object architecture was not recognized",
                        result["issues"],
                    )
                else:
                    self.assertIn(
                        "archive contains duplicate member names", result["issues"]
                    )

    def test_missing_nm_query_and_failed_artifact_propagate(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            artifact = Path(name) / "library.dylib"
            artifact.write_bytes(b"\xcf\xfa\xed\xfe")

            def fake(argv: object, **_: object) -> object:
                command = tuple(argv)  # type: ignore[arg-type]
                if command[0] == "file":
                    stdout = b"Mach-O 64-bit arm64"
                    return observer.CommandResult(
                        command, "exited", 0, None, stdout, b"", False, False
                    )
                if command[0] == "nm":
                    return observer.CommandResult(
                        command, "exited", 1, None, b"", b"query failed", False, False
                    )
                stdout = (
                    FIXTURES
                    / (
                        "macho_load_commands.txt"
                        if command[1] == "-l"
                        else "macho_libraries.txt"
                    )
                ).read_bytes()
                return observer.CommandResult(
                    command, "exited", 0, None, stdout, b"", False, False
                )

            with mock.patch.object(observer, "run_command", side_effect=fake):
                result = observer.observe_artifact(
                    artifact, "dynamic", ROOT, {"public_api"}
                )
            self.assertEqual("failed", result["status"])
            self.assertIn(
                "complete symbol declarations were not observed", result["issues"]
            )
            self.assertIn("public symbols were not observed", result["issues"])

            failed = {"kind": "dynamic", "status": "failed", "reason": "query failed"}
            missing = {"kind": "static", "status": "failed", "reason": "query failed"}
            with (
                mock.patch.object(
                    observer, "observe_artifact", side_effect=(failed, missing)
                ),
                mock.patch.object(observer, "require_artifact_source_toolchain"),
                self.assertRaisesRegex(
                    observer.ObservationError, "artifact_observations_complete"
                ),
            ):
                observer.build_observation(
                    arguments(
                        dynamic_library=artifact,
                        static_library=artifact,
                        target=["aarch64-macos"],
                    )
                )

    def test_truncated_required_query_and_oversized_archive_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as name:
            dynamic = Path(name) / "library.dylib"
            dynamic.write_bytes(b"\xcf\xfa\xed\xfe")

            def truncated(argv: object, **_: object) -> object:
                command = tuple(argv)  # type: ignore[arg-type]
                if command[0] == "file":
                    return observer.CommandResult(
                        command,
                        "exited",
                        0,
                        None,
                        b"Mach-O 64-bit arm64",
                        b"",
                        False,
                        False,
                    )
                if command[0] == "nm":
                    return observer.CommandResult(
                        command,
                        "exited",
                        0,
                        None,
                        b"0000 external _public_api\n",
                        b"",
                        True,
                        False,
                    )
                fixture = (
                    "macho_load_commands.txt"
                    if command[1] == "-l"
                    else "macho_libraries.txt"
                )
                return observer.CommandResult(
                    command,
                    "exited",
                    0,
                    None,
                    (FIXTURES / fixture).read_bytes(),
                    b"",
                    False,
                    False,
                )

            with mock.patch.object(observer, "run_command", side_effect=truncated):
                result = observer.observe_artifact(
                    dynamic, "dynamic", ROOT, {"public_api"}
                )
            self.assertEqual("failed", result["status"])
            self.assertIn(
                "complete symbol declarations were not observed", result["issues"]
            )

            static = Path(name) / "library.a"
            static.write_bytes(b"!<arch>\n")

            def crowded(argv: object, **_: object) -> object:
                command = tuple(argv)  # type: ignore[arg-type]
                stdout = b""
                if command[0] == "file":
                    stdout = b"current ar archive"
                elif command[:2] == ("lipo", "-info"):
                    stdout = b"Non-fat file: library.a is architecture: arm64"
                elif command[:2] == ("ar", "-t"):
                    stdout = b"__.SYMDEF\none.o\ntwo.o\n"
                elif command[:2] == ("ar", "-p"):
                    stdout = b"\xcf\xfa\xed\xfe\x0c\0\0\x01"
                elif command[0] == "nm":
                    stdout = b"0000 external _public_api\n"
                return observer.CommandResult(
                    command, "exited", 0, None, stdout, b"", False, False
                )

            with (
                mock.patch.object(observer, "MAX_ARTIFACT_ARCHIVE_MEMBERS", 1),
                mock.patch.object(observer, "run_command", side_effect=crowded),
            ):
                result = observer.observe_artifact(
                    static, "static", ROOT, {"public_api"}
                )
            self.assertEqual("failed", result["status"])
            self.assertIn(
                "archive member count exceeded the observation budget", result["issues"]
            )

    def test_unknown_source_classification_raises(self) -> None:
        unknown = [
            {
                "exported_name": "mystery",
                "source_path": "src/mystery.zig",
                "visibility": "default",
                "category": "unclassified",
            }
        ]
        with mock.patch.object(observer, "scan_zig_exports", return_value=unknown):
            with self.assertRaisesRegex(
                observer.ObservationError, "unknown_is_not_pass"
            ):
                observer.build_observation(arguments())

    def test_schema_rejects_reasonless_not_observed(self) -> None:
        value = {
            "schema": {"name": observer.SCHEMA_NAME, "version": 1},
            "observer": {"role": "observer_not_abi_authority"},
            "bad": {"status": "not_observed"},
        }
        with self.assertRaises(observer.ObservationError):
            observer.validate_observation(value)


class GitObservationTests(unittest.TestCase):
    def test_git_observation_uses_one_coherent_repository_identity(self) -> None:
        identity = observer.repository_git.RepositoryGitIdentity(
            revision="1" * 40,
            branch="main",
            detached=False,
            status_bytes=b" M tracked.txt\n?? new.txt\n",
            status_lines=(" M tracked.txt", "?? new.txt"),
            status_sha256="status-digest",
            index_sha256="index-digest",
        )
        repository = mock.Mock()
        repository.observe_identity.return_value = identity
        with (
            mock.patch.object(
                observer.repository_git,
                "open_repository",
                return_value=repository,
            ),
            mock.patch.object(
                observer,
                "run_command",
                side_effect=AssertionError("legacy Git query must not run"),
            ),
        ):
            result = observer.git_observation(ROOT)

        repository.observe_identity.assert_called_once_with(include_index=True)
        self.assertEqual(result["head"], "1" * 40)
        self.assertEqual(result["index_sha256"], "index-digest")
        self.assertEqual(result["status_sha256"], "status-digest")
        self.assertEqual(
            result["status_summary"],
            {"clean": False, "entry_count": 2, "states": {" M": 1, "??": 1}},
        )

    def test_any_git_failure_marks_every_git_fact_not_observed(self) -> None:
        repository = mock.Mock()
        repository.observe_identity.side_effect = (
            observer.repository_git.RepositoryGitCommandError("status observation")
        )
        with mock.patch.object(
            observer.repository_git,
            "open_repository",
            return_value=repository,
        ):
            result = observer.git_observation(ROOT)

        self.assertEqual(
            set(result),
            {"head", "index_sha256", "status_sha256", "status_summary"},
        )
        self.assertTrue(
            all(value["status"] == "not_observed" for value in result.values())
        )
        self.assertNotIn("clean", result["status_summary"])

    def test_repository_without_head_marks_every_git_fact_not_observed(self) -> None:
        repository = mock.Mock()
        repository.observe_identity.return_value = (
            observer.repository_git.RepositoryGitIdentity(
                revision=None,
                branch="main",
                detached=False,
                status_bytes=b"",
                status_lines=(),
                status_sha256="empty-status-digest",
                index_sha256="empty-index-digest",
            )
        )
        with mock.patch.object(
            observer.repository_git,
            "open_repository",
            return_value=repository,
        ):
            result = observer.git_observation(ROOT)

        self.assertTrue(
            all(value["status"] == "not_observed" for value in result.values())
        )
        self.assertNotIn("clean", result["status_summary"])


class DeterminismTests(unittest.TestCase):
    """Source determinism with a coherent test-only Git identity.

    Live repository observation and incomplete Git states are tested separately;
    these tests also run from source archives without inventing production Git.
    """

    def setUp(self) -> None:
        repository = mock.Mock()
        repository.observe_identity.return_value = observer.repository_git.RepositoryGitIdentity(
            revision="1" * 40, branch="determinism-fixture", detached=False,
            status_bytes=b"", status_lines=(),
            status_sha256=observer.sha256_bytes(b""),
            index_sha256=observer.sha256_bytes(b"determinism-fixture-index"),
        )
        patcher = mock.patch.object(observer.repository_git, "open_repository", return_value=repository)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_source_only_observation_is_byte_deterministic(self) -> None:
        first = observer.build_observation(arguments())
        second = observer.build_observation(arguments())
        observer.validate_observation(first)
        self.assertEqual(
            observer.canonical_json_bytes(first), observer.canonical_json_bytes(second)
        )
        self.assertEqual(7, len(first["consumers"]))
        self.assertEqual(
            observer.PLATFORMS, tuple(item["target"] for item in first["platforms"])
        )
        self.assertEqual(
            observer.ARTIFACT_BUILD_CONFIGURATION, first["artifact_build_configuration"]
        )
        self.assertTrue(first["invariants"]["source_only_build_configuration_declared"])
        self.assertTrue(
            first["invariants"]["artifact_target_matches_build_configuration"]
        )
        self.assertEqual([], first["projections"]["source_missing"])
        self.assertEqual([], first["projections"]["source_extra"])
        self.assertTrue(
            all(
                item["source_declarations"]
                for item in first["projections"]["cross_reference"]
            )
        )
        encoded = observer.canonical_json_bytes(first)
        self.assertNotIn(tempfile.gettempdir().encode(), encoded)

    def test_policy_hash_remains_in_the_subject(self) -> None:
        observation = observer.build_observation(arguments())
        policy_path = ROOT / "tools/abi_baseline_observation.json"
        policy_input = next(
            item
            for item in observation["subject"]["inputs"]["inputs"]
            if item["path"] == "tools/abi_baseline_observation.json"
        )
        self.assertEqual(observer.sha256_file(policy_path), policy_input["sha256"])


class CholeskyProductionDeclarationTests(unittest.TestCase):
    def test_relocated_decoder_admission_and_tests_retain_source_commitments(self):
        source_files = {row["path"]: row["sha256"] for row in observer.repository_source_commitment(ROOT)}
        if STANDALONE_SOURCE_PACKAGE:
            for path in ("src/lapack/core/cholesky.zig", "src/lapack/explicit_factorization.zig"):
                self.assertEqual(observer.sha256_file(ROOT / path), source_files[path])
            self.assertFalse(any(path.startswith("interfaces/production/adapters/c/cholesky/") for path in source_files))
            return
        for name in ("decode.zig", "factor_solve.zig", "adapter_test.zig"):
            path = "interfaces/production/adapters/c/cholesky/" + name
            self.assertEqual(observer.sha256_file(ROOT/path), source_files[path])
        self.assertEqual(("src", "interfaces/production/public/c/cholesky"), observer.EXPORT_SOURCE_ROOTS)

    def test_relocated_eight_cholesky_exports_remain_observed_outside_blas_set(self):
        declarations = observer.scan_repository_exports(ROOT)
        cholesky = [row for row in declarations if row["exported_name"].startswith("zynum_checked_cholesky_")]
        if STANDALONE_SOURCE_PACKAGE:
            self.assertEqual([], cholesky)
            self.assertFalse((ROOT / "interfaces/production/public/c/cholesky").exists())
            return
        expected = {"zynum_checked_cholesky_" + operation + "_" + scalar
                    for operation in ("factor", "solve")
                    for scalar in ("f32", "f64", "complex_f32", "complex_f64")}
        self.assertEqual(expected, {row["exported_name"] for row in cholesky})
        self.assertEqual(8, len(cholesky))
        self.assertTrue(all(row["source_path"].startswith("interfaces/production/public/c/cholesky/") for row in cholesky))
        self.assertTrue(all(row["category"] == "separate_checked_interface" for row in cholesky))
        public, hidden = observer.artifact_source_symbol_sets(declarations)
        self.assertTrue(expected.isdisjoint(public | hidden))


if __name__ == "__main__":
    unittest.main()
