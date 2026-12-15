#!/usr/bin/env python3
# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Offline schema/policy regressions using synthetic durations; no worker execution."""
import copy
import csv
import importlib.util
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

def load_tool(name='run_foundation_comparison'):
    modules = Path(__file__).resolve().parents[2] / 'bench' / 'modules'
    spec = importlib.util.spec_from_file_location('module_' + name, modules / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    with mock.patch.object(sys, 'path', [str(modules), *sys.path]):
        spec.loader.exec_module(module)
    return module


c = load_tool()


def dense(backend='zynum', kind='spotrf', uplo='U', changed=0):
    case = dict(kind=kind, m=32, n=32, nrhs=1 if kind.endswith('potrs') else 0, uplo=uplo)
    row = dict(backend={'zynum': 'zynum-checked', 'openblas': 'openblas-lapacke-work-lp64', 'accelerate': 'accelerate-new-lp64'}[backend],
               **case, lda=32, ldb=32, batch_calls=100000, samples=30,
               median_ns=1, p95_ns=1, best_ns=1, scaled_residual=0,
               check='numerics-padding-ok', factor_unused_triangle_modified_max=changed,
               batch_target_met='true', min_batch_ns=100000, sample_ns=';'.join(['1'] * 30))
    return case, row


def output(row, fields, header=False):
    stream = io.StringIO()
    writer = csv.writer(stream)
    if header:
        writer.writerow(fields)
    writer.writerow(row[k] for k in fields)
    return stream.getvalue().encode()


def checked(backend='zynum', kind='spotrf', changed=0):
    case, row = dense(backend, kind, changed=changed)
    return case, c.validate(output(row, c.DENSE), 'lapack', backend, case)


class ControllerTests(unittest.TestCase):
    def test_worker_snapshot_contains_the_build_helpers_it_imports(self):
        builder = load_tool('build')
        snapshot = builder.build_source_snapshot()
        imports = re.findall(rb'@import\("((?:build|bench|tools)/[^"]+\.zig)"\)', snapshot['build.zig'])
        self.assertTrue(imports)
        for raw in imports:
            path = raw.decode()
            self.assertIn(path, snapshot)
            self.assertEqual(snapshot[path], (builder.ROOT / path).read_bytes())

    def test_marker_free_archive_does_not_claim_git_state(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / 'worker.zig').write_text('first')
            with mock.patch.dict(os.environ, {'GIT_DIR': str(root / 'unrelated')}):
                original = c.observe_source(root, ['worker.zig'])
                (root / 'worker.zig').write_text('second')
                changed = c.observe_source(root, ['worker.zig'])
            self.assertEqual(original['kind'], 'archive')
            self.assertIsNone(original['head'])
            self.assertIsNone(original['dirty'])
            self.assertIsNone(original['status_porcelain'])
            self.assertNotEqual(changed['source_sha256'], original['source_sha256'])

    @unittest.skipUnless(shutil.which('git'), 'Git checkout fixture requires Git')
    def test_clean_checkout_binds_revision_and_inspects_dirty_bytes(self):
        environment = {key: value for key, value in os.environ.items()
                       if not key.upper().startswith('GIT_')}
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(os.environ, environment, clear=True):
            root = Path(directory).resolve()

            def git(*args):
                command_env = environment | {
                    'GIT_CONFIG_NOSYSTEM': '1',
                    'GIT_CONFIG_GLOBAL': os.devnull,
                }
                return subprocess.check_output(['git', '-C', str(root), *args], env=command_env)

            git('init', '--quiet')
            (root / 'worker.zig').write_text('first')
            git('add', 'worker.zig')
            git('-c', 'user.email=fixture@example.invalid', '-c', 'user.name=Fixture',
                'commit', '--quiet', '-m', 'fixture')
            clean = c.observe_source(root, ['worker.zig'])
            self.assertEqual(clean['kind'], 'git')
            self.assertEqual(clean['head'], git('rev-parse', 'HEAD').decode().strip())
            self.assertFalse(clean['dirty'])
            (root / 'worker.zig').write_text('second')
            dirty = c.observe_source(root, ['worker.zig'])
            self.assertTrue(dirty['dirty'])
            self.assertNotEqual(clean['source_sha256'], dirty['source_sha256'])

    def test_source_manifest_rejects_path_escape_and_symlink(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            (root / 'worker.zig').write_text('fixture')
            (root / 'alias.zig').symlink_to(root / 'worker.zig')
            for name in ('../worker.zig', str(root / 'worker.zig'), 'alias.zig'):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    c.observe_source(root, [name])

    def test_exact_case_counts_and_repeat_totals(self):
        self.assertEqual([len(c.cases(m, s)) for m, s in [('lapack','small'), ('lapack','full'), ('sparse','small'), ('sparse','full')]], [28,74,72,144])
        self.assertEqual(28*3*6 + 72*2*4, 1080)
        self.assertEqual(74*3*6 + 144*2*4, 2484)

    def test_dense_round_trip(self):
        _, row = checked()
        self.assertEqual(len(row['sample_ns']), 30)
        self.assertEqual(row['factor_unused_triangle_modified_max'], 0)

    def test_fail_closed_corrupted_dense(self):
        case, good = dense()
        for field, value in [('check','checked-ok'), ('samples',29), ('median_ns',2),
                             ('sample_ns','1;2'), ('best_ns','nan'), ('scaled_residual',101),
                             ('batch_target_met','false'), ('min_batch_ns',99999), ('kind','dpotrf')]:
            with self.subTest(field=field):
                row = dict(good, **{field:value})
                with self.assertRaises(ValueError):
                    c.validate(output(row, c.DENSE), 'lapack', 'zynum', case)
        with self.assertRaises(ValueError):
            c.validate(output(good, c.DENSE) * 2, 'lapack', 'zynum', case)

    def test_storage_exception_is_narrow(self):
        checked('accelerate', changed=10)
        checked('accelerate', 'spotrs', changed=10)
        for backend, uplo, changed in [('zynum','U',1), ('openblas','U',1),
                                       ('accelerate','L',1), ('accelerate','U',497), ('accelerate','U',-1)]:
            case, row = dense(backend, uplo=uplo, changed=changed)
            with self.assertRaises(ValueError):
                c.validate(output(row, c.DENSE), 'lapack', backend, case)

    def test_primary_falls_back_for_timed_deviation_only(self):
        records, selected = [], {'lapack': []}
        for index, kind in enumerate(('spotrf', 'spotrs')):
            selected['lapack'].append(dense(kind=kind)[0])
            for backend, duration in [('zynum',10), ('openblas',8), ('accelerate',2)]:
                _, row = checked(backend, kind, changed=1 if backend == 'accelerate' else 0)
                row['median_ns'] = duration
                for repeat in range(6):
                    records.append(dict(module='lapack', case_index=index, backend=backend, repeat=repeat, result=copy.deepcopy(row)))
        rows, summary = c.aggregate(records, selected)
        primary = summary['lapack:primary-fastest-comparator-with-no-observed-timed-storage-violation']
        self.assertEqual(primary['selected_comparator_by_case'], {'lapack-000':'openblas', 'lapack-001':'accelerate'})
        self.assertEqual(primary['cases'], 2)
        self.assertTrue(primary['full_selected_case_set'])
        self.assertEqual(summary['lapack:numerical-output-only:fastest-comparator']['geometric_mean_speedup'], .2)
        self.assertEqual(sum(row['timed_factor_storage_deviation'] for row in rows), 1)
        self.assertEqual(sum(row['untimed_factor_setup_storage_deviation'] for row in rows), 1)
        with self.assertRaises(ValueError):
            c.aggregate(records[:-1], selected)

    def test_sparse_schema_and_actual_index_layout(self):
        case = c.cases('sparse','small')[0]
        row = dict(case, backend='accelerate', nnz=1000,
                   setup_kind='index_alloc_convert_64offset_32column', setup_ns=1,
                   execution_kind='public_SparseMultiply_borrowed_adapter', samples=30,
                   batch_calls=100000, min_batch_ns=100000, batch_target_met='true',
                   index_layout='i64_offsets_i32_columns', best_ns=1, median_ns=1,
                   p95_ns=1, max_ns=1, gflops=1, check='checked-ok', max_absolute_error=0,
                   scaled_residual=0, padding='checked-ok', checksum=1, sample_ns=';'.join(['1']*30))
        c.validate(output(row, c.SPARSE, True), 'sparse', 'accelerate', case)
        row['index_layout'] = 'i32_offsets_i32_columns'
        with self.assertRaises(ValueError):
            c.validate(output(row, c.SPARSE, True), 'sparse', 'accelerate', case)


if __name__ == '__main__':
    unittest.main()
