# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Finite Sparse interface descriptions over the configured shared owner.

A description is not permission to generate exports or full MKL compatibility.
Exact source-owned acceptances permit only the reviewed finite generated surface.
"""
from types import MappingProxyType

from checked_abi_schema import reviewed_generation

TARGET_ID = 'apple-arm64-default-c-v1'
SET_IDS = MappingProxyType({
    'sparse-csr-csc-mv-mm-trsv-trsm-ordinary-lp64-v1': 'mkl2026.lp64',
    'sparse-csr-csc-mv-mm-ordinary-lp64-v1': 'mkl2026.lp64',
    'sparse-csr-csc-mv-mm-ordinary-ilp64-v1': 'mkl2026.ilp64',
    'sparse-csr-csc-mv-mm-trsv-trsm-ordinary-ilp64-v1': 'mkl2026.ilp64',
})
OWNER = MappingProxyType({
    'import': 'sparse-interface-owner', 'configured_field': 'mkl_sparse_binding',
    'module_local': 'mkl_sparse_binding_mod', 'source': 'src/interop/mkl_sparse_binding.zig',
    'core_import': 'zynum-core', 'same_core_as': ('execution', 'resources', 'options'),
    'instantiate': False, 'relative_import': False, 'attach_objects': False,
})
SCALARS = (('f32', 's', 'float', 'f32'), ('f64', 'd', 'double', 'f64'),
           ('complex_f32', 'c', 'MKL_Complex8', 'ComplexF32'),
           ('complex_f64', 'z', 'MKL_Complex16', 'ComplexF64'))
ENUMS = MappingProxyType({
    'sparse_status_t': (('SPARSE_STATUS_SUCCESS', 0), ('SPARSE_STATUS_NOT_INITIALIZED', 1),
        ('SPARSE_STATUS_ALLOC_FAILED', 2), ('SPARSE_STATUS_INVALID_VALUE', 3),
        ('SPARSE_STATUS_EXECUTION_FAILED', 4), ('SPARSE_STATUS_INTERNAL_ERROR', 5),
        ('SPARSE_STATUS_NOT_SUPPORTED', 6)),
    'sparse_operation_t': (('SPARSE_OPERATION_NON_TRANSPOSE', 10), ('SPARSE_OPERATION_TRANSPOSE', 11), ('SPARSE_OPERATION_CONJUGATE_TRANSPOSE', 12)),
    'sparse_matrix_type_t': (('SPARSE_MATRIX_TYPE_GENERAL', 20), ('SPARSE_MATRIX_TYPE_SYMMETRIC', 21), ('SPARSE_MATRIX_TYPE_HERMITIAN', 22), ('SPARSE_MATRIX_TYPE_TRIANGULAR', 23), ('SPARSE_MATRIX_TYPE_DIAGONAL', 24), ('SPARSE_MATRIX_TYPE_BLOCK_TRIANGULAR', 25), ('SPARSE_MATRIX_TYPE_BLOCK_DIAGONAL', 26)),
    'sparse_index_base_t': (('SPARSE_INDEX_BASE_ZERO', 0), ('SPARSE_INDEX_BASE_ONE', 1)),
    'sparse_fill_mode_t': (('SPARSE_FILL_MODE_LOWER', 40), ('SPARSE_FILL_MODE_UPPER', 41), ('SPARSE_FILL_MODE_FULL', 42)),
    'sparse_diag_type_t': (('SPARSE_DIAG_NON_UNIT', 50), ('SPARSE_DIAG_UNIT', 51)),
    'sparse_layout_t': (('SPARSE_LAYOUT_ROW_MAJOR', 101), ('SPARSE_LAYOUT_COLUMN_MAJOR', 102)),
})
SEMANTICS = (
    'borrowed-csr-csc-storage-and-original-owner-lifetime-v1',
    'one-admission-per-create-export-mv-mm-and-closing-safe-destroy-v1',
    'raw-valid-address-and-capacity-precondition-v1',
    'zynum-explicit-status-map-not-vendor-error-precedence-v1',
    'ordinary-single-index-width-per-interface-v1',
    'general-square-structured-mv-mm-with-explicit-unsupported-modes-v1',
)


def _parameters(kind, scalar):
    # (C type, name, pointer depth, pointed-to constness). Value const is omitted.
    handle = ('sparse_matrix_t', 'A', 0, False)
    if kind == 'create':
        return (('sparse_matrix_t', 'A', 1, False), ('sparse_index_base_t', 'indexing', 0, False),
                ('MKL_INT', 'rows', 0, False), ('MKL_INT', 'cols', 0, False),
                ('MKL_INT', 'starts', 1, False), ('MKL_INT', 'ends', 1, False),
                ('MKL_INT', 'ordinals', 1, False), (scalar, 'values', 1, False))
    if kind == 'export':
        return (handle, ('sparse_index_base_t', 'indexing', 1, False),
                ('MKL_INT', 'rows', 1, False), ('MKL_INT', 'cols', 1, False),
                ('MKL_INT', 'starts', 2, False), ('MKL_INT', 'ends', 2, False),
                ('MKL_INT', 'ordinals', 2, False), (scalar, 'values', 2, False))
    if kind == 'destroy':
        return (handle,)
    common = (('sparse_operation_t', 'operation', 0, False), (scalar, 'alpha', 0, False),
              handle, ('struct matrix_descr', 'descr', 0, False))
    if kind == 'mv':
        return common + ((scalar, 'x', 1, True), (scalar, 'beta', 0, False), (scalar, 'y', 1, False))
    if kind == 'trsv':
        return common + ((scalar,'x',1,True),(scalar,'y',1,False))
    if kind == 'trsm':
        return common + (('sparse_layout_t','layout',0,False),(scalar,'x',1,True),('MKL_INT','columns',0,False),('MKL_INT','ldx',0,False),(scalar,'y',1,False),('MKL_INT','ldy',0,False))
    if kind == 'mm':
        return common + (('sparse_layout_t', 'layout', 0, False), (scalar, 'x', 1, True),
            ('MKL_INT', 'columns', 0, False), ('MKL_INT', 'ldx', 0, False),
            (scalar, 'beta', 0, False), (scalar, 'y', 1, False), ('MKL_INT', 'ldy', 0, False))
    raise ValueError('Unknown Sparse operation')


def descriptions(with_solve=False):
    rows = []
    for scalar, prefix, c_type, zig_type in SCALARS:
        for kind, fmt, recipe in (('create', 'csr', 'createBorrowed'), ('create', 'csc', 'createBorrowed'),
                ('export', 'csr', 'exportBorrowed'), ('export', 'csc', 'exportBorrowed'),
                ('mv', None, 'matrixVectorMultiply'), ('mm', None, 'mm')) + ((('trsv',None,'solveVector'),('trsm',None,'solvePanel')) if with_solve else ()):
            symbol = 'mkl_sparse_' + prefix + '_' + kind + ('_' + fmt if fmt else '')
            rows.append({'symbol': symbol, 'operation': 'sparse.' + kind,
                         'category': 'numerical' if kind in ('mv', 'mm','trsv','trsm') else 'lifecycle',
                         'format': fmt, 'scalar': scalar, 'zig_scalar': zig_type,
                         'parameters': _parameters(kind, c_type), 'return': 'sparse_status_t',
                         'owner': 'sparse-interface-owner', 'recipe': recipe})
    rows.append({'symbol': 'mkl_sparse_destroy', 'operation': 'sparse.destroy', 'category': 'lifecycle',
                 'format': None, 'scalar': None, 'zig_scalar': None, 'parameters': _parameters('destroy', None),
                 'return': 'sparse_status_t', 'owner': 'sparse-interface-owner', 'recipe': 'destroy'})
    return rows


SOURCE_DEPENDENCIES, SOURCE_ENVELOPE_SHA256, GENERATION_ACCEPTANCES = reviewed_generation('sparse', TARGET_ID)
DECLARATION_HEADERS = (('mkl_spblas.h', 'a535803810fed52c8baabdb1f608c4861db4fd0a5512284e4c5acef564e00de2'), ('mkl_types.h', '0039030497854ba329fe20f6a89bef50c9ab3901f44a1aaef39fbc842a1a0cc4'))
DESCRIPTION_SHA256 = 'b97e5723589b44439cd13ca5f67078c84588472d427bb5fd303895bfe08057ff'


def candidate(profile_id, set_id, target_contract):
    from checked_abi_schema import require, PROFILES, _binding_digest, OPERATIONS
    require(isinstance(set_id, str) and set_id in SET_IDS, 'Unknown Sparse binding set')
    require(profile_id == SET_IDS[set_id], 'Sparse set belongs to a different profile')
    require(PROFILES[profile_id]['id'] == profile_id and PROFILES[profile_id]['generation_ready'] is False, 'Sparse subset cannot enable full profile')
    require(target_contract == TARGET_ID, 'Unreviewed Sparse target contract')
    with_solve = set_id in ('sparse-csr-csc-mv-mm-trsv-trsm-ordinary-lp64-v1', 'sparse-csr-csc-mv-mm-trsv-trsm-ordinary-ilp64-v1')
    solve_semantics = ILP64_SOLVE_SEMANTICS if profile_id == "mkl2026.ilp64" else SOLVE_SEMANTICS
    semantics = (*SEMANTICS, *solve_semantics) if with_solve else SEMANTICS
    rows = descriptions(with_solve)
    payload = {'owner': dict(OWNER), 'enums': dict(ENUMS), 'bindings': rows,
               'semantics': semantics, 'scalars': SCALARS}
    require(_binding_digest(payload) == ((ILP64_SOLVE_DESCRIPTION_SHA256 if profile_id == "mkl2026.ilp64" else SOLVE_DESCRIPTION_SHA256) if with_solve else DESCRIPTION_SHA256), 'Sparse declaration/owner/semantic drift')
    require(len(rows) == (33 if with_solve else 25) and len({row['symbol'] for row in rows}) == (33 if with_solve else 25), 'Sparse symbol coverage mismatch')
    for row in rows:
        if row['category'] == 'numerical':
            require(row['operation'] in OPERATIONS and row['scalar'] in OPERATIONS[row['operation']]['scalar_types'] and
                    ('i64' if profile_id.endswith('.ilp64') else 'i32') in OPERATIONS[row['operation']]['index_types'] and
                    OPERATIONS[row['operation']]['operand_roles'] == (('matrix','operation','product_scale','input','result') if row['operation'] in ('sparse.trsv','sparse.trsm') else ('matrix', 'operation', 'product_scale', 'input', 'result_scale', 'result')),
                    'Sparse mathematical operation domain mismatch')
    require(tuple(sorted(SOURCE_DEPENDENCIES)) == SOURCE_DEPENDENCIES and
            len({r[0] for r in SOURCE_DEPENDENCIES}) == len(SOURCE_DEPENDENCIES), 'Sparse source envelope ordering')
    require(_binding_digest(SOURCE_DEPENDENCIES) == SOURCE_ENVELOPE_SHA256, 'Sparse source envelope drift')
    integer = ('int', 'c_int', 'i32', 4) if profile_id.endswith('.lp64') else ('long long int', 'c_longlong', 'i64', 8)
    return {'schema': 'standard-finite-binding-plan-v1', 'profile': profile_id, 'set': set_id,
            'target': {'id': TARGET_ID, 'arch': 'aarch64', 'os': 'macos', 'object_format': 'macho',
                       'pointer_bits': 64, 'enum': ('unsigned int', 'c_uint', 4, 4),
                       'descriptor_layout': (12, 4, 0, 4, 8),
                       'complex_layout': (('complex_f32', 8, 4, 0, 4), ('complex_f64', 16, 8, 0, 8)),
                       'overrides': (), 'ordinary_visible': True, 'explicit64_visible': False},
            'bindings': rows, 'symbols': tuple(row['symbol'] for row in rows),
            'integer_model': integer, 'enums': dict(ENUMS), 'owner_imports': (dict(OWNER),),
            'semantic_contracts': semantics, 'source_dependencies': SOURCE_DEPENDENCIES,
            'source_envelope_sha256': SOURCE_ENVELOPE_SHA256,
            'source_scope': 'literal-import-envelope-with-unverified-external-build-obligations',
            'external_module_contracts': (('std', 'selected-zig-toolchain'), ('builtin', 'selected-target-and-mode'),
                ('root', 'finite-generated-root-no-tuning-overrides'),
                ('zynum-build-options', 'same-exact-configured-core-options-module')),
            'declaration_headers': DECLARATION_HEADERS,
            'output_paths': tuple('interface_subset/' + profile_id + '/' + set_id + '/' + name
                                 for name in ('subset.h', 'exports.zig', 'abi_manifest.json', 'exports.def')),
            'runtime_abi_status': 'pending', 'build_owner_identity_status': 'pending', 'full_profile_ready': False}


SOLVE_SEMANTICS = ('ordinary-lp64-csr-csc-triangular-diagonal-vector-panel-solve-v1','one-original-handle-context-operation-and-captured-context-scratch-v1','zynum-sparse-ieee-v1-not-vendor-nonfinite-payload-or-rounding-equivalence','zero-scale-numeric-nonreads-after-metadata-prefix-alias-checks-v1','singular-failed-solve-no-output-commit-v1','uncovered-descriptors-are-explicitly-not-supported-no-full-profile-readiness')
SOLVE_DESCRIPTION_SHA256 = 'bc782c67a3b1e6c7cad2a3e673a45bddb5a30546000d88b8cd9f4a4e234df102'

# ILP64 changes only the external ordinary integer representation.
ILP64_SOLVE_SEMANTICS = ("ordinary-ilp64-csr-csc-triangular-diagonal-vector-panel-solve-v1", *SOLVE_SEMANTICS[1:])
ILP64_SOLVE_DESCRIPTION_SHA256 = '80ab26ec41a0205c37b2579eecba6fb446e8dd4734b342af0b827dfb0e4e4e78'
