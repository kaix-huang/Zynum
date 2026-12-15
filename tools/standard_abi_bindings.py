# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Finite standard-binding declarations with exact generation-only acceptances.

Each selected plan describes the native Apple arm64 C representation.
Its source review covers generation. Runtime qualification is separate.
"""
from types import MappingProxyType

from checked_abi_schema import reviewed_generation

TARGET_ID = 'apple-arm64-default-c-v1'
TARGET = MappingProxyType({
    'id': TARGET_ID, 'arch': 'aarch64', 'os': 'macos', 'object_format': 'macho',
    'pointer_bits': 64, 'endian': 'little', 'char_signed': True,
    'ordinary_visible': True, 'explicit64_visible': False,
    'overrides': (),
    'layout': (('c_int', 4, 4), ('c_char', 1, 1), ('c_longlong', 8, 8),
               ('f32', 4, 4), ('f64', 8, 8),
               ('complex_f32', 8, 4, 0, 4), ('complex_f64', 16, 8, 0, 8)),
})
# The owner is a Build.Module identity obligation, not a request to instantiate
# another binding, Core, allocator, Context, Services or Executor.
OWNER = MappingProxyType({
    'import': 'lapacke-interface-owner',
    'configured_field': 'lapacke_binding',
    'module_local': 'lapacke_binding_mod',
    'source': 'src/interop/lapacke_binding.zig',
    'core_import': 'zynum-core', 'same_core_as': ('execution', 'resources', 'options'),
    'instantiate': False, 'relative_import': False, 'attach_objects': False,
})
EXTERNAL_MODULE_CONTRACTS = (
    ('std', 'selected-zig-toolchain'), ('builtin', 'selected-target-and-mode'),
    ('root', 'finite-generated-export-root-no-tuning-overrides'),
    ('zynum-build-options', 'same-exact-configured-core-options-module'),
)
SEMANTIC_CONTRACTS = (
    'reference-staged-potrf-potrs-control-v1',
    'raw-valid-address-and-capacity-precondition-v1',
    'abort-only-after-managed-return-and-cleanup-v1',
    'per-call-profile-default-diagnostics-v1',
)
LU_SEMANTIC_CONTRACTS = (
    'reference-staged-getrf-getrs-control-v1',
    'borrowed-one-based-pivot-output-or-validated-read-v1',
    *SEMANTIC_CONTRACTS[1:],
)
COMBINED_SEMANTIC_CONTRACTS = (*SEMANTIC_CONTRACTS, *LU_SEMANTIC_CONTRACTS[:2])
# IDs identify candidate contract descriptions, not approvals of those contracts.
# A future acceptance must pin these descriptions plus the entire exact plan.

HEADER_SHA256 = '00558bd2799718ab85b903e0601304b30fafda19bb5101917c371d8b7a0307cd'
TYPE_HEADER_SHA256 = '0039030497854ba329fe20f6a89bef50c9ab3901f44a1aaef39fbc842a1a0cc4'
DECLARATION_HEADERS = (('mkl_lapacke.h', HEADER_SHA256), ('mkl_types.h', TYPE_HEADER_SHA256))
SIGNATURE_INVENTORY_SHA256 = 'b7f53819dd82d984fcd14a798a926cdcc392e5c8f44196c8144eb0d0ceb84739'
COMBINED_SIGNATURE_INVENTORY_SHA256 = '28d78b96b8af9aaef4f5859de28343daea9570b4b46b71e5a8f7eb1e14074f3e'
DECLARATIONS = MappingProxyType({
    'LAPACKE_spotrf': (9915, 9917, '6b92fbe0fd756b31cc767e13cec2a0898d34617b3306bf5ffa025fe0a6eb332b'),
    'LAPACKE_spotrf_work': (9927, 9929, '73fb2e1e15d4ccc78b81ce276a41ddd1ab34e5d8ba6d2be605ff4209e7b50494'),
    'LAPACKE_spotrs': (9939, 9942, '04e56ab3f2955bbe0f1709e8df9599bac1a935543acbdc35aceaca7ebe9a8639'),
    'LAPACKE_spotrs_work': (9944, 9947, '93a08a6abf6836926613be1bd6a742f2fd8bdfb89e5cbb8cdb6513782be61d66'),
    'LAPACKE_dpotrf': (6431, 6433, '49751b0dcdd62173e7e4105f6f13e4ce0f78e18aabe8d63b9f92fcf906936bc8'),
    'LAPACKE_dpotrf_work': (6443, 6445, '504fadc1b7287e8820eaf178fd8a0ddda905a91a1f5c609afe469103ee96b53e'),
    'LAPACKE_dpotrs': (6455, 6458, '0041f41891a09ea25d5de84bd10062ae4bdb30a14233acec314a98af1b5a1167'),
    'LAPACKE_dpotrs_work': (6460, 6463, '7fef9258fd7a74ab4deea047bbbea18b1409b563e639aa758372a6f99d8fbd8c'),
    'LAPACKE_cpotrf': (3004, 3006, 'd9c2de8c427a502cd0ca74795978dfa50a6058f3314cda1fac81fce505738f70'),
    'LAPACKE_cpotrf_work': (3016, 3018, '4fe6f3f3b5a08a7e33143ce8d60ae61ce4d36577d2ea95d8bd4739ed3e7d5bc6'),
    'LAPACKE_cpotrs': (3028, 3032, '58c3ee7b1ce144c8eb2aa680e2dced70f179d3312fb69bee1762cb4d3e30f363'),
    'LAPACKE_cpotrs_work': (3034, 3038, 'ed5cdc96c78e483d8f92a224cf8260fc09b08a7b014767b739e4024bd66c85a6'),
    'LAPACKE_zpotrf': (14042, 14044, 'fa3e849420de39da942ef6802ba87d03709c415d33f7f9c02dcc3aeb67f4aec0'),
    'LAPACKE_zpotrf_work': (14054, 14056, '22706f55dec3cda9e48408cf55e32ab5fcf4796c7e9571259225264dfa37bed1'),
    'LAPACKE_zpotrs': (14066, 14070, '92b7c4e04d550af4ba72dcdcbc95cd9785bed772c2dd0c3bd2f802dbbe28c633'),
    'LAPACKE_zpotrs_work': (14072, 14076, '3922ac7a6c5a87bbdc99593736b74a1fbf1b5e92c91cee0045cb93c0ae2db9d3'),
    'LAPACKE_cgetrf': (1219, 1222, 'b66ecf955fdb0c370404302f15182eb5bb2534933f1c10a466d50504b52379c4'),
    'LAPACKE_cgetrf_work': (1234, 1237, '2bccd1b57783f4636b18391416456a226366201da372f97d14a46a536ef4247d'),
    'LAPACKE_cgetrs': (1250, 1254, '59d7264bc0d7c469be7f99b1e1e9abaa102ab9350f854613c5c7ea587228cceb'),
    'LAPACKE_cgetrs_work': (1256, 1260, 'a6a9cd1a9dbb8c4642a197ab85733b6677f013f34ff38d7e5cd5c007a1f16d64'),
    'LAPACKE_dgetrf': (5282, 5284, '7de326c3525c67cf201404671daa3024b41dc8ce9727a5b28af89416a4faf9ba'),
    'LAPACKE_dgetrf_work': (5294, 5296, '26ec57baea07806c289115455cbaad458dde71a6167dd44c27a5b6c643975e0b'),
    'LAPACKE_dgetrs': (5307, 5310, '7c9d0a14a472a957e0b61d084be8720f3c270cb5823d4d81f19d8973e22f57bf'),
    'LAPACKE_dgetrs_work': (5312, 5316, 'd35a65032c02892fd359276916ebb249e8a89cd9cb79a2394b1de204e2cd638a'),
    'LAPACKE_sgetrf': (8777, 8779, '3c82921a9e16a7159b0b559a789967fda04092f99b38d2c1b5a2ebf1d10d96a4'),
    'LAPACKE_sgetrf_work': (8789, 8791, '421c8e5b1facce8c7b275c1511ff8e8401a3ed0d8c322ae8639277ba6c291ec7'),
    'LAPACKE_sgetrs': (8802, 8805, 'a1bb644383106a1f0debe25eb53b9bde2e8e1d8c6a9935bd72e9ef3e43b4e8f9'),
    'LAPACKE_sgetrs_work': (8807, 8811, '735b6cc7b8f78ee72c203c18ee26bcee1f37858c94e3b31a2fb7d3cfe401859f'),
    'LAPACKE_zgetrf': (12231, 12234, 'b60156a9fedccd5e67a6eddb6505fcde54e188fa20cb93178418de9ce6e07ea4'),
    'LAPACKE_zgetrf_work': (12246, 12249, '9b0475546f6598eaf6a963476ffd424565f330e955fab5845a56cbf58146377e'),
    'LAPACKE_zgetrs': (12262, 12266, 'b7298007960ce7ca0db59521983e2e9f4b345b62b466699f91a27d8d604bcfcf'),
    'LAPACKE_zgetrs_work': (12268, 12272, '100f7bd60c6bd295c4b08ecfe2ec2dbc8c235f0a6fb713816ee6104e264ca07d'),
})

SOURCE_DEPENDENCIES, SOURCE_ENVELOPE_SHA256, GENERATION_ACCEPTANCES = reviewed_generation('lapacke', TARGET_ID)
SOURCE_SNAPSHOT_SHA256 = SOURCE_ENVELOPE_SHA256

DECLARATIONS = MappingProxyType({**DECLARATIONS, **{'LAPACKE_sgesv': (8675, 8677, '3be139ef8484e57f7f0f353265714fbe2e68f19d60bb50278d0aebbc7de6af53'), 'LAPACKE_sgesv_work': (8680, 8682, 'ecb30d3a0f81578ad1ace3b5d0b429124d29219821724ce4e037b43b917200f4'), 'LAPACKE_dgesv': (5179, 5181, '56d805fdf5472431ddd8714ad31a22d463b6caa179b27c2f2b1e56e9a4a11b88'), 'LAPACKE_dgesv_work': (5184, 5186, '88d158dd784d14447a4290a89b2382acd66ef71a3e04d40664fe974261ca5bc8'), 'LAPACKE_cgesv': (1097, 1100, '799d9595e1e44b280b654bd18548438beb515f42f43275c05666cc3024cb7f5e'), 'LAPACKE_cgesv_work': (1103, 1106, '80d2aae6c321fabc9588960a768a7f68b6c73db540e88b08855d62fc4ac70e5d'), 'LAPACKE_zgesv': (12109, 12112, '6883e6a4450f32402a0ee21f4d5fb2029e8697060d8903a4348cd94da13c7d30'), 'LAPACKE_zgesv_work': (12115, 12118, 'bb99aaaacf6ba52427c80a3ccbb4a3a0c3d0f166b124205f214a50f10a87e248')}})
GESV_SEMANTIC_CONTRACTS = (*LU_SEMANTIC_CONTRACTS, "reference-staged-gesv-factor-then-solve-v1")
DRIVER_SIGNATURE_INVENTORY_SHA256 = 'e847a0baf5efd46ead295e0556fe60d16067491d2d236b251009f823b8253d73'

DECLARATIONS = MappingProxyType({**DECLARATIONS, **{'LAPACKE_sstev': (10487, 10488, '3b29a0b6a5c963e3986d9e1856ed54ec8c19a82a50205e57979aabb5937305bc'), 'LAPACKE_sstev_work': (10491, 10493, 'be9ae5cda4c51d60f72f4aba710032ea7fc88adb95f52102edc8aa47b6c12299'), 'LAPACKE_dstev': (7038, 7039, '21db1750447da0890adee63d529f657e4621248eb9d407a8ac32973a0e0302ef'), 'LAPACKE_dstev_work': (7042, 7044, 'edc48fd53af03394f36b1b0cc17e53fb3fadb60c778f3a6a1cdbaf32c5509546')}})
STEV_SEMANTIC_CONTRACTS = ('reference-staged-stev-control-v1', 'stev-bounded-ieee-iteration-count-v1', *SEMANTIC_CONTRACTS[1:])

def _parameters(operation):
    # (name, declared base type, semantic parameter role, pointer depth, pointee const)
    layout = (('matrix_layout', 'c_int', 'layout', 0, False),)
    if operation == 'svd.decompose':
        return (('matrix_layout', 'c_int', 'layout', 0, False), ('jobu', 'c_char', 'left_job', 0, False), ('jobvt', 'c_char', 'right_job', 0, False), ('m', 'lapack_int', 'row_count', 0, False), ('n', 'lapack_int', 'column_count', 0, False), ('a', 'scalar', 'matrix', 1, False), ('lda', 'lapack_int', 'matrix_stride', 0, False), ('s', 'real', 'singular_values', 1, False), ('u', 'scalar', 'left_vectors', 1, False), ('ldu', 'lapack_int', 'left_stride', 0, False), ('vt', 'scalar', 'right_vectors', 1, False), ('ldvt', 'lapack_int', 'right_stride', 0, False))
    if operation == 'least_squares.rank_revealing_complex':
        return tuple((name, 'real' if name in ('s', 'rcond') else typ, role, depth, const)
                     for name, typ, role, depth, const in _parameters('least_squares.rank_revealing'))
    qr = {'qr.factor': (('matrix_layout', 'c_int', 'layout', 0, False), ('m', 'lapack_int', 'row_count', 0, False), ('n', 'lapack_int', 'column_count', 0, False), ('a', 'scalar', 'matrix', 1, False), ('lda', 'lapack_int', 'matrix_stride', 0, False), ('tau', 'scalar', 'reflectors', 1, False)), 'qr.apply_real': (('matrix_layout', 'c_int', 'layout', 0, False), ('side', 'c_char', 'side', 0, False), ('trans', 'c_char', 'operation', 0, False), ('m', 'lapack_int', 'row_count', 0, False), ('n', 'lapack_int', 'column_count', 0, False), ('k', 'lapack_int', 'reflector_count', 0, False), ('a', 'scalar', 'factor', 1, True), ('lda', 'lapack_int', 'factor_stride', 0, False), ('tau', 'scalar', 'reflectors', 1, True), ('c', 'scalar', 'target', 1, False), ('ldc', 'lapack_int', 'target_stride', 0, False)), 'qr.apply_complex': (('matrix_layout', 'c_int', 'layout', 0, False), ('side', 'c_char', 'side', 0, False), ('trans', 'c_char', 'operation', 0, False), ('m', 'lapack_int', 'row_count', 0, False), ('n', 'lapack_int', 'column_count', 0, False), ('k', 'lapack_int', 'reflector_count', 0, False), ('a', 'scalar', 'factor', 1, True), ('lda', 'lapack_int', 'factor_stride', 0, False), ('tau', 'scalar', 'reflectors', 1, True), ('c', 'scalar', 'target', 1, False), ('ldc', 'lapack_int', 'target_stride', 0, False))}
    if operation in ('qr.generate_real','qr.generate_complex'): return (('matrix_layout', 'c_int', 'layout', 0, False), ('m', 'lapack_int', 'row_count', 0, False), ('n', 'lapack_int', 'column_count', 0, False), ('k', 'lapack_int', 'reflector_count', 0, False), ('a', 'scalar', 'matrix', 1, False), ('lda', 'lapack_int', 'matrix_stride', 0, False), ('tau', 'scalar', 'reflectors', 1, True))
    if operation in qr: return qr[operation]
    if operation == 'least_squares.rank_revealing':
        return layout + (
            ('m', 'lapack_int', 'row_count', 0, False),
            ('n', 'lapack_int', 'column_count', 0, False),
            ('nrhs', 'lapack_int', 'rhs_count', 0, False),
            ('a', 'scalar', 'matrix', 1, False),
            ('lda', 'lapack_int', 'matrix_stride', 0, False),
            ('b', 'scalar', 'rhs', 1, False),
            ('ldb', 'lapack_int', 'rhs_stride', 0, False),
            ('s', 'scalar', 'singular_values', 1, False),
            ('rcond', 'scalar', 'rank_cutoff', 0, False),
            ('rank', 'lapack_int', 'rank', 1, False),
        )
    if operation == 'hermitian.eigen':
        return layout + (('jobz', 'c_char', 'job', 0, False), ('uplo', 'c_char', 'triangle', 0, False), ('n', 'lapack_int', 'order', 0, False), ('a', 'scalar', 'matrix', 1, False), ('lda', 'lapack_int', 'matrix_stride', 0, False), ('w', 'real', 'eigenvalues', 1, False))
    if operation == 'hermitian.generalized_eigen':
        return layout + (('itype', 'lapack_int', 'problem', 0, False), ('jobz', 'c_char', 'job', 0, False), ('uplo', 'c_char', 'triangle', 0, False), ('n', 'lapack_int', 'order', 0, False), ('a', 'scalar', 'matrix', 1, False), ('lda', 'lapack_int', 'matrix_stride', 0, False), ('b', 'scalar', 'metric', 1, False), ('ldb', 'lapack_int', 'metric_stride', 0, False), ('w', 'real', 'eigenvalues', 1, False))
    if operation == 'tridiagonal.eigen':
        return layout + (('jobz', 'c_char', 'job', 0, False), ('n', 'lapack_int', 'order', 0, False), ('d', 'scalar', 'diagonal', 1, False), ('e', 'scalar', 'offdiagonal', 1, False), ('z', 'scalar', 'vectors', 1, False), ('ldz', 'lapack_int', 'vector_stride', 0, False))
    if operation == 'lu.driver':
        return layout + (('n', 'lapack_int', 'order', 0, False), ('nrhs', 'lapack_int', 'rhs_count', 0, False), ('a', 'scalar', 'matrix', 1, False), ('lda', 'lapack_int', 'matrix_stride', 0, False), ('ipiv', 'lapack_int', 'pivots', 1, False), ('b', 'scalar', 'rhs', 1, False), ('ldb', 'lapack_int', 'rhs_stride', 0, False))
    if operation == 'lu.factor':
        return layout + (('m', 'lapack_int', 'row_count', 0, False),
                         ('n', 'lapack_int', 'column_count', 0, False),
                         ('a', 'scalar', 'matrix', 1, False),
                         ('lda', 'lapack_int', 'matrix_stride', 0, False),
                         ('ipiv', 'lapack_int', 'pivots', 1, False))
    if operation == 'lu.inverse':
        return (('matrix_layout', 'c_int', 'layout', 0, False), ('n', 'lapack_int', 'order', 0, False), ('a', 'scalar', 'matrix', 1, False), ('lda', 'lapack_int', 'matrix_stride', 0, False), ('ipiv', 'lapack_int', 'pivots', 1, True))
    if operation == 'triangular.inverse':
        return (('matrix_layout', 'c_int', 'layout', 0, False),
                ('uplo', 'c_char', 'triangle', 0, False),
                ('diag', 'c_char', 'diagonal_kind', 0, False),
                ('n', 'lapack_int', 'order', 0, False),
                ('a', 'scalar', 'matrix', 1, False),
                ('lda', 'lapack_int', 'matrix_stride', 0, False))
    if operation == 'triangular.solve':
        return (('matrix_layout', 'c_int', 'layout', 0, False),
                ('uplo', 'c_char', 'triangle', 0, False),
                ('trans', 'c_char', 'operation', 0, False),
                ('diag', 'c_char', 'diagonal_kind', 0, False),
                ('n', 'lapack_int', 'order', 0, False),
                ('nrhs', 'lapack_int', 'rhs_count', 0, False),
                ('a', 'scalar', 'factor', 1, True),
                ('lda', 'lapack_int', 'factor_stride', 0, False),
                ('b', 'scalar', 'rhs', 1, False),
                ('ldb', 'lapack_int', 'rhs_stride', 0, False))
    if operation == 'lu.solve':
        return layout + (('trans', 'c_char', 'operation', 0, False),
                         ('n', 'lapack_int', 'order', 0, False),
                         ('nrhs', 'lapack_int', 'rhs_count', 0, False),
                         ('a', 'scalar', 'factor', 1, True),
                         ('lda', 'lapack_int', 'factor_stride', 0, False),
                         ('ipiv', 'lapack_int', 'pivots', 1, True),
                         ('b', 'scalar', 'rhs', 1, False),
                         ('ldb', 'lapack_int', 'rhs_stride', 0, False))
    initial = layout + (('uplo', 'c_char', 'triangle', 0, False),
                        ('n', 'lapack_int', 'order', 0, False))
    if operation == 'cholesky.factor':
        return initial + (('a', 'scalar', 'matrix', 1, False),
                          ('lda', 'lapack_int', 'matrix_stride', 0, False))
    if operation == 'cholesky.driver':
        return initial + (('nrhs', 'lapack_int', 'rhs_count', 0, False),
                          ('a', 'scalar', 'matrix', 1, False),
                          ('lda', 'lapack_int', 'matrix_stride', 0, False),
                          ('b', 'scalar', 'rhs', 1, False),
                          ('ldb', 'lapack_int', 'rhs_stride', 0, False))
    if operation == 'cholesky.solve':
        return initial + (('nrhs', 'lapack_int', 'rhs_count', 0, False),
                          ('a', 'scalar', 'factor', 1, True),
                          ('lda', 'lapack_int', 'factor_stride', 0, False),
                          ('b', 'scalar', 'rhs', 1, False),
                          ('ldb', 'lapack_int', 'rhs_stride', 0, False))
    raise ValueError('Unreviewed mathematical operation')


# Closed routines: no fallback to a different factor/solve family.
_ROUTINES = {
    'tridiagonal.eigen': ('stev', 'raw_stev_profile_defaults', (('diagonal', ('d', 'n')), ('offdiagonal', ('e', 'n')), ('vectors', ('z', 'n', 'ldz', 'matrix_layout')), ('job', ('jobz',))), STEV_SEMANTIC_CONTRACTS),
    'lu.driver': ('gesv', 'raw_gesv_profile_defaults', (('matrix', ('a', 'n', 'lda', 'matrix_layout')), ('pivots', ('ipiv', 'n')), ('rhs', ('b', 'n', 'nrhs', 'ldb', 'matrix_layout'))), GESV_SEMANTIC_CONTRACTS),
    'cholesky.factor': ('potrf', 'raw_factor_profile_defaults',
        (('matrix', ('a', 'n', 'lda', 'matrix_layout')), ('triangle', ('uplo',))), SEMANTIC_CONTRACTS),
    'cholesky.solve': ('potrs', 'raw_solve_profile_defaults',
        (('factor', ('a', 'n', 'lda', 'matrix_layout')), ('rhs', ('b', 'n', 'nrhs', 'ldb', 'matrix_layout')),
         ('triangle', ('uplo',))), SEMANTIC_CONTRACTS),
    'lu.factor': ('getrf', 'raw_getrf_profile_defaults',
        (('matrix', ('a', 'm', 'n', 'lda', 'matrix_layout')), ('pivots', ('ipiv', 'm', 'n'))), LU_SEMANTIC_CONTRACTS),
    'lu.solve': ('getrs', 'raw_getrs_profile_defaults',
        (('factor', ('a', 'n', 'lda', 'matrix_layout')), ('pivots', ('ipiv', 'n')),
         ('rhs', ('b', 'n', 'nrhs', 'ldb', 'matrix_layout')), ('operation', ('trans',))), LU_SEMANTIC_CONTRACTS),
}


def _records(profile, identities, operations=('cholesky.factor', 'cholesky.solve')):
    records = {}
    cursor = iter(identities)
    for scalar, letter in (('f32', 's'), ('f64', 'd'), ('complex_f32', 'c'), ('complex_f64', 'z')):
        for operation in operations:
            if operation == 'least_squares.rank_revealing_complex' and scalar not in ('complex_f32', 'complex_f64'):
                continue
            if operation in ('tridiagonal.eigen', 'least_squares.rank_revealing') and scalar not in ('f32', 'f64'):
                continue
            if operation in ('qr.apply_real','qr.generate_real') and scalar not in ('f32','f64'): continue
            if operation in ('qr.apply_complex','qr.generate_complex') and scalar not in ('complex_f32','complex_f64'): continue
            if operation.startswith('hermitian.') and scalar not in ('complex_f32', 'complex_f64'):
                continue
            stem, recipe, operands, semantics = _ROUTINES[operation]
            for level, suffix in (('high', ''), ('work', '_work')):
                identity = next(cursor)
                symbol = 'LAPACKE_' + letter + stem + suffix
                records[identity] = MappingProxyType({
                    'id': identity, 'profile': profile, 'operation': operation,
                    'symbol': symbol, 'scalar': scalar, 'integer_family': 'ordinary',
                    'level': level, 'return': ('lapack_int', 'info', 0, False),
                    'parameters': _parameters(operation) + ((('work', 'scalar', 'workspace', 1, False), ('lwork', 'lapack_int', 'workspace_length', 0, False)) if operation == 'lu.inverse' and level == 'work' else ()) + ((('superb', 'real', 'superdiagonal', 1, False),) if operation == 'svd.decompose' and level == 'high' else ()) + ((('work', 'scalar', 'workspace', 1, False), ('lwork', 'lapack_int', 'workspace_length', 0, False)) + ((('rwork', 'real', 'real_workspace', 1, False),) if scalar in ('complex_f32', 'complex_f64') else ()) if operation == 'svd.decompose' and level == 'work' else ()) + ((('work', 'scalar', 'workspace', 1, False), ('lwork', 'lapack_int', 'workspace_length', 0, False), ('rwork', 'real', 'real_workspace', 1, False), ('iwork', 'lapack_int', 'integer_workspace', 1, False)) if operation == 'least_squares.rank_revealing_complex' and level == 'work' else ()) + ((('work','scalar','workspace',1,False),('lwork','lapack_int','workspace_length',0,False)) if operation.startswith('qr.') and level=='work' else ()) + ((('work', 'scalar', 'workspace', 1, False), ('lwork', 'lapack_int', 'workspace_length', 0, False), ('rwork', 'real', 'real_workspace', 1, False)) if operation.startswith('hermitian.') and level == 'work' else ()) + ((('work', 'scalar', 'workspace', 1, False), ('lwork', 'lapack_int', 'workspace_length', 0, False), ('iwork', 'lapack_int', 'integer_workspace', 1, False)) if operation == 'least_squares.rank_revealing' and level == 'work' else ()) + ((('work', 'scalar', 'workspace', 1, False),) if operation == 'tridiagonal.eigen' and level == 'work' else ()), 'operands': operands,
                    'owner': 'lapacke-interface-owner', 'recipe': recipe,
                    'declaration': ('mkl_lapacke.h', HEADER_SHA256, *DECLARATIONS[symbol]),
                    'semantic_contracts': semantics,
                    'generation_acceptance': None, 'runtime_evidence': (),
                })
    if next(cursor, None) is not None:
        raise ValueError('Surplus binding identities')
    return records


# Membership is explicit; neither profile nor symbol is inferred from an ID.
_LP64_IDS = ('b029', 'b003', 'b051', 'b017', 'b066', 'b008', 'b090', 'b012',
             'b047', 'b001', 'b081', 'b023', 'b074', 'b015', 'b038', 'b099')
_ILP64_IDS = ('b130', 'b106', 'b151', 'b117', 'b164', 'b108', 'b190', 'b112',
              'b147', 'b101', 'b181', 'b123', 'b174', 'b115', 'b138', 'b199')
_LU_LP64_IDS = ('b207', 'b219', 'b202', 'b231', 'b213', 'b225', 'b208', 'b237',
                'b204', 'b229', 'b211', 'b239', 'b216', 'b221', 'b206', 'b233')
_LU_ILP64_IDS = ('b307', 'b319', 'b302', 'b331', 'b313', 'b325', 'b308', 'b337',
                 'b304', 'b329', 'b311', 'b339', 'b316', 'b321', 'b306', 'b333')
BINDINGS = MappingProxyType({**_records('mkl2026.lp64', _LP64_IDS),
                             **_records('mkl2026.ilp64', _ILP64_IDS),
                             **_records('mkl2026.lp64', _LU_LP64_IDS, ('lu.factor', 'lu.solve')),
                             **_records('mkl2026.ilp64', _LU_ILP64_IDS, ('lu.factor', 'lu.solve'))})
SETS = MappingProxyType({
    'potrf-potrs-ordinary-lp64-v1': MappingProxyType({
        'profile': 'mkl2026.lp64', 'target': TARGET_ID, 'bindings': _LP64_IDS}),
    'potrf-potrs-ordinary-ilp64-v1': MappingProxyType({
        'profile': 'mkl2026.ilp64', 'target': TARGET_ID, 'bindings': _ILP64_IDS}),
    'potrf-potrs-getrf-getrs-ordinary-lp64-v1': MappingProxyType({
        'profile': 'mkl2026.lp64', 'target': TARGET_ID, 'bindings': (*_LP64_IDS, *_LU_LP64_IDS)}),
    'potrf-potrs-getrf-getrs-ordinary-ilp64-v1': MappingProxyType({
        'profile': 'mkl2026.ilp64', 'target': TARGET_ID, 'bindings': (*_ILP64_IDS, *_LU_ILP64_IDS)}),
})

_GESV_LP64_IDS = tuple('gesv-lp64-' + str(i) for i in range(8))
_GESV_ILP64_IDS = tuple('gesv-ilp64-' + str(i) for i in range(8))
BINDINGS = MappingProxyType({**BINDINGS, **_records('mkl2026.lp64', _GESV_LP64_IDS, ('lu.driver',)), **_records('mkl2026.ilp64', _GESV_ILP64_IDS, ('lu.driver',))})
SETS = MappingProxyType({**SETS,
    'potrf-potrs-getrf-getrs-gesv-ordinary-lp64-v1': MappingProxyType({'profile': 'mkl2026.lp64', 'target': TARGET_ID, 'bindings': (*_LP64_IDS, *_LU_LP64_IDS, *_GESV_LP64_IDS)}),
    'potrf-potrs-getrf-getrs-gesv-ordinary-ilp64-v1': MappingProxyType({'profile': 'mkl2026.ilp64', 'target': TARGET_ID, 'bindings': (*_ILP64_IDS, *_LU_ILP64_IDS, *_GESV_ILP64_IDS)}),
})
# No input parameter, ready flag, wildcard, environment or file lookup grants
# acceptance. The exact records below authorize only the reviewed finite
# generation plans; no runtime registration API or full-profile readiness.
_STEV_LP64_IDS = tuple('stev-lp64-' + str(i) for i in range(4))
_STEV_ILP64_IDS = tuple('stev-ilp64-' + str(i) for i in range(4))
BINDINGS = MappingProxyType({**BINDINGS, **_records('mkl2026.lp64', _STEV_LP64_IDS, ('tridiagonal.eigen',)), **_records('mkl2026.ilp64', _STEV_ILP64_IDS, ('tridiagonal.eigen',))})
SETS = MappingProxyType({**SETS, **{'potrf-potrs-getrf-getrs-gesv-stev-ordinary-' + width + '-v1': MappingProxyType({'profile': 'mkl2026.' + width, 'target': TARGET_ID, 'bindings': (*SETS['potrf-potrs-getrf-getrs-gesv-ordinary-' + width + '-v1']['bindings'], *ids)}) for width, ids in (('lp64', _STEV_LP64_IDS), ('ilp64', _STEV_ILP64_IDS))}})


RESERVED_BLAS_MANIFEST = ('include/zynum/blas/abi_manifest.json', 'a9f41560199d642614ebe418c5cce5beff8a7392f5a179614043603f521de285')

STEV_SIGNATURE_INVENTORY_SHA256 = 'd6b1865cbf4f760e96bdb30ebfc0731349110833a0dfacd7d5c4befb839661e2'


# GELSD records are declared independently of generation acceptance. No callable
# set is accepted until its semantic and installed-consumer gates are reviewed.
GELSD_SEMANTIC_CONTRACTS = (
    'reference-staged-gelsd-control-v1',
    'gelsd-bounded-ieee-iteration-count-v1',
    'gelsd-unordered-cutoff-and-widened-reconstruction-v1',
    *SEMANTIC_CONTRACTS[1:],
)
DECLARATIONS = MappingProxyType({**DECLARATIONS, **{'LAPACKE_sgelsd': (8476, 8479, 'd728722f70ee70273b4870768089db176b416850c058ce64ffc718023eb76632'), 'LAPACKE_sgelsd_work': (8482, 8486, '80b8ef0c53222588b5ebd673489ebe0fcb25c413a3aeaf99297cbddd7d730351'), 'LAPACKE_dgelsd': (4977, 4980, 'c5ecfa38b7a73916c5a47ff05c5e43f9cdcc18576b18181db33e29eb9104ab81'), 'LAPACKE_dgelsd_work': (4983, 4987, 'fb7ed85df7a9ca757d3fe4140d17f1034a1d07f4b705f29130b74c7a2c9fb5ab')}})
_ROUTINES['least_squares.rank_revealing'] = (
    'gelsd', 'raw_gelsd_profile_defaults',
    (('matrix', ('a', 'm', 'n', 'lda', 'matrix_layout')),
     ('rhs', ('b', 'm', 'n', 'nrhs', 'ldb', 'matrix_layout')),
     ('singular_values', ('s', 'm', 'n')),
     ('rank', ('rank', 'rcond'))), GELSD_SEMANTIC_CONTRACTS,
)
_GELSD_LP64_IDS = tuple('gelsd-lp64-' + str(i) for i in range(4))
_GELSD_ILP64_IDS = tuple('gelsd-ilp64-' + str(i) for i in range(4))
BINDINGS = MappingProxyType({**BINDINGS,
    **_records('mkl2026.lp64', _GELSD_LP64_IDS, ('least_squares.rank_revealing',)),
    **_records('mkl2026.ilp64', _GELSD_ILP64_IDS, ('least_squares.rank_revealing',)),
})
SETS = MappingProxyType({**SETS, **{
    'potrf-potrs-getrf-getrs-gesv-stev-gelsd-ordinary-' + width + '-v1': MappingProxyType({
        'profile': 'mkl2026.' + width, 'target': TARGET_ID,
        'bindings': (*SETS['potrf-potrs-getrf-getrs-gesv-stev-ordinary-' + width + '-v1']['bindings'], *ids),
    }) for width, ids in (('lp64', _GELSD_LP64_IDS), ('ilp64', _GELSD_ILP64_IDS))
}})

GELSD_SIGNATURE_INVENTORY_SHA256 = '1aa94d3d18a88b80971e2c7f3f9952b7930c6129fcc778337696561bfd255a00'


# Reviewed finite native LP64 Hermitian descriptions. Full profiles stay closed.
HERMITIAN_SEMANTIC_CONTRACTS = (
    'hermitian-finite-definite-domain-v1',
    'reference-high-query-row-copy-and-factor-first-control-v1',
    'hermitian-real-tridiagonal-unconverged-info-v1',
    'hermitian-own-ieee-narrowing-and-bounded-nonfinite-v1',
    'hermitian-nonfinite-vendor-trajectories-not-identical-v1',
    *SEMANTIC_CONTRACTS[1:],
)
DECLARATIONS = MappingProxyType({**DECLARATIONS, **{'LAPACKE_cheev': (1896, 1897, '68714c262fc686a3a2ddf5785dfa45795dc07148cecac55d57d086c033930e57'), 'LAPACKE_cheev_work': (1900, 1904, '356ed5ced542f0679bd03047564384f6dcc9d70fd97d0a9b4dee264f4ebcf78b'), 'LAPACKE_chegv': (1970, 1973, '60f409fd833f6b58ca988c7b7abb812c1daa8d53219a4f972e7fe678a6a8f638'), 'LAPACKE_chegv_work': (1976, 1981, '10423c8893cceecfb5ac7717d73caa46507c228c5c2d6d337a63cbda67ac0a4b'), 'LAPACKE_zheev': (12921, 12922, '88de859a6bcb0a464bcf85f25e49db21e73e985cf3e78ef1bfc55c64894cfe48'), 'LAPACKE_zheev_work': (12925, 12929, 'b5b074a4e3f936024c47b4a1b6f406e380d033f9136d85e570d16b855ad048a3'), 'LAPACKE_zhegv': (12995, 12998, '8d8d4cfacf13e02466b011368c923dab3d6d15965603b9213f5b5e6b93fdc587'), 'LAPACKE_zhegv_work': (13001, 13006, 'c790e13ff4468d988e2d45077c26fce2e12928cde546a3ed01755752df707935')}})
_ROUTINES['hermitian.eigen'] = ('heev', 'raw_hermitian_standard_profile_defaults', (('matrix', ('a', 'n', 'lda', 'matrix_layout')), ('eigenvalues', ('w', 'n')), ('job', ('jobz',)), ('triangle', ('uplo',))), HERMITIAN_SEMANTIC_CONTRACTS)
_ROUTINES['hermitian.generalized_eigen'] = ('hegv', 'raw_hermitian_generalized_profile_defaults', (('matrix', ('a', 'n', 'lda', 'matrix_layout')), ('metric', ('b', 'n', 'ldb', 'matrix_layout')), ('eigenvalues', ('w', 'n')), ('job', ('jobz',)), ('triangle', ('uplo',)), ('problem', ('itype',))), HERMITIAN_SEMANTIC_CONTRACTS)
_HERMITIAN_LP64_IDS = tuple('hermitian-lp64-' + str(i) for i in range(8))
BINDINGS = MappingProxyType({**BINDINGS, **_records('mkl2026.lp64', _HERMITIAN_LP64_IDS, ('hermitian.eigen', 'hermitian.generalized_eigen'))})
SETS = MappingProxyType({**SETS,
    'hermitian-eigen-ordinary-lp64-v1': MappingProxyType({'profile': 'mkl2026.lp64', 'target': TARGET_ID, 'bindings': _HERMITIAN_LP64_IDS}),
    'potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-ordinary-lp64-v1': MappingProxyType({'profile': 'mkl2026.lp64', 'target': TARGET_ID, 'bindings': (*SETS['potrf-potrs-getrf-getrs-gesv-stev-gelsd-ordinary-lp64-v1']['bindings'], *_HERMITIAN_LP64_IDS)}),
})
HERMITIAN_SIGNATURE_INVENTORY_SHA256 = '64614dd3e2b9c14cb5f31d00f39a3ee2c85822ad0499e596a092bffa1dc70822'

QR_SEMANTIC_CONTRACTS = ('reference-staged-qr-high-work-query-v1','qr-own-ieee-projection-v1','qr-nonfinite-vendor-trajectories-not-identical-v1',*SEMANTIC_CONTRACTS[1:])
DECLARATIONS = MappingProxyType({**DECLARATIONS, **{'LAPACKE_sgeqrf': (8567, 8568, 'a291f3d67fc505a06b33543baa91a9e68a7806810888fbf5c3d9823a75ddb14a'), 'LAPACKE_sgeqrf_work': (8571, 8573, '96a9fbf6695aee5530cc0aeb556bf563f2c3e4c3eac9b28ceb6c060833cb9870'), 'LAPACKE_sormqr': (9633, 9636, 'ab1429c820ce360ce83ab6422e9bc8de51940f673f7e428b0ad60fb7accaf8d9'), 'LAPACKE_sormqr_work': (9639, 9643, '7f9122f20a70c769d3f6ca6a4b7fde3016b6176e94f0b9852a5eb180d168eb59'), 'LAPACKE_dgeqrf': (5068, 5069, '5788a2c7d5033fe2d9eb50014a5635568457eeec05777041fcf758f67d3fd7e4'), 'LAPACKE_dgeqrf_work': (5072, 5074, '63ab84b5377abb57f773edcf57e19464521831526e41e1fe85f50da9a72016fb'), 'LAPACKE_dormqr': (6146, 6149, '6021dbeb8e5f40ee7e70e74ba3c510ed46ec0c329fee0669a8348c988b138b8b'), 'LAPACKE_dormqr_work': (6152, 6156, 'fde74b630833c959061afd21b867cc503c1a09abad4373a26782e1cec8a7cf83'), 'LAPACKE_cgeqrf': (969, 971, 'bc95470520245423e77b71c3f385a26b9af6fc4d7b11a1a6bc786fe7c987eb32'), 'LAPACKE_cgeqrf_work': (974, 977, 'cd1e246c38692ca1ef92afb6f2f7e0f17d057186d25b68cc7440a11964983368'), 'LAPACKE_cunmqr': (4408, 4412, 'fbc8796704e8773a12a338cbf1ea171dac811c6b087d9516f9fab383f825e413'), 'LAPACKE_cunmqr_work': (4415, 4420, '74076de4c1f389c013400a7af8cdac0c9399d3ecdc1a57bcbd0a64afbc7ace7b'), 'LAPACKE_zgeqrf': (11981, 11983, '99d8fef1101dc06ff2f12ee4efd90651eb661da03f6fab5059a6ce56a9f781b4'), 'LAPACKE_zgeqrf_work': (11986, 11989, '65c99e9efda139852f85d327e1498f57be64594f20c4c42aac426aecaf7c72fe'), 'LAPACKE_zunmqr': (15474, 15478, 'b94b91d544492b0284d1460433e0838168851f9ee95e449b6992e121cee8c48e'), 'LAPACKE_zunmqr_work': (15481, 15486, '7863694e14f3f771af14e84cb54cf07c165bbbff81a1a43a4ad34de8f83f4827')}})

_ROUTINES['qr.factor'] = ('geqrf', 'raw_qr_factor_profile_defaults', (('matrix', ('a', 'm', 'n', 'lda', 'matrix_layout')), ('reflectors', ('tau', 'm', 'n')))) + (QR_SEMANTIC_CONTRACTS,)
_ROUTINES['qr.apply_real'] = ('ormqr', 'raw_qr_apply_profile_defaults', (('factor', ('a', 'm', 'n', 'k', 'lda', 'side', 'matrix_layout')), ('reflectors', ('tau', 'k')), ('target', ('c', 'm', 'n', 'ldc', 'matrix_layout')), ('side', ('side',)), ('operation', ('trans',)))) + (QR_SEMANTIC_CONTRACTS,)
_ROUTINES['qr.apply_complex'] = ('unmqr', 'raw_qr_apply_profile_defaults', (('factor', ('a', 'm', 'n', 'k', 'lda', 'side', 'matrix_layout')), ('reflectors', ('tau', 'k')), ('target', ('c', 'm', 'n', 'ldc', 'matrix_layout')), ('side', ('side',)), ('operation', ('trans',)))) + (QR_SEMANTIC_CONTRACTS,)
_QR_LP64_IDS = tuple('qr-lp64-'+str(i) for i in range(16))
BINDINGS = MappingProxyType({**BINDINGS, **_records('mkl2026.lp64', _QR_LP64_IDS, ('qr.factor','qr.apply_real','qr.apply_complex'))})
SETS = MappingProxyType({**SETS,
 'geqrf-ormqr-unmqr-ordinary-lp64-v1':MappingProxyType({'profile':'mkl2026.lp64','target':TARGET_ID,'bindings':_QR_LP64_IDS}),
 'potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-geqrf-ormqr-unmqr-ordinary-lp64-v1':MappingProxyType({'profile':'mkl2026.lp64','target':TARGET_ID,'bindings':(*SETS['potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-ordinary-lp64-v1']['bindings'],*_QR_LP64_IDS)}),
})
QR_SIGNATURE_INVENTORY_SHA256 = '628d37194cead4cde35915f6cfc78e347e57205b9db422278e418251ab68d82a'

DECLARATIONS = MappingProxyType({**DECLARATIONS, **{'LAPACKE_sorgqr': (9550, 9552, '579a647ad3c7a5fa927c4669e5b9623ff1222a88cc5a15e4daf2006aca41bed7'), 'LAPACKE_sorgqr_work': (9555, 9558, '34a44e5d31a3196f3b57063cfd16e6d535bc471b80b46b65318ca9777124ab5a'), 'LAPACKE_dorgqr': (6063, 6065, '630ec51a1cbb08309f4c853ae0e202b1dd427cadc60c278d422e659fd676cb13'), 'LAPACKE_dorgqr_work': (6068, 6071, 'dc54dd8e3e591405d977c95e704cdd047e7921e9e51d4459d63a5ba8950d8247'), 'LAPACKE_cungqr': (4315, 4317, '2853fcbb16d27b416d3e3276aac1e9739007b620428f6be194c963411bf6a909'), 'LAPACKE_cungqr_work': (4320, 4323, 'fb3db0feb565d12f26cc489cc2d4c2757c3970343b276e7887048e5995d2fd7c'), 'LAPACKE_zungqr': (15377, 15379, 'a22f2e3e70705f26d0cc8cfc6d0f82f4873db702d05f60bb7045ceb35925bb6b'), 'LAPACKE_zungqr_work': (15382, 15386, '2d94cb8df805fe521148aa45716d8d8d6d3e300c973ac7f8b355d9ed48f75589')}})
_ROUTINES['qr.generate_real'] = ('orgqr', 'raw_qr_generate_profile_defaults', (('matrix', ('a', 'm', 'n', 'lda', 'matrix_layout')), ('reflectors', ('tau', 'k')))) + (QR_SEMANTIC_CONTRACTS,)
_ROUTINES['qr.generate_complex'] = ('ungqr', 'raw_qr_generate_profile_defaults', (('matrix', ('a', 'm', 'n', 'lda', 'matrix_layout')), ('reflectors', ('tau', 'k')))) + (QR_SEMANTIC_CONTRACTS,)
_Q_GENERATE_LP64_IDS = tuple('q-generate-lp64-'+str(i) for i in range(8))
BINDINGS = MappingProxyType({**BINDINGS, **_records('mkl2026.lp64', _Q_GENERATE_LP64_IDS, ('qr.generate_real','qr.generate_complex'))})
SETS = MappingProxyType({**SETS,
 'orgqr-ungqr-ordinary-lp64-v1':MappingProxyType({'profile':'mkl2026.lp64','target':TARGET_ID,'bindings':_Q_GENERATE_LP64_IDS}),
 'geqrf-ormqr-unmqr-orgqr-ungqr-ordinary-lp64-v1':MappingProxyType({'profile':'mkl2026.lp64','target':TARGET_ID,'bindings':(*_QR_LP64_IDS,*_Q_GENERATE_LP64_IDS)}),
 'potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-geqrf-ormqr-unmqr-orgqr-ungqr-ordinary-lp64-v1':MappingProxyType({'profile':'mkl2026.lp64','target':TARGET_ID,'bindings':(*SETS['potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-geqrf-ormqr-unmqr-ordinary-lp64-v1']['bindings'],*_Q_GENERATE_LP64_IDS)}),
})
Q_GENERATE_SIGNATURE_INVENTORY_SHA256 = 'f4b6f1479abe842fb07f643a7176e6143a12724d7265442f3adbb4a4d8c322c2'


# Four original MKL ordinary LP64 declarations; numerical Core policy is separate.
COMPLEX_GELSD_SEMANTIC_CONTRACTS = (
    'complex-gelsd-finite-minimum-norm-reference-scaled-residual-energy-v2',
    'reference-complex-gelsd-high-work-query-row-scalar-order-v1',
    'complex-gelsd-three-query-slots-own-recommendation-v1',
    'complex-gelsd-valid-minimum-work-context-fallback-v1',
    'reference-complex-gelsd-rcond-and-zero-shape-boundaries-v1',
    'complex-gelsd-bidiagonal-exhaustion-count-separate-numeric-fault-token-v2',
    'complex-gelsd-vendor-nonfinite-payloads-not-identical-v1',
    *SEMANTIC_CONTRACTS[1:],
)
DECLARATIONS = MappingProxyType({**DECLARATIONS, **{'LAPACKE_cgelsd': (862, 866, '513334f6036315387be51892e4e5d5e3709464a7d7656644a5986ff697e4adb4'), 'LAPACKE_zgelsd': (11874, 11878, 'fd946542c6c2a5ebf47e66a7647e943f960b40ccf46945faccbaed27ab90b21d'), 'LAPACKE_cgelsd_work': (869, 875, 'bbc422e32c3be07028cb57e465c67cf18c6fb4f85906eaaeeba6135d636f0583'), 'LAPACKE_zgelsd_work': (11881, 11887, 'ad198d08395dec887b472b99826946139c1b56cb35c06f922caa11c2bd965aa0')}})
COMPLEX_GELSD_SIGNATURE_INVENTORY_SHA256 = '71f62f3c6f978b387169b42857eeb556ad405e5c57f52cb9283cfa1b44c6b557'
_ROUTINES['least_squares.rank_revealing_complex'] = (
    'gelsd', 'raw_complex_gelsd_profile_defaults',
    (('matrix', ('a', 'm', 'n', 'lda', 'matrix_layout')),
     ('rhs', ('b', 'm', 'n', 'nrhs', 'ldb', 'matrix_layout')),
     ('singular_values', ('s', 'm', 'n')), ('rank', ('rank', 'rcond'))),
    COMPLEX_GELSD_SEMANTIC_CONTRACTS,
)
_COMPLEX_GELSD_LP64_IDS = ('complex-gelsd-lp64-c-high', 'complex-gelsd-lp64-c-work', 'complex-gelsd-lp64-z-high', 'complex-gelsd-lp64-z-work')
BINDINGS = MappingProxyType({**BINDINGS, **_records('mkl2026.lp64', _COMPLEX_GELSD_LP64_IDS, ('least_squares.rank_revealing_complex',))})
SETS = MappingProxyType({**SETS,
    'complex-gelsd-ordinary-lp64-v1': MappingProxyType({'profile': 'mkl2026.lp64', 'target': TARGET_ID, 'bindings': _COMPLEX_GELSD_LP64_IDS}),
    'potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-complex-gelsd-ordinary-lp64-v1': MappingProxyType({'profile': 'mkl2026.lp64', 'target': TARGET_ID, 'bindings': (*SETS['potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-ordinary-lp64-v1']['bindings'], *_COMPLEX_GELSD_LP64_IDS)}),
    'potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-geqrf-ormqr-unmqr-orgqr-ungqr-complex-gelsd-ordinary-lp64-v1': MappingProxyType({'profile': 'mkl2026.lp64', 'target': TARGET_ID, 'bindings': (*SETS['potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-geqrf-ormqr-unmqr-orgqr-ungqr-ordinary-lp64-v1']['bindings'], *_COMPLEX_GELSD_LP64_IDS)}),
})


# Original MKL 2026 ordinary LP64 four-scalar high/work declarations only.
GESVD_SEMANTIC_CONTRACTS = (
    'finite-gesvd-all-some-overwrite-none-four-scalar-rectangular-v1',
    'reference-v3.12.1-column-row-scalar-leading-dimension-order-v1',
    'gesvd-original-lp64-high-work-query-superb-wire-v1',
    'gesvd-partial-upper-bidiagonal-factorization-and-count-v3',
    'gesvd-superb-failure-mirrors-work-rwork-not-vendor-byte-identical-v2',
    'gesvd-unitary-completion-and-vt-vh-output-v1',
    *SEMANTIC_CONTRACTS[1:],
)
DECLARATIONS = MappingProxyType({**DECLARATIONS, **{'LAPACKE_cgesvd': (1109, 1113, 'baae29e4e52e4724ca220789b68fffb0a7f19798c455649e7a9602b512f921b3'), 'LAPACKE_cgesvd_work': (1116, 1122, '2dd23c9eb7cf588f5703528ebfefd4c36d086522e40d021dc62a48843180ec9f'), 'LAPACKE_dgesvd': (5189, 5192, '31a50b1c72e159c50d5bc9cb450afbdce79d1e2d72e35b9af8a76adb2af5c2ee'), 'LAPACKE_dgesvd_work': (5195, 5199, '2500c2a29b9d0dbdf83da490348aa837e45a25dba8adc957c0e702b9932cc9ad'), 'LAPACKE_sgesvd': (8685, 8688, '83158a7deb970acfcd638cfaa5575706a43fea64a47318c3826cc8e22f8d0f0f'), 'LAPACKE_sgesvd_work': (8691, 8695, '58bbed84a5a7bc2c5b378f4028df302570a4bd8bc0deb47b8629a37eeb16683e'), 'LAPACKE_zgesvd': (12121, 12125, 'f582b45fcd99472c2e0b87c83a7ee434c7e1da244107ba8c8a6cb5de170c7d44'), 'LAPACKE_zgesvd_work': (12128, 12134, 'c4b5da99a16143276fcbb9b58ee4329eb2293264db0cd68f07bdeba5c94189a9')}})
_GESVD_LP64_IDS = ('gesvd-lp64-s-high', 'gesvd-lp64-s-work', 'gesvd-lp64-d-high', 'gesvd-lp64-d-work', 'gesvd-lp64-c-high', 'gesvd-lp64-c-work', 'gesvd-lp64-z-high', 'gesvd-lp64-z-work')
_ROUTINES['svd.decompose'] = ('gesvd', 'raw_gesvd_profile_defaults', (('matrix', ('a', 'm', 'n', 'lda', 'matrix_layout')), ('singular_values', ('s', 'm', 'n')), ('left_vectors', ('u', 'm', 'n', 'ldu', 'jobu', 'matrix_layout')), ('right_vectors', ('vt', 'm', 'n', 'ldvt', 'jobvt', 'matrix_layout')), ('jobs', ('jobu', 'jobvt'))), GESVD_SEMANTIC_CONTRACTS)
BINDINGS = MappingProxyType({**BINDINGS, **_records('mkl2026.lp64', _GESVD_LP64_IDS, ('svd.decompose',))})
GESVD_SIGNATURE_INVENTORY_SHA256 = '505babc8918b36dbbed7a4e5ada6bdfe5266703bbe281561fbc453b0170c522f'
GESVD_SOURCE_DEPENDENCY_PATHS = ('src/interop/lapacke_gesvd.zig', 'src/interop/lapacke_gesvd_policy.zig', 'src/lapack/core/orthonormal_completion.zig', 'src/lapack/core/bidiagonal_svd.zig', 'src/lapack/core/complex_bidiagonal_svd.zig', 'src/lapack/core/bidiagonal_partial.zig')
SETS = MappingProxyType({**SETS,
    'gesvd-ordinary-lp64-v1': MappingProxyType({'profile': 'mkl2026.lp64', 'target': TARGET_ID, 'bindings': _GESVD_LP64_IDS}),
    'potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-gesvd-ordinary-lp64-v1': MappingProxyType({'profile': 'mkl2026.lp64', 'target': TARGET_ID, 'bindings': (*SETS['potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-ordinary-lp64-v1']['bindings'], *_GESVD_LP64_IDS)}),
    'potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-complex-gelsd-gesvd-ordinary-lp64-v1': MappingProxyType({'profile': 'mkl2026.lp64', 'target': TARGET_ID, 'bindings': (*SETS['potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-complex-gelsd-ordinary-lp64-v1']['bindings'], *_GESVD_LP64_IDS)}),
    'potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-geqrf-ormqr-unmqr-orgqr-ungqr-gesvd-ordinary-lp64-v1': MappingProxyType({'profile': 'mkl2026.lp64', 'target': TARGET_ID, 'bindings': (*SETS['potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-geqrf-ormqr-unmqr-orgqr-ungqr-ordinary-lp64-v1']['bindings'], *_GESVD_LP64_IDS)}),
    'potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-geqrf-ormqr-unmqr-orgqr-ungqr-complex-gelsd-gesvd-ordinary-lp64-v1': MappingProxyType({'profile': 'mkl2026.lp64', 'target': TARGET_ID, 'bindings': (*SETS['potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv-geqrf-ormqr-unmqr-orgqr-ungqr-complex-gelsd-ordinary-lp64-v1']['bindings'], *_GESVD_LP64_IDS)}),
})

# Four-scalar POSV is an additive selection; it owns no numerical resources.
POSV_SEMANTIC_CONTRACTS = (
    'reference-v3.12.1-posv-staged-high-work-row-column-control-v1',
    'posv-zero-rhs-still-factors-matrix-v1',
    'posv-positive-info-preserves-rhs-own-unblocked-partial-factor-v1',
    'ordinary-complex-finite-imaginary-diagonal-ignored-v1',
    'single-admitted-driver-existing-potrf-potrs-core-v1',
    *SEMANTIC_CONTRACTS[1:],
)
DECLARATIONS = MappingProxyType({**DECLARATIONS, **{'LAPACKE_sposv': (9867, 9870, '3da5498e0d96e6f83d0b4e7e076932ea8a6cffa84be884715e2389480c86a1b9'), 'LAPACKE_sposv_work': (9872, 9875, 'e0c29f7dea51f08e69d9866a55c53c00063c2a4f39e8840fd8f90ad95fa0cf13'), 'LAPACKE_dposv': (6383, 6386, '5beeef5b6686917ce785a3493ceedb62ce9e9e0776f92aeeb1db20aef017c11a'), 'LAPACKE_dposv_work': (6388, 6391, 'd9f8878b33143816356b942eebc7d27ee459b39c49c487c8e7b9f2f325cb0e3d'), 'LAPACKE_cposv': (2947, 2951, '5451290f907df149af9afb6913337e470821972ca90415fe9dd2f00d17e692f4'), 'LAPACKE_cposv_work': (2953, 2957, 'e45b48e12efb796195280c192774df52c0e77ff0e461ded7a03c06e8209ddd60'), 'LAPACKE_zposv': (13984, 13988, '9eff3df45f791b5e69dd59794075390c740347ee2fa909220ca1ada7900f2bcc'), 'LAPACKE_zposv_work': (13990, 13994, '2f876a9d291c7918ffb81103a23d460e22d53076ea00c9f74108f44290014d9d')}})
_ROUTINES['cholesky.driver'] = (
    'posv', 'raw_posv_profile_defaults',
    (('matrix', ('a', 'n', 'lda', 'matrix_layout')),
     ('rhs', ('b', 'n', 'nrhs', 'ldb', 'matrix_layout')),
     ('triangle', ('uplo',))), POSV_SEMANTIC_CONTRACTS,
)
_POSV_IDS = {
    width: tuple('posv-' + width + '-' + scalar + '-' + level
                 for scalar in 'sdcz' for level in ('high', 'work'))
    for width in ('lp64', 'ilp64')
}
BINDINGS = MappingProxyType({**BINDINGS, **{
    key: value for width in ('lp64', 'ilp64')
    for key, value in _records('mkl2026.' + width, _POSV_IDS[width], ('cholesky.driver',)).items()
}})
# Only the two Cholesky subsets and the nine existing install selections combine
# with POSV. No arbitrary set names, scalar domains or fallback ABI are accepted.
_POSV_BASE_SETS = (
    'potrf-potrs-ordinary-lp64-v1',
    'potrf-potrs-ordinary-ilp64-v1',
    'potrf-potrs-getrf-getrs-gesv-stev-gelsd-ordinary-ilp64-v1',
    *('potrf-potrs-getrf-getrs-gesv-stev-gelsd-heev-hegv'
      + ('-geqrf-ormqr-unmqr-orgqr-ungqr' if qr else '')
      + ('-complex-gelsd' if gelsd else '')
      + ('-gesvd' if svd else '') + '-ordinary-lp64-v1'
      for qr in (False, True) for gelsd in (False, True) for svd in (False, True)),
)
SETS = MappingProxyType({**SETS, **{
    base.replace('-ordinary-', '-posv-ordinary-'): MappingProxyType({
        'profile': SETS[base]['profile'], 'target': TARGET_ID,
        'bindings': (*SETS[base]['bindings'], *_POSV_IDS[SETS[base]['profile'].split('.')[1]]),
    }) for base in _POSV_BASE_SETS
}})

# Four-scalar triangular solve adds no numerical or resource owner.
TRTRS_SEMANTIC_CONTRACTS = (
    'reference-v3.12.1-trtrs-staged-high-work-row-column-control-v1',
    'triangular-unit-diagonal-and-opposite-triangle-nonread-v1',
    'trtrs-zero-rhs-nonunit-diagonal-still-checked-v1',
    'trtrs-first-exact-zero-positive-info-preserves-rhs-v1',
    'native-width-common-triangular-ieee-core-shared-lu-legs-v1',
    'single-admitted-trtrs-existing-context-scratch-copyback-cleanup-v1',
    *SEMANTIC_CONTRACTS[1:],
)
DECLARATIONS = MappingProxyType({**DECLARATIONS, **{'LAPACKE_strtrs': (11287, 11290, '71d3c391d9d0d86a2bb6233fe3fa7115eac346a07464628364637211f18a4ce5'), 'LAPACKE_strtrs_work': (11292, 11296, '60b948debe0c67656ea1a1efc875ee5a6030eccd6585bc45543a64479a096683'), 'LAPACKE_dtrtrs': (7847, 7850, 'e4dfc3467045403bee6f72045ad7027e65c606d283113ff342acc1ebb21a5c9e'), 'LAPACKE_dtrtrs_work': (7852, 7856, '91115fd9537002a42aa9c2a573aea7c7df73856d01358045fdaa06aa60413b12'), 'LAPACKE_ctrtrs': (4147, 4151, '7b852afdf2019ad79690c2d1ffacac91e5958a3b919c7a4357b542a830557683'), 'LAPACKE_ctrtrs_work': (4153, 4157, 'c729827b5b3540d6cbd167eee877b8c6e85dad81370a24e13272f6e4fa5cfdbf'), 'LAPACKE_ztrtrs': (15206, 15210, '77a06f1524e81201daf444bad991f0828d8a81920265b788d0116e1cfba6fbc0'), 'LAPACKE_ztrtrs_work': (15212, 15216, '81b4b8fe8e0c275d5eefd842636d886ff3fe0079f694a20ea6354cb7113e399f')}})
_ROUTINES['triangular.solve'] = ('trtrs', 'raw_trtrs_profile_defaults', (('factor', ('a', 'n', 'lda', 'matrix_layout')),
         ('rhs', ('b', 'n', 'nrhs', 'ldb', 'matrix_layout')),
         ('triangle', ('uplo',)), ('operation', ('trans',)),
         ('diagonal_kind', ('diag',))), TRTRS_SEMANTIC_CONTRACTS)
_TRTRS_IDS = {
    width: tuple('trtrs-' + width + '-' + scalar + '-' + level
                 for scalar in 'sdcz' for level in ('high', 'work'))
    for width in ('lp64', 'ilp64')
}
BINDINGS = MappingProxyType({**BINDINGS, **{
    key: value for width in ('lp64', 'ilp64')
    for key, value in _records('mkl2026.' + width, _TRTRS_IDS[width], ('triangular.solve',)).items()
}})
# Explicit finite surface: standalone plus each reviewed install/Cholesky base,
# with POSV off/on. Arbitrary historical combinations remain unaccepted.
_TRTRS_BASE_SETS = (
    *_POSV_BASE_SETS,
    *(base.replace('-ordinary-', '-posv-ordinary-') for base in _POSV_BASE_SETS),
)
SETS = MappingProxyType({**SETS, **{
    base.replace('-ordinary-', '-trtrs-ordinary-'): MappingProxyType({
        'profile': SETS[base]['profile'], 'target': TARGET_ID,
        'bindings': (*SETS[base]['bindings'], *_TRTRS_IDS[SETS[base]['profile'].split('.')[1]]),
    }) for base in _TRTRS_BASE_SETS
}, **{
    'trtrs-ordinary-' + width + '-v1': MappingProxyType({
        'profile': 'mkl2026.' + width, 'target': TARGET_ID, 'bindings': _TRTRS_IDS[width],
    }) for width in ('lp64', 'ilp64')
}})

# Ordinary inverse declarations forward to the same admitted numerical owner.
TRTRI_SEMANTIC_CONTRACTS = (
    'reference-v3.12.1-trtri-high-work-row-column-boundary-v1',
    'triangular-inverse-unit-diagonal-and-opposite-triangle-nonread-v1',
    'trtri-first-exact-zero-positive-info-preserves-matrix-v1',
    'trtri-own-wide-column-workspace-before-storage-narrow-v1',
    'trtri-own-intrinsic-work-oom-1010-transpose-oom-1011-v1',
    'single-admitted-trtri-existing-context-scratch-copyback-cleanup-v1',
    *SEMANTIC_CONTRACTS[1:],
)
DECLARATIONS = MappingProxyType({**DECLARATIONS, **{'LAPACKE_strtri': (11279, 11281, '087c5d87761917479d8a63c73a0330a39e3d871466e9c5c1e82375310e469157'), 'LAPACKE_strtri_work': (11283, 11285, '3ca6b00d1edb744602fd33993a253857c70d5e9647a568d5bb9dc51d68349169'), 'LAPACKE_dtrtri': (7839, 7841, '3e8e102b337818f187610fe4351b79d0a329b683b34f2736fe2c78c60ccdc1c6'), 'LAPACKE_dtrtri_work': (7843, 7845, '2a23decde8ad8d9c295f68d5a40939e2b37fdcded2560cc6009bf92a43f94f5e'), 'LAPACKE_ctrtri': (4138, 4140, 'b0e5c9b5806b93877fbb108e258913d55742ca0baad454d8dcb81d4ad9c64ac8'), 'LAPACKE_ctrtri_work': (4142, 4145, '16fb33aeaddef7d8f9a7c287c3da2982653bc8ad9c2bf9183a161e672c0da587'), 'LAPACKE_ztrtri': (15197, 15199, 'b8ce1b71895e4eae58e4980d8f1b184e01ece4d6188a75359a31ec715797c3d4'), 'LAPACKE_ztrtri_work': (15201, 15204, 'a4885b9279a33aa8bba9864d53ff57a30aefe5062408582bd48196115ddb394f')}})
_ROUTINES['triangular.inverse'] = ('trtri', 'raw_trtri_profile_defaults', (('matrix', ('a', 'n', 'lda', 'matrix_layout')),
         ('triangle', ('uplo',)), ('diagonal_kind', ('diag',))), TRTRI_SEMANTIC_CONTRACTS)
_TRTRI_IDS = {
    width: tuple('trtri-' + width + '-' + scalar + '-' + level
                 for scalar in 'sdcz' for level in ('high', 'work'))
    for width in ('lp64', 'ilp64')
}
BINDINGS = MappingProxyType({**BINDINGS, **{
    key: value for width in ('lp64', 'ilp64')
    for key, value in _records('mkl2026.' + width, _TRTRI_IDS[width], ('triangular.inverse',)).items()
}})
# Extend exactly the already accepted finite sets, plus two standalone inverse
# surfaces. Reserved full profiles and the two historical minimal sets stay shut.
_TRTRI_BASE_SETS = tuple(sorted(name for name in SETS
    if name not in ('potrf-potrs-ordinary-lp64-v1', 'potrf-potrs-ordinary-ilp64-v1')))
SETS = MappingProxyType({**SETS, **{
    base.replace('-ordinary-', '-trtri-ordinary-'): MappingProxyType({
        'profile': SETS[base]['profile'], 'target': TARGET_ID,
        'bindings': (*SETS[base]['bindings'], *_TRTRI_IDS[SETS[base]['profile'].split('.')[1]]),
    }) for base in _TRTRI_BASE_SETS
}, **{
    'trtri-ordinary-' + width + '-v1': MappingProxyType({
        'profile': 'mkl2026.' + width, 'target': TARGET_ID, 'bindings': _TRTRI_IDS[width],
    }) for width in ('lp64', 'ilp64')
}})

# Generated GETRI boundaries delegate to the already qualified shared owner.
GETRI_SEMANTIC_CONTRACTS = (
    'reference-v3.12.1-getri-high-work-query-row-column-control-v1',
    'getri-first-n-minus-one-pivot-prefix-only-and-singular-nonread-v1',
    'getri-public-work-query-upward-encoding-separate-wide-output-v1',
    'getri-zero-diagonal-preserves-factor-and-skips-intrinsic-work-v1',
    'getri-full-output-before-any-free-and-operation-end-v1',
    'getri-own-public-wide-oom-1010-transpose-oom-1011-v1',
    'single-admitted-getri-high-query-through-execution-cleanup-v1',
    *SEMANTIC_CONTRACTS[1:],
)
DECLARATIONS = MappingProxyType({**DECLARATIONS, **{'LAPACKE_sgetri': (8793, 8795, 'dde144fe87cc8b4f02383c53a9710c67eccc24dacc9c60751de8c74c8d447d73'), 'LAPACKE_sgetri_work': (8797, 8800, '4fa4739127d2ad8af45aa8115e9414ea969be87f0b8255eb11118fa68c4ab2c8'), 'LAPACKE_dgetri': (5298, 5300, '5c34425517cc5cf0784fae048d45d9192b8f55e0741e27929fc10ae5184d526d'), 'LAPACKE_dgetri_work': (5302, 5305, '317409899c296ac97fee4bce78e4480490b784f1f1423b5a314e611b0f0f44eb'), 'LAPACKE_cgetri': (1239, 1242, '9526cdc58df71caf5fe934fddf2a4bb37d36254bf7cb68317b7aeb2ab95c5a56'), 'LAPACKE_cgetri_work': (1244, 1248, '1f675c76297ff20951f48fbc7fad737a24aa50d96eefc4f84a683ccb28fc263c'), 'LAPACKE_zgetri': (12251, 12254, '38aff14c15b6dd13aacbbffadb7451668d1b5957bd5a7cb94c2150251aa5f986'), 'LAPACKE_zgetri_work': (12256, 12260, '61e832527f09a1c0597fa85867d2b39af5c4a85fc4cdeefaaacff0f657f4997c')}})
_ROUTINES['lu.inverse'] = ('getri', 'raw_getri_profile_defaults', (('matrix', ('a', 'n', 'lda', 'matrix_layout')), ('pivots', ('ipiv', 'n'))), GETRI_SEMANTIC_CONTRACTS)
_GETRI_IDS = {
    width: tuple('getri-' + width + '-' + scalar + '-' + level
                 for scalar in 'sdcz' for level in ('high', 'work'))
    for width in ('lp64', 'ilp64')
}
BINDINGS = MappingProxyType({**BINDINGS, **{
    key: value for width in ('lp64', 'ilp64')
    for key, value in _records('mkl2026.' + width, _GETRI_IDS[width], ('lu.inverse',)).items()
}})
# Capture the prior finite surface before appending; never derive from the
# resulting acceptance table or grow earlier optional families recursively.
_GETRI_BASE_SETS = tuple(sorted(name for name in SETS
    if name not in ('potrf-potrs-ordinary-lp64-v1', 'potrf-potrs-ordinary-ilp64-v1')))
SETS = MappingProxyType({**SETS, **{
    base.replace('-ordinary-', '-getri-ordinary-'): MappingProxyType({
        'profile': SETS[base]['profile'], 'target': TARGET_ID,
        'bindings': (*SETS[base]['bindings'], *_GETRI_IDS[SETS[base]['profile'].split('.')[1]]),
    }) for base in _GETRI_BASE_SETS
}, **{
    'getri-ordinary-' + width + '-v1': MappingProxyType({
        'profile': 'mkl2026.' + width, 'target': TARGET_ID, 'bindings': _GETRI_IDS[width],
    }) for width in ('lp64', 'ilp64')
}})
