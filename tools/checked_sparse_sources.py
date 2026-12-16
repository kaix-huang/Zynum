# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Reviewed Sparse entry-source identity; not a complete compiler dependency closure."""
import hashlib
from pathlib import Path
from checked_sparse_schema import SparseProfileError

ROOT = Path(__file__).resolve().parents[1]
REVIEWED_SOURCES = {
    'include/zynum/checked/checked.h': '6d6ca6c9259d3b56612c1ed741c1b9deab3d3881f4f7147c1675107cc1a94c54',
    'src/blas/fp_environment.zig': 'c0827545b7b225367b2e2014b500a4ba11e571c203aac54b2608e900c4cdf8a7',
    'src/blas/scalar.zig': 'ac38488eed31e01e9f26e3a2b024243e64b882f357abbcdfff17b60a03addafe',
    'src/blas/types.zig': 'a005dba016020d8dd55bb5e9d9bdf364912ab1c0108751b6d6275746e1c8c975',
    'src/checked/abi_types.zig': 'd80b207134bc498e83f8bafa35b3024d810a81c07e46897a1218fa6e2b7adec7',
    'src/checked/implementation.zig': 'd2311082d31bcbda0165ceec8f31b99dec6cf8fc08c5cb7e1b6569ecf66a72d5',
    'src/checked_sparse.zig': '5b0221c98f5c23383e5a60cc21f1ea27e6e0e6bf8ca7b1bcd4c39b6e30d0b852',
    'src/facades/sparse.zig': 'ed881481c60bfe6917f4c1594d025202de72755b31c1aef8c8ec4d621622c09c',
    'src/numerics/dense.zig': '7049c885757404511992c32296ac086d50ecc6d2208ba14b7cb58e772a5c496e',
    'src/numerics/floating_point.zig': 'dca214f5b61c13b0533ec6dec0a61e47434cadca7785c011735eccb70f00b2ee',
    'src/numerics/storage.zig': '2b615abc2d108049e678e08e0280a9db42ee2e03fbc27494ee69725682ec7cf0',
    'src/numerics/synchronization.zig': '997ba34bf16c7945dbe3b220694f5eda98ca5f88fd181cdd8c25020d9d16cdf8',
    'src/patterns/operator.zig': 'd94c9ceb880d8b1559a8230d04b7e63764b30458eb5389b9df90d79b648d05e4',
    'src/sparse.zig': '7b3398d925138fa30f7f60ccb46a6adecc5d9f6cdf859bce8ab43cb8477fc16b',
    'src/sparse/core/product.zig': '8f11082daa04b4f9613134e967cc0fb3dc78659199652cb38d719e147defca8f',
    'src/sparse/operations.zig': '1d114797b8a55b918dd0df00c0f077e67d11fe4cf54a57d529632eb2667c2c33',
    'src/sparse/operator.zig': '18b643daef9dcde19795aae8c5fad1920f6a989de76ba255b5b91909dbaa6f9f',
    'src/sparse/pattern.zig': 'e3dbf386f043ad8cb444b38c6918eda1992caddab9089a11d810e837be6227fd',
    'src/sparse/plan.zig': 'cae39ef17e6cb3d7b3d9011aabcac3e5651a29fe9017d205aa3cd0e3702d3363',
    'src/sparse/scalar.zig': '38fbcd9ee593950826d640d58eaa537335531dfeefea3dc3ad7777dacbc5aedd',
    'src/sparse/views.zig': 'd77e6a9cf6ff8027f81876afd23812b43367ac6a6107c91a6a16fc1ad7fe26af',
    'tools/checked_abi_schema.py': '630982de39cc78943bc6a245f8188c3d32c49af0e8b2f302b20d9413f8d97a66',
    'tools/checked_complex_wire.py': '8aabb44c94f1f0f6fce466af19d26cde86616b9855e63b7c8b030e520f1ed730',
    'tools/checked_sparse_profile.py': 'a8484cbc9963c6c14c1c7baaf02bc411902af51acd936c1faf7ebf80165dc280',
    'tools/checked_sparse_schema.py': '48d1236432d37c1a27115df9eb4afb6d3238b826192775d0225472c5f2ad7f0a',
    'tools/numerical_operation_schema.py': '3d28ad4bc5f5cac7bbdeeb113e2bece9f1faddf7c82dc12ccbf0b0e591bacd75',
}


def verify_sources(root=ROOT):
    root = Path(root)
    for relative, expected in REVIEWED_SOURCES.items():
        source = root / relative
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise SparseProfileError('Reviewed Sparse source changed or missing: ' + relative)
    return {'scope': 'reviewed entry sources only; not full numerical dependency closure',
            'sha256': dict(REVIEWED_SOURCES)}
