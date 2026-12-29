# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Render a portable serial double-precision FFTW SDK ABI."""
import argparse
import hashlib
import json
import re
from pathlib import Path

PROFILE = 'fftw3.f64.serial-v1'
APPLE = 'apple-arm64-default-c-v1'
LINUX = 'linux-x86_64-sysv-lp64-v1'
# The canonical projection accepts only the reviewed declaration fields, so
# the SDK's ABI inputs are identical in the development and release trees.
FIELDS = ('functions', 'r2r_kinds', 'constants')
REVIEWED_DECLARATIONS = 'bd6b014ba9b2f5a06bd6ec43e2bff91f546bf72cdca2333eb564d7ada4170027'
REVIEWED_EXPORTS = 'e9781f35003823034e358b10fac944892d556a027931db0317f07fefc5b6455a'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical_projection(source):
    projection = {key: source[key] for key in FIELDS}
    encoded = json.dumps(projection, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('ascii')
    if sha(encoded) != REVIEWED_DECLARATIONS:
        raise ValueError('FFTW SDK declaration projection requires ABI review')
    return projection


def render_header(projection, target):
    if target == APPLE:
        guard = '#if !defined(__APPLE__) || !defined(__aarch64__)'
        diagnostic = 'Selected FFTW ABI profile requires Apple arm64'
    elif target == LINUX:
        guard = '#if !defined(__linux__) || !defined(__x86_64__) || !defined(__LP64__) || !defined(__ELF__)'
        diagnostic = 'Selected FFTW ABI profile requires Linux x86-64 SysV LP64'
    else:
        raise ValueError('unsupported SDK target')
    kinds = sorted(projection['r2r_kinds'].items(), key=lambda item: item[1])
    h = [
        '// Copyright (C) 2026 Zynum contributors',
        '// SPDX-License-Identifier: LGPL-3.0-or-later',
        '/* Generated Zynum serial double-precision FFTW SDK subset. */',
        '/* Include standalone, or AFTER the original fftw3.h if using both. */',
        '#ifndef ZYNUM_FFTW3_F64_SERIAL_V1_H',
        '#define ZYNUM_FFTW3_F64_SERIAL_V1_H',
        '#define ZYNUM_FFTW_ABI_VERSION 1',
        '#include <stddef.h>',
        guard,
        f'#error "{diagnostic}"',
        '#endif',
        '#ifndef FFTW3_H',
        '#if !defined(FFTW_NO_Complex) && defined(_Complex_I) && defined(complex) && defined(I)',
        'typedef double _Complex fftw_complex;',
        '#else',
        'typedef double fftw_complex[2];',
        '#endif',
        'typedef struct fftw_plan_s *fftw_plan;',
        'struct fftw_iodim_do_not_use_me { int n, is, os; };',
        'typedef struct fftw_iodim_do_not_use_me fftw_iodim;',
        'struct fftw_iodim64_do_not_use_me { ptrdiff_t n, is, os; };',
        'typedef struct fftw_iodim64_do_not_use_me fftw_iodim64;',
        'enum fftw_r2r_kind_do_not_use_me {',
        ',\n'.join(f'    FFTW_{name} = {value}' for name, value in kinds),
        '};',
        'typedef enum fftw_r2r_kind_do_not_use_me fftw_r2r_kind;',
        '#endif',
    ]
    for name, value in sorted(projection['constants'].items()):
        suffix = '' if name in ('FFTW_FORWARD', 'FFTW_BACKWARD') else 'U'
        h += [f'#ifndef {name}', f'#define {name} ({value}{suffix})', '#endif']
    h += [
        '#ifdef __cplusplus',
        '#define ZYNUM_FFTW_ASSERT static_assert',
        '#define ZYNUM_FFTW_ALIGN alignof',
        '#else',
        '#define ZYNUM_FFTW_ASSERT _Static_assert',
        '#define ZYNUM_FFTW_ALIGN _Alignof',
        '#endif',
        *(f'ZYNUM_FFTW_ASSERT(({name}) == ({value}), "{name} value");'
          for name, value in sorted(projection['constants'].items())),
        *(f'ZYNUM_FFTW_ASSERT(FFTW_{name} == {value}, "FFTW_{name} value");'
          for name, value in kinds),
        'ZYNUM_FFTW_ASSERT(sizeof(int) == 4 && sizeof(unsigned) == 4, "FFTW integer ABI");',
        'ZYNUM_FFTW_ASSERT(sizeof(size_t) == 8 && sizeof(fftw_plan) == 8, "FFTW pointer ABI");',
        'ZYNUM_FFTW_ASSERT(sizeof(double) == 8 && sizeof(fftw_complex) == 16 && ZYNUM_FFTW_ALIGN(fftw_complex) == 8, "FFTW complex ABI");',
        'ZYNUM_FFTW_ASSERT(sizeof(fftw_r2r_kind) == 4 && ZYNUM_FFTW_ALIGN(fftw_r2r_kind) == 4, "FFTW enum ABI");',
        'ZYNUM_FFTW_ASSERT(sizeof(fftw_iodim) == 12 && ZYNUM_FFTW_ALIGN(fftw_iodim) == 4 && offsetof(fftw_iodim, is) == 4 && offsetof(fftw_iodim, os) == 8, "FFTW guru ABI");',
        'ZYNUM_FFTW_ASSERT(sizeof(fftw_iodim64) == 24 && ZYNUM_FFTW_ALIGN(fftw_iodim64) == 8 && offsetof(fftw_iodim64, is) == 8 && offsetof(fftw_iodim64, os) == 16, "FFTW guru64 ABI");',
        '#undef ZYNUM_FFTW_ASSERT',
        '#undef ZYNUM_FFTW_ALIGN',
        '#ifdef __cplusplus',
        'extern "C" {',
        '#endif',
    ]
    h += [f"{item['returns']} {item['symbol']}({item['parameters']});" for item in projection['functions']]
    h += ['#ifdef __cplusplus', '}', '#endif', '#endif']
    return '\n'.join(h) + '\n'


def render(profile, template_bytes, target):
    projection = canonical_projection(profile)
    if sha(template_bytes) != REVIEWED_EXPORTS:
        raise ValueError('FFTW SDK export template requires ABI review')
    template = template_bytes.decode('utf-8')
    symbols = [item['symbol'] for item in projection['functions']]
    names = re.findall(r'export fn (fftw_[a-zA-Z0-9_]+)\(', template)
    if len(symbols) != 48 or len(set(symbols)) != 48 or sorted(names) != sorted(symbols):
        raise ValueError('runtime exports differ from the reviewed FFTW SDK declaration surface')
    manifest = {
        'schema': 'zynum-fftw-sdk-abi-v1',
        'profile': PROFILE,
        'target': target,
        'symbols': symbols,
        'source_hashes': {
            'fftw_profile_projection_sha256': REVIEWED_DECLARATIONS,
            'fftw_exports.zig.in': REVIEWED_EXPORTS,
            'generate.py': sha(Path(__file__).read_bytes()),
        },
        'full_fftw_compatibility': False,
        'runtime_exported': True,
        'status': 'serial-double-precision-sdk',
        'layout_contract': {
            'int_bits': 32, 'size_t_bits': 64, 'ptrdiff_t_bits': 64,
            'pointer_bits': 64, 'double_bits': 64,
            'complex_size_bytes': 16, 'complex_alignment_bytes': 8,
            'r2r_kind_size_bytes': 4,
            'iodim_size_bytes': 12, 'iodim64_size_bytes': 24,
        },
        'resource_policy': 'standalone reference-compatible Core, process-lifetime owner',
        'header_include_order': 'standalone or original fftw3.h first',
    }
    return {
        'fftw3.h': render_header(projection, target).encode('utf-8'),
        'exports.zig': template_bytes,
        'exports.macho': ''.join(f'_{name}\n' for name in symbols).encode('utf-8'),
        'exports.map': ('ZYNUM_FFTW_1 {\n    global:\n' + ''.join(f'        {name};\n' for name in symbols) + '    local: *;\n};\n').encode('utf-8'),
        'abi_manifest.json': (json.dumps(manifest, indent=2) + '\n').encode('utf-8'),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('template', type=Path)
    parser.add_argument('target', choices=[APPLE, LINUX])
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    outputs = render(json.loads(args.profile.read_text()), args.template.read_bytes(), args.target)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, content in outputs.items():
        (args.output / name).write_bytes(content)


if __name__ == '__main__':
    main()
