# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Generate declaration/forwarding components without duplicating base profiles."""
import argparse
import json
from pathlib import Path
import subprocess
from lapacke_components import ROOT, TARGET, PROFILES, COMPONENTS, manifest_for, compose

def outputs(profile, component, target, zig='zig'):
    manifest = manifest_for(profile, component, target)
    template_name = {'potri': 'lapacke_component.zig.in', 'syev': 'symmetric_component_lp64.zig.in',
                     'sygv': 'symmetric_generalized_component_lp64.zig.in',
                     'controls': 'lapacke_controls.zig.in', 'evd': 'evd_component_lp64.zig.in',
                     'gvd': 'gvd_component_lp64.zig.in', 'gels': 'gels_component_lp64.zig.in', 'gelss': 'gelss_component_lp64.zig.in'}[component]
    template = (ROOT / 'tools/interface_templates' / template_name).read_text()
    for token in ('Context.init', 'std.heap', 'invertNonsingular', 'thread_pool'):
        if token in template:
            raise ValueError('Forwarding template must not own resources or mathematics')
    wide = profile.endswith('.ilp64')
    code = template.replace('@WIRE@', 'c_longlong' if wide else 'c_int').replace('@INTERNAL@', 'i64' if wide else 'i32').replace('@BYTES@', '8' if wide else '4')
    ctype = {'f32': 'f32', 'f64': 'f64', 'complex_f32': 'C', 'complex_f64': 'Z'}
    if component == 'controls':
        exports = ['    @export(&' + v['configuration_forward'] + ', .{ .name = "' + v['symbol'] + '" });'
                   for v in manifest['plan']['bindings']]
    else:
        frontend = {'potri': 'CholeskyInverse', 'syev': 'SymmetricStandard',
                    'sygv': 'GeneralizedSymmetricStandard', 'evd': 'EvdStandard', 'gvd': 'GvdStandard', 'gels': 'GelsStandard', 'gelss': 'GelssStandard'}[component]
        exports = ['    @export(&' + frontend + '(' + ctype[v['scalar']] + ', .' + v['level'] + ').call, .{ .name = "' + v['symbol'] + '" });' for v in manifest['plan']['bindings']]
    code = code.replace('@EXPORTS@', '\n'.join(exports))
    code = subprocess.run([zig, 'fmt', '--stdin'], input=code, text=True, capture_output=True, check=True).stdout
    guard = 'ZYNUM_LAPACKE_' + component.upper() + '_' + ('ILP64' if wide else 'LP64') + '_COMPONENT_V1_H'
    header = ['/* Generated forwarding component; include standalone or original MKL first. */',
        '#ifndef ' + guard, '#define ' + guard, '#include "lapacke_base.h"',
        '#ifdef __cplusplus', 'extern "C" {', '#endif',
        *[v['declaration'] for v in manifest['plan']['bindings']],
        '#ifdef __cplusplus', '}', '#endif', '#endif', '']
    return {'exports.zig': code, 'lapacke_' + component + '.h': '\n'.join(header),
        'lapacke.h': '#pragma once\n#include "lapacke_base.h"\n#include "lapacke_' + component + '.h"\n',
        'abi_manifest.json': json.dumps(manifest, indent=2) + '\n',
        'exports.def': 'EXPORTS\n' + ''.join('    ' + n + '\n' for n in manifest['plan']['symbols'])}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=PROFILES)
    parser.add_argument('--component', choices=COMPONENTS)
    parser.add_argument('--target-contract')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--zig', default='zig')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--emit-manifest', type=Path,
                        help='After --check, emit the full v1 manifest (custom in-tree cache: ZYNUM_MANIFEST_CACHE_DIR)')
    parser.add_argument('--compose-base', type=Path)
    parser.add_argument('--component-manifest', type=Path, action='append')
    parser.add_argument('--output-manifest', type=Path)
    parser.add_argument('--manifest-cache-dir', type=Path,
                        help=argparse.SUPPRESS)
    args = parser.parse_args()
    from generate_interfaces import (_canonical_path, check_outputs, emit_composed_manifest,
                                     emit_full_manifest, resolve_manifest, write_outputs)
    try:
        if args.manifest_cache_dir is not None and args.emit_manifest is None and args.compose_base is None:
            raise ValueError('--manifest-cache-dir requires --emit-manifest or --compose-base')
        if args.emit_manifest is not None and not args.check:
            raise ValueError('--emit-manifest requires --check')
        if args.compose_base is not None:
            if not args.component_manifest or args.output_manifest is None or args.profile or args.component or args.output or args.check or args.target_contract:
                raise ValueError('Composition requires only base/component manifests and one output manifest')
            value = compose(resolve_manifest(args.compose_base, args.zig),
                            [resolve_manifest(p, args.zig) for p in args.component_manifest])
            emit_composed_manifest(args.output_manifest, value, cache_dir=args.manifest_cache_dir)
            return
        if not args.profile or not args.component or args.target_contract != TARGET or args.output is None or args.component_manifest or args.output_manifest:
            raise ValueError('Generation requires an explicit reviewed profile/component/target/output')
        generated = outputs(args.profile, args.component, args.target_contract, args.zig)
        folder = Path('interface_components') / args.profile / (args.component + '-v1')
        output_root, expected = _canonical_path(args.output), generated
        development = output_root == ROOT / folder
        if development:
            output_root = ROOT
            expected = {(folder / name).as_posix(): text for name, text in generated.items()}
        if args.check:
            check_outputs(output_root, expected, development=development)
            if args.emit_manifest is not None:
                emit_full_manifest(args.emit_manifest, generated, cache_dir=args.manifest_cache_dir)
        else:
            write_outputs(output_root, expected, development=development)
        print(json.dumps({'component': args.component, 'profile': args.profile,
                          'functions': len(manifest_for(args.profile, args.component, args.target_contract)['plan']['bindings']),
                          'outputs': 5, 'runtime': 'pending'}))
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))

if __name__ == '__main__':
    main()
