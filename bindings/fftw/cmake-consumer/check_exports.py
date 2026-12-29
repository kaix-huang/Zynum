# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Verify the installed FFTW SDK's actual public static/shared symbols."""
import argparse
import json
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path)
    parser.add_argument('--nm', default='nm')
    args = parser.parse_args()
    manifest = json.loads((args.prefix / 'include/zynum/fftw/abi_manifest.json').read_text())
    expected = set(manifest['symbols'])
    if (manifest['schema'] != 'zynum-fftw-sdk-abi-v1' or
            manifest['profile'] != 'fftw3.f64.serial-v1' or len(expected) != 48 or
            len(expected) != len(manifest['symbols']) or not all(name.startswith('fftw_') for name in expected)):
        raise ValueError('invalid ABI manifest')
    library_dir = args.prefix / 'lib'
    apple = manifest['target'] == 'apple-arm64-default-c-v1'
    if not apple and manifest['target'] != 'linux-x86_64-sysv-lp64-v1':
        raise ValueError('unsupported target contract')
    for linkage in ('static', 'shared'):
        shared = linkage == 'shared'
        if apple:
            flags = ['-gU']
            path = library_dir / ('libzynum_fftw.dylib' if shared else 'libzynum_fftw.a')
            tool_symbols = {'___dso_handle', '__mh_dylib_header'} if shared else set()
            public = {'_' + name for name in expected}
        else:
            flags = ['--defined-only', '--extern-only'] + (['-D'] if shared else [])
            path = library_dir / ('libzynum_fftw.so.1' if shared else 'libzynum_fftw.a')
            tool_symbols = {'ZYNUM_FFTW_1'} if shared else set()
            public = expected
        result = subprocess.run([args.nm, *flags, str(path)], stdout=subprocess.PIPE,
                                check=True, text=True)
        actual = {line.split()[-1].split('@')[0] for line in result.stdout.splitlines()
                  if len(line.split()) >= 3}
        missing = public - actual
        extra = actual - public - tool_symbols
        if missing or extra:
            raise ValueError(f'{linkage}: missing {sorted(missing)}, extra {sorted(extra)}')
        print(f'{linkage}: exact {len(public)} selected public symbols')


if __name__ == '__main__':
    main()
