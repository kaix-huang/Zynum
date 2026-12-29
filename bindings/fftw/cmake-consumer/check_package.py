# Copyright (C) 2026 Zynum contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""Check installed FFTW SDK discovery, including moved prefixes."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', type=Path)
    parser.add_argument('--cmake', default='cmake')
    args = parser.parse_args()
    prefix = args.prefix.resolve()
    with tempfile.TemporaryDirectory(prefix='zynum-fftw-discovery-') as directory:
        root = Path(directory)

        def copy(name):
            destination = root / name
            shutil.copytree(prefix, destination, symlinks=True)
            return destination

        def find(path, components='shared'):
            return (f'set(ZynumFFTW_DIR "{path.as_posix()}/lib/cmake/ZynumFFTW")\n'
                    f'find_package(ZynumFFTW CONFIG REQUIRED COMPONENTS {components})\n')

        def probe(name, body, expected='', subdirs=None):
            source = root / (name + '-source')
            source.mkdir()
            (source / 'CMakeLists.txt').write_text(
                'cmake_minimum_required(VERSION 3.24)\nproject(Probe LANGUAGES C)\n' + body)
            for subdir, content in (subdirs or {}).items():
                (source / subdir).mkdir()
                (source / subdir / 'CMakeLists.txt').write_text(content)
            result = subprocess.run([args.cmake, '-S', str(source), '-B', str(root / name)],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if bool(result.returncode) != bool(expected) or expected not in ' '.join(result.stdout.split()):
                raise RuntimeError(f'probe {name} failed:\n{result.stdout}')
            print(f'{name}: passed')

        moved = copy('relocated FFTW SDK')
        probe('relocated', find(moved, 'static') + find(moved, 'shared OPTIONAL_COMPONENTS mpi') +
              'if(NOT TARGET ZynumFFTW::static OR NOT TARGET ZynumFFTW::shared OR TARGET ZynumFFTW::mpi)\n'
              '  message(FATAL_ERROR "Incorrect discovery")\nendif()\n')
        probe('conflicting-prefix', find(moved) + find(prefix), 'Select one ZynumFFTW installation')
        probe('conflicting-sibling-prefix', 'add_subdirectory(a)\nadd_subdirectory(b)\n',
              'Select one ZynumFFTW installation', {'a': find(moved), 'b': find(prefix)})
        probe('conflicting-abi', find(moved) +
              'set_property(TARGET ZynumFFTW::shared PROPERTY ZYNUM_FFTW_ABI 99)\n' + find(moved),
              'ZYNUM_FFTW_ABI=1')
        probe('unsupported-component', find(moved, 'mpi'), "Unavailable ZynumFFTW component 'mpi'")
        probe('unsupported-version', f'set(ZynumFFTW_DIR "{moved.as_posix()}/lib/cmake/ZynumFFTW")\n'
              'find_package(ZynumFFTW 99.0 CONFIG REQUIRED)\n', 'compatible with requested version')
        # Unknown system metadata can still be resolved from the compiler.
        # Test an incompatible processor and a conflicting target explicitly.
        probe('unsupported-architecture', 'set(CMAKE_SYSTEM_PROCESSOR riscv64)\n'
              'set(CMAKE_OSX_ARCHITECTURES "")\n'
              'set(CMAKE_C_COMPILER_TARGET "")\n'
              'set(CMAKE_C_COMPILER_ARCHITECTURE_ID "")\n' + find(moved),
              'Incompatible ZynumFFTW target ABI')
        probe('unsupported-compiler-target', 'set(CMAKE_C_COMPILER_TARGET x86_64-pc-windows-msvc)\n' +
              find(moved), 'Incompatible ZynumFFTW target ABI')
        incomplete = copy('missing-declarations')
        (incomplete / 'include/zynum/fftw/fftw3.h').unlink()
        probe('missing-header', find(incomplete), 'Missing SDK file')
        fortran = copy('fortran-include')
        include = fortran / 'include/zynum/fftw/fftw3.f03'
        include.write_text('! Foreign interface\n')
        probe('mismatched-fortran', find(fortran), 'Mismatched ZynumFFTW declaration')
        include.unlink()
        probe('missing-fortran', find(fortran), 'Missing SDK file')
        mismatch = copy('wrong-target')
        manifest = mismatch / 'include/zynum/fftw/abi_manifest.json'
        model = json.loads(manifest.read_text())
        model['target'] = 'different-target'
        manifest.write_text(json.dumps(model))
        probe('wrong-target', find(mismatch), 'Mismatched ZynumFFTW declaration')
        missing_static = copy('no-static-library')
        (missing_static / 'lib/libzynum_fftw.a').unlink()
        probe('missing-static', find(missing_static, 'static'), "Unavailable ZynumFFTW component 'static'")
        missing_shared = copy('no-shared-library')
        for library in (missing_shared / 'lib').glob('libzynum_fftw.*'):
            if library.name != 'libzynum_fftw.a':
                library.unlink()
        probe('missing-shared', find(missing_shared), "Unavailable ZynumFFTW component 'shared'")


if __name__ == '__main__':
    main()
