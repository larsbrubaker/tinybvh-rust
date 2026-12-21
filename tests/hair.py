"""Compile the pinned hair loader, camera and GPU BVH without a window."""
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

root = Path('cpp-reference')
source = (root / 'examples/tiny_bvh_gpu_hair.cpp').read_text()
def section(start, end):
    a = source.index(start)
    return source[a:source.index(end, a)]

with TemporaryDirectory() as tmp:
    Path(tmp, 'hair.inc').write_text(
        section('// View pyramid', '// Application init') +
        section('bool UpdateCamera(', '// Application Tick'))
    kernel = (root / 'kernels/rocap.cl').read_text()
    code = kernel[kernel.index('void rocap_segment_dc'):kernel.index('// Roving Capsules entry point')]
    Path(tmp, 'segments.inc').write_text(
        next(line for line in kernel.splitlines() if line.startswith('#define ROCAP_END_DUP')) +
        '\n' + code.replace('const global float4', 'const float4'))
    subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O2',
                    '-ffp-contract=off', '-pthread', '-Icpp-reference',
                    '-I'+tmp, str(Path(__file__).with_suffix('.cpp')),
                    '-o', sys.argv[1]], check=True)
