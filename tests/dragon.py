"""Compile the pinned gpu2 dragon scene and the original TLAS traversal loop."""
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

root = Path("cpp-reference")
scene = (root / "examples/tiny_bvh_gpu2.cpp").read_text()
source = (root / "kernels/traverse_tlas.cl").read_text()

def section(first, last):
    a = scene.index(first)
    return scene[a:scene.index(last, a)]

with TemporaryDirectory() as tmp:
    dest = Path(tmp)
    (dest / 'scene.inc').write_text(
        section('#define GRIDSIZE', '// This application') +
        section('static BVH8_CWBVH dragon;', 'static Kernel') +
        section('void AddMesh(', 'void AddQuad(') +
        'void build() {\n' + section('// load dragon mesh', '// create OpenCL buffers for BVH') + '}\n')
    # C++ vector constructors and component syntax. The host adapter dispatches
    # each BLAS query to the original C++ compressed wide traversal.
    for v in ['O4','rD4','D4','lmin','lmax','rmin','rmax']:
        source = source.replace(v+'.xyz', 'float3('+v+')')
    source = source.replace('(float3)(', 'float3(').replace('(float4)(', 'float4(')
    (dest / 'tlas.inc').write_text(source.replace('struct Instance*','BLASInstance*'))
    cmd = [os.getenv('CXX','c++'),'-std=c++17','-pthread','-ffp-contract=off','-O2',
           '-Icpp-reference','-I'+tmp,'tests/dragon.cpp','-o',sys.argv[1]]
    if '--precomputed' in sys.argv:
        cmd += ['-DCWBVH_COMPRESSED_TRIS']
    if '--opencl' in sys.argv:
        cmd += ['-DDRAGON_OPENCL'] + (['-framework','OpenCL'] if sys.platform=='darwin' else ['-lOpenCL'])
    subprocess.run(cmd, check=True)
