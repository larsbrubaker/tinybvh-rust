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
    flags=[]
    if '--opencl' in sys.argv:
        # CL1.2 requires the camera to be kernel parameters. Keep the
        # upstream Render body and expose intermediate values for replay.
        viewer = (root/'kernels/hairviewer.cl').read_text()
        viewer = viewer[viewer.index('struct BVHNode'):].replace('#include "rocap.cl"',kernel+'\n')
        viewer = viewer[:viewer.index('// View\n')] + viewer[viewer.index('// BVH_GPU traversal'):]
        viewer = viewer.replace('void kernel Render(', 'void kernel Render(float4 eye,float4 p0,float4 p1,float4 p2,global uint* records,')
        viewer = viewer.replace('float4 p = (float4)( 0 );','float3 normal = (float3)(0); float4 p = (float4)( 0 );')
        viewer = viewer.replace('p = (float4)( (N + 1)', 'normal=N; p = (float4)( (N + 1)')
        viewer = viewer[:viewer.rindex('}')] + """
        global uint* dst=records+pixelIdx*12;
        dst[0]=pixels[pixelIdx];dst[1]=steps;
        vstore4(as_uint4(hit),0,dst+2);
        vstore3(as_uint3(D),0,dst+6);
        vstore3(as_uint3(normal),0,dst+9);
        }
        """
        Path(tmp,'hair_kernel.inc').write_text('R"CL(\n#pragma OPENCL FP_CONTRACT OFF\n'+viewer+')CL"')
        flags=['-DHAIR_OPENCL']+(['-framework','OpenCL'] if sys.platform=='darwin' else ['-lOpenCL'])
    subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O2',
                    '-ffp-contract=off', '-pthread', '-Icpp-reference',
                    '-I'+tmp, str(Path(__file__).with_suffix('.cpp')),
                    '-o', sys.argv[1]]+flags, check=True)
