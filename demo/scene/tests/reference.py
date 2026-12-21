"""Run TinyScene in a scratch directory. Init writes the HDR cache alongside its source."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[3]
pin = root / 'cpp-reference'
with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    exe = work / 'foliage'
    subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', '-pthread',
                    '-ffp-contract=off', '-I', pin, '-I', pin / 'external',
                    Path(__file__).with_name('foliage.cpp').resolve(), '-o', exe], check=True)
    assets = work / 'testdata'
    assets.mkdir()
    shutil.copytree(pin / 'testdata/mangotree', assets / 'mangotree')
    shutil.copyfile(pin / 'testdata/sky_15.hdr', assets / 'sky_15.hdr')
    dst = Path(sys.argv[1]).resolve()
    dst.mkdir(exist_ok=True, parents=True)
    subprocess.run([exe, dst / 'cold.bin'], cwd=work, check=True)
    subprocess.run([exe, dst / 'warm.bin', 'saved'], cwd=work, check=True)
