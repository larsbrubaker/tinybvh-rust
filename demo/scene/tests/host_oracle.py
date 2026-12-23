"""Build the pinned glTF demo's host packing passes without OpenGL or OpenCL."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

tests = Path(__file__).resolve().parent
src = (tests.parents[2] / "cpp-reference/tmpl8/gltfdemo.cpp").read_text()
desc = src.index("struct BLASDesc\n")
start = src.index("uint node2Count = 0, block8Count = 0")
end = src.index("blasNode2->CopyToDevice()", start)
with tempfile.TemporaryDirectory() as tmp:
    Path(tmp, "descriptor.inc").write_text(src[desc:src.index("};", desc) + 2])
    Path(tmp, "packing.inc").write_text(src[start:end])
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++20", "-O2",
                    "-I", tmp, tests / "host_oracle.cpp", "-o", sys.argv[1]], check=True)
