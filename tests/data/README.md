# Dragon traversal on Apple M5

The edges and transforms files capture the output of the OpenCL CWBVH and TLAS loops at [58439ef](https://github.com/jbikker/tinybvh/tree/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/kernels). The [adapter](../dragon_opencl.h) passes buffers as kernel arguments with explicit address spaces for OpenCL 1.2. It disables implicit contraction. The device's vector builtins still use fused operations.

Each little-endian traversal file has 17,775 records of 20 bytes. The first three words store float32 distance, u and v. Two uint32 words hold the packed primitive and instance ID and the bounded shadow result. The kernel retains eight instance bits even for this 3,375-instance grid. The two files use triangle edges and precomputed transforms respectively.

Run `cargo test --release --test dragon` to compare the Rust implementation with both files. On matching hardware run the following from the repository root to verify the device independently.

```sh
cargo test --release --test dragon opencl_dragon -- --ignored --nocapture
```

To reproduce the raw records without replacing the fixtures, run these commands with the pinned submodule checked out.

```sh
mkdir -p target
python3 tests/dragon.py target/edges --opencl
python3 tests/dragon.py target/transforms --opencl --precomputed
(cd cpp-reference && ../target/edges) > target/edges.bin
(cd cpp-reference && ../target/transforms) > target/transforms.bin
cmp target/edges.bin tests/data/gpu2-m5-edges.bin
cmp target/transforms.bin tests/data/gpu2-m5-transforms.bin
```

## Conversion to RGB

`gpu2-m5-finalize.bin` records the original `wavefront2.cl` Finalize kernel on Apple M5. For sample counts 1, 2, 3, 5, 7, 31, 257 and 4095, each row contains 256 little-endian 0x00RRGGBB words. The green channel tests the squared intensity times the sample count. Red and blue test its neighbors toward zero and positive infinity. These inputs isolate rounding in the last step of display conversion from earlier path tracing calculations.

```sh
(cd cpp-reference && ../target/edges finalize) > target/finalize.bin
cmp target/finalize.bin tests/data/gpu2-m5-finalize.bin
```

## Camera and lighting

The OpenCL adapter compiles the [pinned wavefront kernels](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/kernels/wavefront2.cl) with explicit camera, scene, noise and task-counter arguments for OpenCL 1.2. It uses the upstream mesh, instance grid, blue noise, random seeds and three path extensions. The first camera is the original eye at (0, 30, 0) looking along −X at sample 1. The second faces the grid from (7, 7, −8) along +Z at sample 5. Lighting tests accumulate samples 1 through 5 from the second camera.

| Apple M5 fixture | Contents at 64 × 36 |
| --- | --- |
| `gpu2-m5-plane.bin` | Unnormalized direction and squared length from a diagnostic copy of Generate |
| `gpu2-m5-generate.bin` | All sixteen 32-bit words per PathState, in camera order |
| `gpu2-m5-extend.bin` | Four hit words per ray from Extend, with all twelve unchanged input words also checked live |
| `gpu2-m5-lighting.bin` | Five successive Finalize buffers in little-endian 0x00RRGGBB format |

**Why order the shadows?** Connect pops shadow rays in descending order and uses a non-atomic addition to the pixel accumulator. Two parallel runs on the M5 differed in 6, 6, 7, 10 and 14 pixels respectively. The small fixture runs the original Connect with one worker. For 720p, the adapter records the queue length after each Shade, then feeds each range to Connect in reverse depth order. Within a range a pixel can have only one contribution, so independent workers can process that range in parallel. The demo uses the same addition order. WebGPU stores one path and three potential shadows per pixel in the current 64-row strip. A zero ray limit marks an inactive slot. The camera and noise calculations use absolute image coordinates. To exercise the original unordered scheduling, run `(cd cpp-reference && ../target/edges extend-render-parallel) > target/unordered.bin` with the executable built above.

The live Rust test rechecks the compact fixtures and can also compare the threaded implementation against both full-resolution Generate and Extend passes. The browser tests require Playwright and a local demo server on port 8743. Omit OPENCL for compact fixture comparisons. With OPENCL set, the tests compile the device oracle, use 1280 × 720 and compare the lighting output to the visible canvas as the UI advances.

```sh
FULL_CAMERA=1 cargo test --release --test dragon opencl_dragon_instances -- --ignored --nocapture
OPENCL=1 node demo/generate-test.cjs
OPENCL=1 EXTEND=1 node demo/generate-test.cjs
OPENCL=1 node demo/lighting-test.cjs
```

Native Rust, Metal and SwiftShader matched all 117,964,800 bytes per stage. Metal matched all 4,608,000 displayed RGB pixels. The compact lighting test matches every pixel on all three paths. At 720p both Rust and SwiftShader also matched every pixel across all five ordered frames. FULL_CAMERA runs the native comparison against the device directly. The commands below also allow replay of a saved reference. The software browser test runs the production shader directly to override the interactive software resolution.

```sh
(cd cpp-reference && ../target/edges extend-render-full) > target/lighting-full.bin
GPU2_LIGHTING_720P=target/lighting-full.bin cargo test --release --test dragon replay_m5_opencl
SOFTWARE=1 OPENCL=1 node demo/lighting-test.cjs
```

### M5 math tables

The CPU and non-Apple WebGPU paths emulate the M5 native reciprocal square root. The inputs to the generator are scalar numbers independent of the mesh, camera and image. A 10-bit interval index selects a fixed-point cubic. A 14-bit coordinate locates the input within that interval. The table stores 27,264 one-ULP corrections near rounding boundaries. The standard test checks the SHA-256 of all 16,777,216 binary32 results in [1, 4). The device test also compares 4,096 inputs for each of the 254 normal exponents. Subnormal inputs are outside this model.

A second table models the M5 reduced sine. Each of the 8,388,608 intervals on [0, 0.5) uses a common multiplier for sin(πx). The device probe narrows the multiplier to one integer from neighboring rounded products. The generator rejects ambiguous intervals. The resulting 39,548-byte table uses 512 cubics and 11,582 corrections. The sampler reduces its angle to a quadrant using a three-term approximation of 1/π. The test suite compares SHA-256 digests of 16,777,216 reduced sine results and 4,194,304 cosine and sine pairs over [0,16). It also checks all 256 blue-noise angles against `gpu2-m5-angles.bin`.

Apple WebGPU uses native functions. Other adapters use the same tables as Rust and compensate for separate multiply and add rounding in the OpenCL vector operations. Both tables are example assets. The Rust library has no OpenCL dependency.

Rebuild and verify the tables on an Apple M5 with these commands.

```sh
c++ -std=c++17 -O2 tests/rsqrt.cpp -framework OpenCL -o target/rsqrt
rustc -O --edition 2021 tools/m5_rsqrt.rs -o target/m5-rsqrt
target/rsqrt | target/m5-rsqrt > target/rebuilt.bin
cmp examples/gpu2/m5-rsqrt.bin target/rebuilt.bin
target/rsqrt factors | target/m5-rsqrt sine > target/rebuilt-sine.bin
cmp examples/gpu2/m5-sine.bin target/rebuilt-sine.bin
target/rsqrt angles > target/angles.bin
cmp tests/data/gpu2-m5-angles.bin target/angles.bin
cargo test --release --test dragon m5_inverse_length_device -- --ignored
```

## Hair rendering

The pinned `tiny_bvh_gpu_hair.cpp` increments the loading loop by 100 after reading each consecutive strand. This selects 98 curly strands and 100 straight strands. The two tests share the original camera, a radius of 0.2 and the default `rocap.cl` settings for adaptive steps, duplicate endpoints and a maximum of 512 iterations.

`tests/hair.py` compiles the pinned C++ loader, initial camera update and GPU BVH. The optional OpenCL 1.2 build passes the camera into Render directly because mutable program-scope variables are unavailable. It includes the upstream roving capsule functions, disables implicit FP contraction and saves the intermediate values produced by Render alongside each pixel. Explicit fused operations and OpenCL vector builtins are retained.

Each 64 × 36 fixture contains twelve little-endian 32-bit words per pixel in row-major order. The first two words are RGB packed as 0x00RRGGBB and the traversal step count. The next four are distance, curve parameter, segment index and strand index. Three direction components and three normal components follow. Misses use a strand ID of 0xffffffff and zero normal. The compact tests compare one and four workers. Release tests check the SHA-256 of each full 1280 × 720 record stream. Live tests compare individual fields directly with the device.

```sh
mkdir -p target
python3 tests/hair.py target/hair-reference --opencl
for style in curly straight; do
    target/hair-reference "cpp-reference/testdata/strands_S_${style}.data" small > "target/hair-$style.bin"
    cmp "target/hair-$style.bin" "tests/data/hair-m5-$style.bin"
done
cargo test --release --test hair -- --include-ignored
METAL=1 OPENCL=1 node demo/hair-test.cjs
SOFTWARE=1 OPENCL=1 node demo/hair-test.cjs
OPENCL=1 node demo/hair-test.cjs
```

The browser commands use the local server described above. Omitting OPENCL selects the compact fixtures. Software WebGPU is explicitly exercised in the comparison even though the interactive viewer normally chooses WebAssembly for software adapters. The Metal UI test separately checks both 720p canvas images. Interactive WebGPU reads back one color word per pixel.

One ray in the curly scene visited an extra node with a correctly rounded reciprocal. To preserve Apple M5 `native_recip`, the Rust and shader paths use a 75,308-byte Q16 model of all 8,388,608 mantissas over [1,2). Camera components outside its normal range use regular division. The standard test checks the digest of the full mantissa sweep. Reproduce the table with the tools built in the previous section.

```sh
target/rsqrt reciprocal | target/m5-rsqrt reciprocal > target/rebuilt-recip.bin
cmp examples/gpu_hair/m5-recip.bin target/rebuilt-recip.bin
```
