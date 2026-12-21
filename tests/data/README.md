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

The live Rust test rechecks the compact fixtures and can also compare the threaded implementation against both full-resolution Extend passes. The browser tests require Playwright and a local demo server on port 8743. Omit OPENCL for compact fixture comparisons. With OPENCL set, the tests compile the device oracle, use 1280 × 720 and compare the lighting output to the visible canvas as the UI advances.

```sh
FULL_CAMERA=1 cargo test --release --test dragon opencl_dragon_instances -- --ignored --nocapture
OPENCL=1 node demo/generate-test.cjs
OPENCL=1 EXTEND=1 node demo/generate-test.cjs
OPENCL=1 node demo/lighting-test.cjs
```

The Apple M5 run matched all 117,964,800 bytes per stage on Metal and all 4,608,000 displayed RGB pixels. Rust matched both pre-normalization camera buffers, and its Extend test uses ray directions captured on the device. The CPU reciprocal square root differs from Apple fast_normalize in 204 of the 4,608 compact paths. SwiftShader differs in 3,452 direction words. These strict comparisons expose the remaining discrepancies and currently fail.

```sh
cargo test --release --test dragon cpu_generate_matches_m5 -- --ignored
SOFTWARE=1 node demo/generate-test.cjs
```
