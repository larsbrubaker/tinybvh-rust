# Dragon traversal on Apple M5

These two little-endian files capture the output of the OpenCL CWBVH and TLAS loops at [58439ef](https://github.com/jbikker/tinybvh/tree/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/kernels). The [adapter](../dragon_opencl.h) passes buffers as kernel arguments with explicit address spaces for OpenCL 1.2. It disables implicit contraction. The device's vector builtins still use fused operations.

Each file has 17,775 records of 20 bytes. The first three words store float32 distance, u and v. Two uint32 words hold the packed primitive and instance ID and the bounded shadow result. The kernel retains eight instance bits even for this 3,375-instance grid. The two files use triangle edges and precomputed transforms respectively.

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
