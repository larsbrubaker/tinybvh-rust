# tinybvh-rust

[Live demo](https://larsbrubaker.github.io/tinybvh-rust/) · [Rust apps](https://github.com/larsbrubaker/rust-apps)

[![Explore the ray-traced spiral shell and its bounding volumes](https://raw.githubusercontent.com/larsbrubaker/tinybvh-rust/main/README_HERO.png)](https://larsbrubaker.github.io/tinybvh-rust/)

An independent, dependency-free Rust port of [TinyBVH](https://github.com/jbikker/tinybvh) by Jacco Bikker. The goal is to reproduce the full C++ library and its deterministic outputs before adding extensions.

**This is an unpublished, partial port.** It implements the single- and double-precision midpoint, eight-bin SAH, full-sweep SAH, spatial-split HQ and H-PLOC builders, indexed and unindexed triangle meshes, refitting, sphere collision, masked instances, and closest-hit and occlusion queries including custom primitives. The crate uses safe Rust and needs no C++ compiler. The API may change as coverage grows.

```sh
cargo add tinybvh-rust --git https://github.com/larsbrubaker/tinybvh-rust
```

```rust
use tinybvh_rust::{Bvh, Ray, FAR};

let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
let tree = Bvh::build_quick(&mesh);
let mut ray = Ray::new([0.25, 0.25, 2.], [0., 0., -1.], FAR);
let limit = ray.hit.t;
tree.intersect(&mut ray);
if ray.hit.t < limit {
    assert_eq!(ray.hit.prim, 0);
    assert_eq!(ray.hit.t, 2.0);
}
```

Supply a nonempty mesh and finite coordinates within TinyBVH's numeric range. The tree borrows the triangles. Directions retain their length, so t is a ray parameter. Hits include t = 0 and exclude the upper bound. The return value of intersect is traversal cost.

## Reproduce the checks

```sh
git clone --recurse-submodules --shallow-submodules https://github.com/larsbrubaker/tinybvh-rust
cd tinybvh-rust
cargo test
cargo test --release
bash verification/check.sh --install-toolchain
```

The integration test compiles the pinned TinyBVH 1.9.2 headers with a C++17 compiler (set CXX to select one). Identical input bytes drive both implementations. Tests compare each initialized node field, the primitive permutation, reciprocal directions, traversal costs, occlusion and hit fields bit for bit. They exclude the reserved slot, padding and pointers. Passing this corpus establishes agreement on those cases only.

The default types use f32 coordinates and u32 indices. Import `tinybvh_rust::double::{Bvh, Ray, FAR}` for f64 and u64. The builders automatically split large meshes across available native CPUs. `build_with_threads` and `build_quick_with_threads` take an explicit worker limit. Pass 1 for serial execution or 0 for automatic scheduling. Batched closest-hit and shadow queries use `intersect_batch` and `occluded_batch` with the same limits. WebAssembly stays sequential.

Use `build_with_options` to select a `BuildMethod` and enable `keep_splitting`. Midpoint, binned SAH and full sweep can split independent subtrees across native workers. H-PLOC computes Morton codes in parallel and merges mutual nearest neighbors in deterministic order. Full sweep also sorts the axes concurrently when at least three workers are active.

Use `VertexSlice::new` and `build_strided` to borrow interleaved native-endian XYZ data. Enable `set_watertight(true)` on each triangle tree for the upstream watertight test. `set_opacity_micro_maps` takes 32-bit words in primitive order. On exact triangle edges the upstream index can go beyond a primitive’s words. The Rust lookup honors supplied padding and treats missing storage as transparent.

Use `Instance::new` with a bottom-level tree and a row-major transform. Use `Instance::from_cpu4` and `Instance::from_cpu8` to mix packed and binary trees in the same scene. Build a top-level tree with `Bvh::build_instances` or cap native workers with `Bvh::build_instances_with_threads`. A ray visits instances that share a mask bit with it. Read `hit.inst` and `hit.prim` separately, or use `hit.packed_prim(8)` for the single-precision example’s packed format. Use invertible transforms for tracing.

The single-precision `build_neon` and `build_bonsai` methods reproduce the ARM binned and default Bonsai algorithms in portable safe Rust. Both take a mesh, worker limit and forced-split flag. Use `build_bonsai_with_options` to configure the grid, pruning and top tree. The ARM tests compare against the actual NEON kernels.

Use `Bvh::build_hq` for spatial splits. A clipped triangle can occur in several leaves under its original primitive ID. Rebuild after geometry changes because refitting would lose the clipped bounds. For both precisions, `Bvh::build_hq_binned::<32, 32>(mesh, options)` uses 32 bins throughout and `::<8, 9>` alternates by depth. The default is eight bins. Set `HqOptions { leaf_prims: 4, keep_splitting: true, threads: 0 }` to stop forced splits at four primitives. Large nodes share binning work across native CPUs and combine results in input order.

Use `Bvh::build_presplit(mesh, PresplitOptions::default())` to assign triangle splits before SAH construction. The default budget is 30% of the triangle count. Priority calculations run across native workers and sums are accumulated in original order. The post-pass can leave unused slots in `primitive_indices()`. Use `primitive_count()` for the number of active references. Rebuild after changing geometry.

Use `fit_leaves`, `split_leaves` and `merge_leaves` to change leaf sizes. `node_count` only counts reachable nodes. Use `compact` to reorder a branching tree and remove unreachable storage. Compare `sah_cost` and `epo_cost` on the same mesh. The endpoint overlap calculation clips triangles against node bounds and is much more expensive than SAH.

Use `Mbvh::<4>::from_bvh(&tree, 0)` or `Mbvh::<8>::from_bvh(&tree, 4)` to collapse a binary tree. The second argument limits leaf merging. Zero disables merging. After updating the original geometry, call `wide.refit(&tree)` with the same primitive order. Both precisions support `Mbvh::with_threads` for explicit CPU limits.

Use `CpuBvh::<4>::build(mesh, 0)` or `CpuBvh::<8>::build_hq(mesh, 0)` for packed CPU traversal. Both layouts own their triangle data, support native worker batches and expose 64-byte cache lines. BVH4 also accepts bundles of 64 rays. Call `set_arm_kernel(true)` to match the fused arithmetic, tie order and zero release cost of upstream ARM BVH4. The default reproduces the scalar kernel. BVH8 stays scalar in both modes.

The proof script checks a pinned Verus download against SHA-256. It verifies production split arithmetic and size decrease, the worker budget split and sibling index remapping under their stated preconditions. It also checks round-trip packing for 8-bit instance and 24-bit primitive IDs. Floating-point geometry and traversal remain outside that proof.

See the [porting plan](https://github.com/larsbrubaker/tinybvh-rust/blob/main/PORTING_PLAN.md) for scope and missing features. MIT licensed. Upstream notices are retained in LICENSE.

## Ray explorer

The [demo](https://larsbrubaker.github.io/tinybvh-rust/) runs the Rust traversal in a WebAssembly worker. AGG GUI draws the hierarchy over the ray-traced framebuffer. Drag with either mouse button to orbit around the picked point. Hold Shift on release to stop inertia. Middle-drag to pan, scroll to zoom at the pointer and click to pin a ray. Switch builders in Cost or Depth to compare the same camera and ray. The shaded surface should stay the same. Gold boxes represent the selected hierarchy level. Mint boxes show nodes actually entered. Depth measures the deepest level visited, starting at zero. Cost counts node visits plus triangle tests. The color ramps saturate at 24 and 85 respectively.

Five [Thingi10K](https://larsbrubaker.github.io/Thingi10K/) presets use public domain or CC0 models. Local binary STL files stay in your browser. To build, install the wasm32-unknown-unknown Rust target and wasm-bindgen-cli 0.2.130, run `bash demo/build.sh`, then serve `demo/site` with a local HTTP server.


Choose **Example 01** to trace the upstream minimal example's ray through 8,192 random triangles. The same example runs with `cargo run --example minimal` in a checkout. A fixed Park-Miller sequence replaces platform-dependent C rand() for reproducibility. The scalar builders receive the same generated geometry in the C++ comparison. The [example inventory and integration notes](https://github.com/larsbrubaker/tinybvh-rust/blob/main/PORTING_PLAN.md) track the remaining work.

Examples 02 and 03 use the original Sponza test data from the pinned TinyBVH revision. Each triangle produces one sphere. Both the camera rays and the directional shadow rays use custom geometry callbacks. Use WASD, R/F and the arrow keys or the camera buttons. The native tests compare the first 800 × 600 frame from each precision directly with the corresponding upstream example. The demo uses discrete 50 ms steps for keyboard input.

Examples 04 and 05 place eight copies of the sphere bunny in Sponza. Single precision uses a point light with shadows. Double precision keeps the upstream float camera and uses directional lighting. Example 06 rebuilds the top-level tree as a falling sphere collides with the mesh. Use **Step** for one physics tick, **Play** to advance between renders, or **Reset** to return to the first tick. Native example tests render independent scanlines on available CPUs.

The collision example uses single-precision shading by default. Add `?fabs=64` to match C++ standard libraries that promote the unqualified fabs call to double. The test harness probes that expression before comparing frames.

To check the demo with Playwright installed, serve demo/site on localhost port 8743 and run `node demo/redraw.cjs` and `node demo/custom-test.cjs` from the repository. Set CHROMIUM to override the browser executable.

## Native performance comparison

Run these commands with a C++17 compiler on a native machine.

```sh
RUSTFLAGS="-C target-cpu=native" cargo bench --bench compare
NATIVE_CPP=1 RUSTFLAGS="-C target-cpu=native" cargo bench --bench compare
```

Both runs time the same upstream bunny triangle data and 65,536 orthographic rays. They report median milliseconds over five timed repetitions after warmup, including per-batch scheduling. The first run compares the scalar builder with identical fields and traversal costs required. The second enables upstream's platform builder. On AArch64 it compares Rust’s single-precision Bonsai implementation with the NEON original and requires identical hit fields and costs. Other architectures still report cross-layout differences. The remaining timings measure conversion to MBVH4 and MBVH8, four optimizer iterations on an independently built midpoint tree and scalar BuildHQ with eight bins. The benchmark compares optimized and HQ node fields and primitive order at both worker counts. Ratios are Rust elapsed time divided by C++ elapsed time.

Add `PACKED=1` to either benchmark command to compare BVH4_CPU and BVH8_CPU. Both use the same scalar binary builder with forced splits. The second command enables native C++ traversal kernels and selects matching ARM arithmetic on AArch64. Each comparison reports differences in hit records, occlusion flags and costs separately.

Example 07 runs the upstream `minimal_gpu` batch of 1,024 rays on WebGPU when available. The viewer still renders on the CPU. Download the CSV for individual results. The browser compares each distance, barycentric coordinate and triangle ID with Rust on the CPU. Run `node demo/batch-test.cjs` with Playwright available and the demo served on port 8743 to compare the CSV against C++ `BVH_GPU::Intersect`. Set `REQUIRE_GPU=1` to require an adapter. This checks the host reference. OpenCL device comparisons remain pending.

`GpuBvh::from_bvh` exports 64-byte nodes and ordered triangle data. Leaf references have a seven-bit count and a 24-bit offset. Keep both within range before conversion. The Rust converter populates vertices even for a single root leaf, where upstream returns early.

`Gpu4Bvh::from_bvh` converts the single-precision tree to the uncompressed BVH4_GPU format. `blocks()` returns four 32-bit words per block, including the byte-quantized bounds, child references and triangle data. The CPU emulation follows the upstream child sorting network. Leaf sizes must fit 15 bits and relative offsets must fit 16 bits.

Example 08 reproduces the 1600 × 900 Sponza viewer. It maps the sum of node visits and triangle tests to the upstream heat palette, saturating at 256. White pixels miss the scene. Use the camera controls or WASD, R/F and the arrow keys. The browser uses fused single-precision ray-box arithmetic to match C++ hosts advertising FP_FAST_FMAF. This example starts with the default camera on each load and skips desktop cache and camera file writes.

Example 09 renders 259 tessellated spheres as a 120 × 50 character image. Run `cargo run --release --example renderer` for the terminal version. Both versions trace 16 samples per character and compare the complete output with the original C++ example. Native rendering uses the available CPUs for tree construction and the batch of 96,000 rays.

Example 10 reproduces the upstream ray-bundle viewer. It builds a spatial BVH4 over Sponza, traces 16 × 16 tiles in packets of 64 rays and displays the surface normals. WASD and the arrow keys move the camera. Native test frames use independent groups of tile rows across available workers.

`Bvh::build_aabb` accepts a slice of minimum and maximum coordinate pairs. The returned `BoundsBvh` owns its nodes and primitive permutation. A bounds-only tree has no triangle intersections. Use `gpu_nodes()` on the single-precision version for the upstream BVH_GPU node buffer.

For reinsertion optimization, call `tree.optimize(25, 8, 0.1)` with the upstream defaults for iteration count, initial search stride and convergence threshold. `VerboseBvh::from_bvh` provides explicit child and parent links for editing. It owns a copy of the primitive order. Use `optimize_with_threads` to cap search workers, then `sort_indices` and `to_bvh` to produce a compact binary tree.
