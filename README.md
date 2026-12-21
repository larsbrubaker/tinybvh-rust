# TinyBVH Rust

**Build a bounding volume hierarchy, trace rays through it, and inspect the work behind each hit.**

[Open the ray explorer](https://larsbrubaker.github.io/tinybvh-rust/) · [Quick start](#quick-start) · [Performance](#native-performance) · [API guide](#api-guide) · [Validation](#validation) · [Rust apps](https://github.com/larsbrubaker/rust-apps)

[![Explore the ray-traced spiral shell and its bounding volumes](https://raw.githubusercontent.com/larsbrubaker/tinybvh-rust/main/README_HERO.png)](https://larsbrubaker.github.io/tinybvh-rust/)

A direct, safe Rust port of [Jacco Bikker’s TinyBVH](https://github.com/jbikker/tinybvh). The library has **zero dependencies**, forbids unsafe code, and supports single and double precision. Only the comparison tests and benchmarks need a C++ compiler.

**In development.** The target is bit-identical output and competitive speed across the full [TinyBVH 1.9.2 API](https://github.com/jbikker/tinybvh/tree/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2). The crate will stay off crates.io until full parity. See the [coverage and remaining work](PORTING_PLAN.md) before adopting it.

## Quick start

Install directly from GitHub. The API can change as the port grows.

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

For double precision, change the import to `use tinybvh_rust::double::{Bvh, Ray, FAR};`. For native parallel queries, pass a batch of rays to `intersect_batch` or `occluded_batch`. A worker limit of `0` uses the available CPUs and `1` selects serial execution.

## Native performance

Median **milliseconds** across three benchmark passes, each using the median of five timed runs after warmup on the same bunny mesh and 65,536 orthographic rays. Lower is faster. Each ratio divides Rust time by C++ time, so **1.00× is equal time**. The second table isolates single-thread performance.

<!-- timings -->
<!-- benchmark sources c7be8922173d8545 -->
**Apple M5 · Darwin arm64 · 10 workers**

2026-12-20 · Rust 1.97.1 · Apple clang version 21.0.0

| Operation | C++ f32 | Rust f32 | Ratio | C++ f64 | Rust f64 | Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Build | 3.13 | 3.65 | 1.17× | 7.20 | 8.08 | 1.12× |
| Closest hit | 2.91 | 2.62 | 0.90× | 2.84 | 2.93 | 1.03× |
| Occlusion | 2.47 | 2.54 | 1.03× | 2.84 | 2.76 | 0.97× |
| Convert to MBVH4 | 2.52 | 1.51 | 0.60× | 1.68 | 1.23 | 0.73× |
| Convert to MBVH8 | 1.21 | 1.92 | 1.59× | 1.95 | 1.59 | 0.82× |
| Optimize | 6.78 | 9.02 | 1.33× | 7.92 | 11.54 | 1.46× |
| Spatial HQ build | 10.85 | 15.97 | 1.47× | 11.39 | 15.89 | 1.40× |
| Refit | 0.53 | 0.70 | 1.32× | 0.62 | 0.80 | 1.29× |
| BVH4 CPU build | 9.64 | 11.59 | 1.20× | 11.65 | 13.17 | 1.13× |
| BVH4 CPU closest hit | 1.12 | 1.98 | 1.77× | 1.13 | 1.82 | 1.61× |
| BVH4 CPU occlusion | 0.81 | 1.57 | 1.94× | 0.99 | 1.67 | 1.69× |
| BVH8 CPU build | 10.33 | 12.35 | 1.20× | 11.09 | 15.11 | 1.36× |
| BVH8 CPU closest hit | 1.69 | 1.88 | 1.11× | 1.68 | 2.45 | 1.46× |
| BVH8 CPU occlusion | 1.65 | 1.68 | 1.02× | 1.49 | 1.99 | 1.34× |

<details>
<summary>Single-thread timings on the same machine</summary>

| Operation | C++ f32 | Rust f32 | Ratio | C++ f64 | Rust f64 | Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Build | 7.86 | 10.63 | 1.35× | 21.46 | 20.69 | 0.96× |
| Closest hit | 12.09 | 12.87 | 1.06× | 13.52 | 13.32 | 0.99× |
| Occlusion | 10.64 | 11.62 | 1.09× | 12.02 | 12.23 | 1.02× |
| Convert to MBVH4 | 1.54 | 1.25 | 0.81× | 1.38 | 1.27 | 0.92× |
| Convert to MBVH8 | 1.49 | 1.38 | 0.93× | 1.67 | 1.59 | 0.95× |
| Optimize | 15.99 | 14.72 | 0.92× | 18.25 | 17.92 | 0.98× |
| Spatial HQ build | 33.63 | 48.51 | 1.44× | 37.70 | 49.63 | 1.32× |
| Refit | 0.52 | 0.98 | 1.88× | 0.57 | 1.47 | 2.58× |
| BVH4 CPU build | 22.01 | 25.35 | 1.15× | 24.99 | 28.98 | 1.16× |
| BVH4 CPU closest hit | 3.42 | 7.31 | 2.14× | 3.90 | 7.54 | 1.93× |
| BVH4 CPU occlusion | 2.43 | 6.03 | 2.48× | 3.01 | 6.27 | 2.08× |
| BVH8 CPU build | 22.48 | 24.14 | 1.07× | 25.01 | 27.69 | 1.11× |
| BVH8 CPU closest hit | 5.97 | 6.87 | 1.15× | 7.12 | 9.91 | 1.39× |
| BVH8 CPU occlusion | 5.88 | 6.58 | 1.12× | 5.82 | 8.15 | 1.40× |

</details>

<!-- /timings -->

<details>
<summary>Method, compiler settings and how to update these numbers</summary>

Run `python3 benches/readme.py` on an idle reference machine with the C++ submodule initialized. It runs the native and packed comparisons, rejects reported output differences and replaces both tables. CI checks the benchmark inputs with `python3 benches/readme.py --check` so library or benchmark changes require a fresh run.

For a scalar baseline or a direct native comparison, run

```sh
RUSTFLAGS="-C target-cpu=native" cargo bench --bench compare
NATIVE_CPP=1 RUSTFLAGS="-C target-cpu=native" cargo bench --bench compare
```

Both runs time the same upstream bunny triangle data and 65,536 orthographic rays. They report median milliseconds over five timed repetitions after warmup, including per-batch scheduling. The first run compares the scalar builder with identical fields and traversal costs required. The second enables upstream's platform builder. On AArch64 it compares Rust’s single-precision Bonsai implementation with the NEON original and requires identical hit fields and costs. Other architectures still report cross-layout differences. The remaining timings measure conversion to MBVH4 and MBVH8, four optimizer iterations on an independently built midpoint tree and scalar BuildHQ with eight bins.

For refit, both implementations start with a serial midpoint tree and move every vertex by 0.25 along Z before timing the bounds update. C++ refits serially. Rust distributes leaf updates across native workers and then combines child bounds in reverse order. This isolates refit from schedule-dependent node numbering in the threaded C++ builder. The benchmark compares optimized, HQ and refitted node fields and primitive order at both worker counts. Ratios are Rust elapsed time divided by C++ elapsed time.

Add `PACKED=1` to either benchmark command to compare BVH4_CPU and BVH8_CPU. Both use the same scalar binary builder with forced splits. The second command enables native C++ traversal kernels and selects matching ARM arithmetic on AArch64. Each comparison reports differences in hit records, occlusion flags and costs separately.

</details>

## Ray explorer

[Open the demo](https://larsbrubaker.github.io/tinybvh-rust/), select **Cost**, click the shell to pin a ray, then switch from **Midpoint** to **Binned SAH**. The camera and ray stay fixed. Compare the number of visited nodes and triangle tests.

| View | What to look for |
| --- | --- |
| Shaded | Gold boxes mark the selected tree level. Mint boxes show the nodes the ray entered. |
| Depth | Deepest node reached by each ray, starting at zero. The scale tops out at 24. |
| Cost | Node visits plus triangle tests per ray. The scale tops out at 85. |

Drag to orbit, middle-drag to pan and scroll to zoom. Click a face, edge or corner on the AGG tumble cube to align the view. Arrow keys rotate, Shift + arrows pan and + / − zoom. **F** fits, **O** switches projection, **T** switches between turntable and free rotation, and **Home** resets.

The browser remembers the preset, builder, display settings and camera. Local STL files stay in memory. Physics reopens paused.

| Example | Scene | Feature |
| --- | --- | --- |
| 01 | 8,192 random triangles | A single test ray |
| 02 · 03 | Sponza spheres | Custom primitives and shadows in f32 and f64 |
| 04 · 05 | Eight bunnies | Two-level instancing in f32 and f64 |
| 06 | Falling sphere | Collision detection and tree rebuilds |
| 07 | 1,024 rays | WebGPU batch, CPU fallback and CSV comparison |
| 08 | Sponza heatmap | Traversal cost at 1600 × 900 |
| 09 | ASCII sphere flake | Terminal rendering at 16 samples per character |
| 10 | Sponza normals | BVH4 traversal in bundles of 64 rays |
| 11 | AMD BOX32 | Portable WebGPU traversal of the four-way hardware layout |

<details>
<summary>Example details and reference comparisons</summary>

Choose **Example 01** to trace the upstream minimal example's ray through 8,192 random triangles. The same example runs with `cargo run --example minimal` in a checkout. A fixed Park-Miller sequence replaces platform-dependent C rand() for reproducibility. The scalar builders receive the same generated geometry in the C++ comparison. The [example inventory and integration notes](https://github.com/larsbrubaker/tinybvh-rust/blob/main/PORTING_PLAN.md) track the remaining work.

Examples 02 and 03 use the original Sponza test data from the pinned TinyBVH revision. Each triangle produces one sphere. Both the camera rays and the directional shadow rays use custom geometry callbacks.

Examples 04 and 05 place eight copies of the sphere bunny in Sponza. Single precision uses a point light with shadows. Double precision keeps the upstream float camera and uses directional lighting. Example 06 rebuilds the top-level tree as a falling sphere collides with the mesh. Use **Step** for one physics tick, **Play** to advance between renders, or **Reset** to return to the first tick. Native example tests render independent scanlines on available CPUs.

The collision example uses single-precision shading by default. Add `?fabs=64` to match C++ standard libraries that promote the unqualified fabs call to double. The test harness probes that expression before comparing frames.

Example 07 runs the upstream `minimal_gpu` batch of 1,024 rays on WebGPU when available. The viewer still renders on the CPU. Download the CSV for individual results. The browser compares each distance, barycentric coordinate and triangle ID with Rust on the CPU. Run `node demo/batch-test.cjs` with Playwright available and the demo served on port 8743 to compare the CSV against C++ `BVH_GPU::Intersect`. Set `REQUIRE_GPU=1` to require an adapter. This checks the host reference. OpenCL device comparisons remain pending.

Example 08 reproduces the 1600 × 900 Sponza viewer. It maps the sum of node visits and triangle tests to the upstream heat palette, saturating at 256. White pixels miss the scene. The browser uses fused single-precision ray-box arithmetic to match C++ hosts advertising FP_FAST_FMAF. This example skips desktop cache and camera file writes.

Example 09 renders 259 tessellated spheres as a 120 × 50 character image. Run `cargo run --release --example renderer` for the terminal version. Both versions trace 16 samples per character and compare the complete output with the original C++ example. Native rendering uses the available CPUs for tree construction and the batch of 96,000 rays.

Example 10 reproduces the upstream ray-bundle viewer. It builds a spatial BVH4 over Sponza, traces 16 × 16 tiles in packets of 64 rays and displays the surface normals.

Example 11 builds the upstream AMD BOX32 buffer from 8,192 triangles with spatial splits. The WebGPU shader decodes it in software and traces the same 1,024 rays as Example 07. The tests check the packed buffer against C++ and the hit records against the C++ host traversal. Native AMD hardware instructions still require device validation.

</details>

<details>
<summary>Build and test the browser demo</summary>

The browser app uses the [rust-apps](https://github.com/larsbrubaker/rust-apps) checkout layout. Place `tinybvh-rust`, `agg-gui`, `agg-rust` and `tess2-rust` side by side using the [pinned revisions](.github/workflows/deploy-demo.yml). The library builds independently of these UI dependencies.

Five [Thingi10K](https://larsbrubaker.github.io/Thingi10K/) presets use public domain or CC0 models. Local binary STL files stay in your browser. To build, install the wasm32-unknown-unknown Rust target and wasm-bindgen-cli 0.2.130, run `bash demo/build.sh`, then serve `demo/site` with a local HTTP server.

To check the demo with Playwright installed, serve demo/site on localhost port 8743 and run `node demo/navigation-test.cjs`, `node demo/redraw.cjs` and `node demo/custom-test.cjs` from the repository. Set CHROMIUM to override the browser executable.

</details>

## API guide

| Task | Starting point |
| --- | --- |
| Fast construction | `Bvh::build_quick` |
| General triangle queries | `Bvh::build` |
| Spatial splits | `Bvh::build_hq` |
| Instances | `Instance::new`, `Bvh::build_instances` |
| Packed CPU traversal | `CpuBvh::<4>`, `CpuBvh::<8>` |
| GPU memory layouts | `GpuBvh`, `Gpu4Bvh`, `CwBvh`, `Amd4Bvh` |

<details>
<summary>Precision, threading and builder options</summary>

The default types use f32 coordinates and u32 indices. Import `tinybvh_rust::double::{Bvh, Ray, FAR}` for f64 and u64. The builders automatically split large meshes across available native CPUs. `build_with_threads` and `build_quick_with_threads` take an explicit worker limit. Pass 1 for serial execution or 0 for automatic scheduling. Batched closest-hit and shadow queries use `intersect_batch` and `occluded_batch` with the same limits. WebAssembly stays sequential.

Use `build_with_options` to select a `BuildMethod` and enable `keep_splitting`. Midpoint, binned SAH and full sweep can split independent subtrees across native workers. H-PLOC computes Morton codes in parallel and merges mutual nearest neighbors in deterministic order. Full sweep also sorts the axes concurrently when at least three workers are active.

The single-precision `build_neon` and `build_bonsai` methods reproduce the ARM binned and default Bonsai algorithms in portable safe Rust. Both take a mesh, worker limit and forced-split flag. Use `build_bonsai_with_options` to configure the grid, pruning and top tree. The ARM tests compare against the actual NEON kernels.

Use `Bvh::build_hq` for spatial splits. A clipped triangle can occur in several leaves under its original primitive ID. Rebuild after geometry changes because refitting would lose the clipped bounds. For both precisions, `Bvh::build_hq_binned::<32, 32>(mesh, options)` uses 32 bins throughout and `::<8, 9>` alternates by depth. The default is eight bins. Set `HqOptions { leaf_prims: 4, keep_splitting: true, threads: 0 }` to stop forced splits at four primitives. Large nodes share binning work across native CPUs and combine results in input order.

Use `Bvh::build_presplit(mesh, PresplitOptions::default())` to assign triangle splits before SAH construction. The default budget is 30% of the triangle count. Priority calculations run across native workers and sums are accumulated in original order. The post-pass can leave unused slots in `primitive_indices()`. Use `primitive_count()` for the number of active references. Rebuild after changing geometry.

</details>

<details>
<summary>Vertex formats, custom geometry, instances and bounds</summary>

Use `VertexSlice::new` and `build_strided` to borrow interleaved native-endian XYZ data. Enable `set_watertight(true)` on each triangle tree for the upstream watertight test. `set_opacity_micro_maps` takes 32-bit words in primitive order. On exact triangle edges the upstream index can go beyond a primitive’s words. The Rust lookup honors supplied padding and treats missing storage as transparent.

Use `Instance::new` with a bottom-level tree and a row-major transform. Use `Instance::from_cpu4` and `Instance::from_cpu8` to mix packed and binary trees in the same scene. Build a top-level tree with `Bvh::build_instances` or cap native workers with `Bvh::build_instances_with_threads`. A ray visits instances that share a mask bit with it. Read `hit.inst` and `hit.prim` separately, or use `hit.packed_prim(8)` for the single-precision example’s packed format. Use invertible transforms for tracing.

Use `is_tlas`, `is_blas`, `is_indexed` and `has_custom_geometry` to inspect a tree. When a ray visits a custom primitive through an instance, both callbacks receive the selected instance in `ray.hit.inst`, the ray mask and the current distance limit in `ray.hit.t`.

`Bvh::build_aabb` accepts a slice of minimum and maximum coordinate pairs. The returned `BoundsBvh` owns its nodes and primitive permutation. A bounds-only tree has no triangle intersections. Use `gpu_nodes()` on the single-precision version for the upstream BVH_GPU node buffer.

</details>

<details>
<summary>Tree maintenance and optimization</summary>

For animated meshes with unchanged triangle counts, use `refit`, `refit_indexed` or `refit_strided`. Each uses available native CPUs for large meshes. Append `_with_threads` and pass a final worker limit to control concurrency. A limit of one keeps the single reverse sweep. WebAssembly always uses this serial path.

Use `fit_leaves`, `split_leaves` and `merge_leaves` to change leaf sizes. `node_count` only counts reachable nodes. Use `collect_nodes(root)` for a preorder list or `collect_nodes_into(root, &mut buffer)` to reuse storage large enough for the subtree. Use `compact` to reorder a branching tree and remove unreachable storage. Compare `sah_cost` and `epo_cost` on the same mesh. The endpoint overlap calculation clips triangles against node bounds and is much more expensive than SAH.

For reinsertion optimization, call `tree.optimize(25, 8, 0.1)` with the upstream defaults for iteration count, initial search stride and convergence threshold. `VerboseBvh::from_bvh` provides explicit child and parent links for editing. It owns a copy of the primitive order. Use `optimize_with_threads` to cap search workers, then `sort_indices` and `to_bvh` to produce a compact binary tree.

</details>

<details>
<summary>Wide trees and packed CPU layouts</summary>

Use `Mbvh::<4>::from_bvh(&tree, 0)` or `Mbvh::<8>::from_bvh(&tree, 4)` to collapse a binary tree. The second argument limits leaf merging. Zero disables merging. After updating the original geometry, call `wide.refit(&tree)` with the same primitive order. Both precisions support `Mbvh::with_threads` for explicit CPU limits.

Use `CpuBvh::<4>::build(mesh, 0)` or `CpuBvh::<8>::build_hq(mesh, 0)` for packed CPU traversal. Both layouts own their triangle data, support native worker batches and expose 64-byte cache lines. BVH4 also accepts bundles of 64 rays. Call `set_arm_kernel(true)` to match the fused arithmetic, tie order and zero release cost of upstream ARM BVH4. The default reproduces the scalar kernel. BVH8 stays scalar in both modes.

</details>

<details>
<summary>GPU layouts and host traversal</summary>

`GpuBvh::from_bvh` exports 64-byte nodes and ordered triangle data. Leaf references have a seven-bit count and a 24-bit offset. Keep both within range before conversion. The Rust converter populates vertices even for a single root leaf, where upstream returns early.

`Gpu4Bvh::from_bvh` converts the single-precision tree to the uncompressed BVH4_GPU format. `blocks()` returns four 32-bit words per block, including the byte-quantized bounds, child references and triangle data. The CPU emulation follows the upstream child sorting network. Leaf sizes must fit 15 bits and relative offsets must fit 16 bits.

Use `CwBvh::from_bvh(&mut tree, 0)` for the eight-way compressed wide layout. Conversion splits leaves larger than three primitives in the input tree. `node_blocks()` returns five 16-byte blocks per node. `triangle_blocks()` contains the edge and vertex data in traversal order.

`Amd4Bvh::from_bvh(&mut tree, 0)` splits leaves to one triangle each. Upload `blocks()` to a 128-byte-aligned device address. Interior BOX32 records occupy eight blocks, leaves occupy four and unused child entries contain invalid IDs and NaN bounds.

For the upstream `CWBVH_COMPRESSED_TRIS` option, use `CwBvh::from_bvh_precomputed`. Each record stores a coordinate transform and primitive ID. Check `triangle_stride()` before uploading a buffer. The default uses three blocks per triangle and this option uses four. The transformed intersection requires a strictly positive hit distance.

</details>

## Validation

```sh
git clone --recurse-submodules --shallow-submodules https://github.com/larsbrubaker/tinybvh-rust
cd tinybvh-rust
cargo test
cargo test --release
bash verification/check.sh --install-toolchain
```

The integration test compiles the pinned TinyBVH 1.9.2 headers with a C++17 compiler (set CXX to select one). Identical input bytes drive both implementations. Tests compare each initialized node field, the primitive permutation, reciprocal directions, traversal costs, occlusion and hit fields bit for bit. They exclude the reserved slot, padding and pointers. Passing this corpus establishes agreement on those cases only.

The proof script checks a pinned Verus download against SHA-256. It verifies production split arithmetic and size decrease, the worker budget split and sibling index remapping under their stated preconditions. For ordered trees it checks that both child indices lie in the suffix visited before their parent during refit. It also checks round-trip packing for 8-bit instance and 24-bit primitive IDs. For CWBVH leaves it proves that the start slot and triangle count round-trip and that leaf bits stay out of the eight interior-child slots. It also checks that AMD node IDs preserve offsets and type bits. Floating-point geometry and traversal remain outside that proof.

## License

[MIT](LICENSE). The C++ reference is pinned as a Git submodule. The demo distributes the [MatterCAD artwork notice](https://larsbrubaker.github.io/tinybvh-rust/MatterCAD-LICENSE.txt) with its shared AGG controls.
