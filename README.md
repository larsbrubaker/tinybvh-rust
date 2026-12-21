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
<!-- benchmark sources 8f89328700eb6307 -->
**Apple M5 · Darwin arm64 · 10 workers**

2026-12-20 · Rust 1.97.1 · Apple clang version 21.0.0

| Operation | C++ f32 | Rust f32 | Ratio | C++ f64 | Rust f64 | Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Build | 2.64 | 2.82 | 1.07× | 4.97 | 5.64 | 1.13× |
| Closest hit | 1.96 | 2.07 | 1.06× | 2.30 | 2.25 | 0.98× |
| Occlusion | 1.66 | 1.74 | 1.05× | 1.93 | 1.86 | 0.96× |
| Convert to MBVH4 | 2.85 | 1.19 | 0.42× | 1.39 | 1.05 | 0.76× |
| Convert to MBVH8 | 1.15 | 1.32 | 1.15× | 1.45 | 1.24 | 0.86× |
| Optimize | 4.61 | 6.77 | 1.47× | 5.72 | 7.92 | 1.38× |
| Spatial HQ build | 7.99 | 11.07 | 1.39× | 8.93 | 11.90 | 1.33× |
| Refit | 0.40 | 0.28 | 0.70× | 0.45 | 0.33 | 0.73× |
| BVH4 CPU build | 7.51 | 8.22 | 1.09× | 7.94 | 9.64 | 1.21× |
| BVH4 CPU closest hit | 0.74 | 1.25 | 1.69× | 0.82 | 1.30 | 1.59× |
| BVH4 CPU occlusion | 0.55 | 1.01 | 1.84× | 0.66 | 1.09 | 1.65× |
| BVH8 CPU build | 7.73 | 8.18 | 1.06× | 8.67 | 10.72 | 1.24× |
| BVH8 CPU closest hit | 1.13 | 1.24 | 1.10× | 1.31 | 1.76 | 1.34× |
| BVH8 CPU occlusion | 1.06 | 1.10 | 1.04× | 1.10 | 1.39 | 1.26× |

<details>
<summary>Single-thread timings on the same machine</summary>

| Operation | C++ f32 | Rust f32 | Ratio | C++ f64 | Rust f64 | Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Build | 6.80 | 9.01 | 1.32× | 18.01 | 17.91 | 0.99× |
| Closest hit | 10.68 | 11.68 | 1.09× | 12.00 | 11.90 | 0.99× |
| Occlusion | 9.10 | 10.24 | 1.13× | 10.58 | 10.35 | 0.98× |
| Convert to MBVH4 | 1.37 | 1.08 | 0.79× | 1.20 | 1.05 | 0.88× |
| Convert to MBVH8 | 1.37 | 1.20 | 0.88× | 1.45 | 1.33 | 0.92× |
| Optimize | 13.77 | 12.75 | 0.93× | 14.61 | 13.59 | 0.93× |
| Spatial HQ build | 28.40 | 42.70 | 1.50× | 31.82 | 43.44 | 1.37× |
| Refit | 0.41 | 0.84 | 2.05× | 0.48 | 0.98 | 2.04× |
| BVH4 CPU build | 19.92 | 21.35 | 1.07× | 21.48 | 24.56 | 1.14× |
| BVH4 CPU closest hit | 3.17 | 6.65 | 2.10× | 3.62 | 6.79 | 1.88× |
| BVH4 CPU occlusion | 2.24 | 5.55 | 2.48× | 2.72 | 5.65 | 2.08× |
| BVH8 CPU build | 20.17 | 21.00 | 1.04× | 21.81 | 24.08 | 1.10× |
| BVH8 CPU closest hit | 5.50 | 6.28 | 1.14× | 6.44 | 8.99 | 1.40× |
| BVH8 CPU occlusion | 5.32 | 5.87 | 1.10× | 5.41 | 7.45 | 1.38× |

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

For refit, both implementations start with a serial midpoint tree and move every vertex by 0.25 along Z before timing the bounds update. C++ refits serially. Rust workers refit complete subtrees within disjoint node ranges. After the workers finish, one reverse pass combines only the parents that span ranges and their ancestors. This isolates refit from schedule-dependent node numbering in the threaded C++ builder. The benchmark compares optimized, HQ and refitted node fields and primitive order at both worker counts. Ratios are Rust elapsed time divided by C++ elapsed time.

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
| 12 | Sponza path tracer | Accumulate samples and watch indirect lighting converge |
| 13 | Voxel car | Traverse sparse groups, bricks and colored voxels |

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

Example 12 loads nine meshes on demand (78 MiB of geometry, 1,697,195 triangles). Select **Add sample** for one pass or **Refine** to keep sampling. Each pass estimates direct light and traces two diffuse bounces. Moving the camera starts a new accumulation. Refreshing restores the view and starts paused at one sample. Native and browser tests compare both initial 800 × 600 frames with the upstream [path tracer](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_pt.cpp).

Example 13 loads the upstream voxel car. The grid stores 44,692 colored voxels in 8 × 8 × 8 bricks. A ray can skip an empty group of 64 bricks in a single step. The browser and native tests compare all 480,000 pixels of the original camera view. The C++ test driver needs zlib headers and the tests use gzip to unpack the same grid.

</details>

<details>
<summary>Build and test the browser demo</summary>

The browser app uses the [rust-apps](https://github.com/larsbrubaker/rust-apps) checkout layout. Place `tinybvh-rust`, `agg-gui`, `agg-rust` and `tess2-rust` side by side using the [pinned revisions](.github/workflows/deploy-demo.yml). The library builds independently of these UI dependencies.

Five [Thingi10K](https://larsbrubaker.github.io/Thingi10K/) presets use public domain or CC0 models. Local binary STL files stay in your browser. To build, install the wasm32-unknown-unknown Rust target and wasm-bindgen-cli 0.2.130, run `bash demo/build.sh`, then serve `demo/site` with a local HTTP server.

To check the demo with Playwright installed, serve demo/site on localhost port 8743 and run `node demo/navigation-test.cjs`, `node demo/redraw.cjs`, `node demo/custom-test.cjs`, `node demo/pt-test.cjs` and `node demo/batch-test.cjs` from the repository. Set CHROMIUM to override the browser executable.

</details>

## API guide

| Task | Starting point |
| --- | --- |
| Fast construction | `Bvh::build_quick` |
| General triangle queries | `Bvh::build` |
| Spatial splits | `Bvh::build_hq`, `Bvh::build_hq_strided` |
| Cache a triangle tree | `Bvh::save`, `Bvh::load`, `Bvh::load_with_mesh` |
| Sparse voxels | `VoxelSet::set`, `VoxelSet::update_top_grid`, `Instance::from_voxels` |
| Instances | `Instance::new`, `Bvh::build_instances` |
| Packed CPU traversal | `CpuBvh::<4>`, `CpuBvh::<8>` |
| GPU memory layouts | `GpuBvh`, `Gpu4Bvh`, `CwBvh`, `Amd4Bvh`, `Amd8Bvh` |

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

`Amd8Bvh::from_bvh(&mut tree, 0)` splits leaves into triangle pairs and packs quantized GFX12 boxes and compressed primitive records. Use `Amd8Bvh::build_hq(&mesh, 0)` to start with spatial splits. Upload `blocks()` at 128-byte alignment. Tests compare the device buffers byte for byte with C++. Native AMD hardware execution still needs validation.

The upstream AVX2 slot ordering treats negative zero separately and discards three low cost bits. Use `CwBvh::from_bvh_avx2_order(&mut tree, 0, false)` to reproduce that order on any host. The default follows scalar C++.

For the upstream `CWBVH_COMPRESSED_TRIS` option, use `CwBvh::from_bvh_precomputed`. Each record stores a coordinate transform and primitive ID. Check `triangle_stride()` before uploading a buffer. The default uses three blocks per triangle and this option uses four. The transformed intersection requires a strictly positive hit distance.

</details>

<details>
<summary>Trace a sparse voxel grid</summary>

```rust
use tinybvh_rust::{Ray, VoxelSet, FAR};

let mut grid = VoxelSet::new();
grid.set(128, 128, 0, 0x66ccff);
grid.update_top_grid();
let mut ray = Ray::new([0.502, 0.502, -1.], [0., 0., 1.], FAR);
grid.intersect(&mut ray);
assert_eq!(ray.hit.prim, 0x66ccff);
assert_eq!(grid.normal(&ray), [0., 0., -1.]);
```

The 256³ grid fills the unit cube. Zero clears a voxel. Call `update_top_grid` after adding bricks. Use `Instance::from_voxels` for placement in a single-precision top-level tree. The voxel value becomes the primitive ID.

</details>

<details>
<summary>Exchange triangle caches with C++</summary>

```rust
use tinybvh_rust::Bvh;

let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
let mut bytes = Vec::new();
Bvh::build_quick(&mesh).save(&mut bytes, true).unwrap();
let tree = Bvh::load(&bytes).unwrap();
```

The tree borrows embedded geometry from the byte slice. To omit geometry, pass `false` and supply the original mesh to `load_with_mesh`, `load_indexed` or `load_strided`. Preserve triangle order and bounds. Reapply runtime options such as opacity maps after loading.

Both precisions support BVH2 and packed CPU4/8. Single precision also supports GPU4, CWBVH with either triangle encoding, AMD BOX32 and AMD GFX12. Packed trees use `save(writer)` and `load(bytes)`. Rebuild older AMD caches before device upload if `has_aligned_nodes()` returns false.

These are native TinyBVH 1.9.2 caches for the default threaded 64-bit build. C++ writes process addresses and padding into its object header. Rust uses stable placeholders. Tests compare deterministic fields and payload bytes in both directions. Whole files can differ. Rebuild when changing ABI or build flags. Instance trees and callback geometry are outside this format.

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

The proof script checks a pinned Verus download against SHA-256. It verifies production split arithmetic and size decrease, the worker budget split and sibling index remapping under their stated preconditions. For ordered trees it checks that both child indices lie in the suffix visited before their parent during refit. For parallel refit it verifies that both children of a local pair are in range and follow their parent. It also checks round-trip packing for 8-bit instance and 24-bit primitive IDs. For CWBVH leaves it proves that the start slot and triangle count round-trip and that leaf bits stay out of the eight interior-child slots. It also checks that AMD node IDs preserve offsets and type bits. Cache proofs cover byte ranges and four-child permutations. For GFX12, they check that pair descriptors fit inside the record and never overlap. Voxel proofs check address bounds and coordinate recovery within a brick. Floating-point geometry, traversal and complete cache decoding remain outside that proof.

## License

[MIT](LICENSE). The C++ reference is pinned as a Git submodule. The demo distributes the [MatterCAD artwork notice](https://larsbrubaker.github.io/tinybvh-rust/MatterCAD-LICENSE.txt) with its shared AGG controls.
