# TinyBVH Rust

[![crates.io](https://img.shields.io/crates/v/tinybvh-rust.svg)](https://crates.io/crates/tinybvh-rust)
[![docs.rs](https://docs.rs/tinybvh-rust/badge.svg)](https://docs.rs/tinybvh-rust)
[![API guide](https://img.shields.io/badge/docs-API_guide-007ec6.svg)](#api-guide)
[![CI](https://github.com/larsbrubaker/tinybvh-rust/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/larsbrubaker/tinybvh-rust/actions/workflows/test.yml)
[![MIT license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Live demo](https://img.shields.io/badge/demo-ray_explorer-orange.svg)](https://larsbrubaker.github.io/tinybvh-rust/)

**Build a bounding volume hierarchy, trace rays through it, and inspect the work behind each hit.**

[Open the ray explorer](https://larsbrubaker.github.io/tinybvh-rust/) · [Quick start](#quick-start) · [Performance](#native-performance) · [API guide](#api-guide) · [Validation](#validation) · [Rust apps](https://github.com/larsbrubaker/rust-apps)

[![Explore the ray-traced spiral shell and its bounding volumes](https://raw.githubusercontent.com/larsbrubaker/tinybvh-rust/main/README_HERO.png)](https://larsbrubaker.github.io/tinybvh-rust/)

A direct, safe Rust port of [Jacco Bikker’s TinyBVH](https://github.com/jbikker/tinybvh). The library has **zero dependencies**, forbids unsafe code, and supports single and double precision. Only the comparison tests and benchmarks need a C++ compiler.

**Early release.** The target is bit-identical output and competitive speed across the full [TinyBVH 1.9.2 API](https://github.com/jbikker/tinybvh/tree/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2). Version 0.2.0 covers a tested subset. Some configurations and performance differences remain under review. Review the [coverage plan](PORTING_PLAN.md) and [upstream API inventory](API_INVENTORY.md) before adopting it.

## What changed in 0.2.0

- Tune parallel builds with `HqSlicing` and `SimdSlicing`. Use `MaintenanceSlicing` to control leaf fitting and compaction.
- Price leaves in groups of four during construction, conversion and optimization. Packed hit IDs now follow TinyBVH’s SIMD overflow behavior.
- Use `DobbOptions<f64>` to match C++ double-precision area thresholds for DOBB rotation. Existing `DobbOptions` annotations default to `f32`.

If you use 0.1, update the dependency requirement to `"0.2"` to opt in.

## Quick start

Install [`tinybvh-rust`](https://crates.io/crates/tinybvh-rust) with Cargo. The API can change as the port grows.

```sh
cargo add tinybvh-rust@0.2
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

Median **milliseconds** across three benchmark passes, each using the median of five timed runs after warmup on the same bunny mesh and 65,536 orthographic rays. Lower is faster. Each ratio divides Rust time by C++ time, so **1.00× is equal time**. Expand the single-thread timings to see performance with one worker.

The latest run shared the machine with validation jobs. Repeat on an idle machine before drawing conclusions about small timing differences.

<!-- timings -->
<!-- benchmark sources dee10c8ca96b1343 -->
**Apple M5 · Darwin arm64 · 10 workers**

2026-12-28 · Rust 1.97.1 · Apple clang version 21.0.0

| Operation | C++ f32 | Rust f32 | Ratio | C++ f64 | Rust f64 | Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Build | 2.66 | 2.00 | 0.75× | 4.99 | 4.90 | 0.98× |
| Closest hit | 2.00 | 1.96 | 0.98× | 2.34 | 2.10 | 0.90× |
| Occlusion | 1.65 | 1.71 | 1.04× | 1.94 | 1.81 | 0.93× |
| Convert to MBVH4 | 2.75 | 1.10 | 0.40× | 1.39 | 0.95 | 0.68× |
| Convert to MBVH8 | 1.18 | 0.95 | 0.81× | 1.44 | 1.11 | 0.77× |
| Optimize | 4.56 | 4.55 | 1.00× | 5.96 | 5.20 | 0.87× |
| Spatial HQ build | 8.02 | 7.22 | 0.90× | 8.94 | 8.16 | 0.91× |
| Refit | 0.41 | 0.20 | 0.49× | 0.54 | 0.24 | 0.44× |
| Fit leaves | 0.16 | 0.16 | 1.00× | 0.18 | 0.17 | 0.94× |
| Compact | 2.49 | 0.37 | 0.15× | 2.64 | 0.41 | 0.16× |
| Verbose refit | 0.56 | 0.24 | 0.43× | 0.78 | 0.33 | 0.42× |
| MBVH4 refit | 0.33 | 0.21 | 0.64× | 0.43 | 0.26 | 0.60× |
| MBVH8 refit | 0.29 | 0.16 | 0.55× | 0.36 | 0.22 | 0.61× |
| Full sweep build | 5.57 | 4.98 | 0.89× | 6.07 | 6.31 | 1.04× |
| H-PLOC build | 8.34 | 3.49 | 0.42× | 9.41 | 4.16 | 0.44× |
| Binned build with presplitting | 5.61 | 5.24 | 0.93× | 5.94 | 5.93 | 1.00× |
| Binned build | 3.07 | 3.19 | 1.04× | 5.08 | 5.03 | 0.99× |
| BVH4 CPU build | 7.51 | 6.36 | 0.85× | 7.89 | 7.23 | 0.92× |
| BVH4 CPU closest hit | 0.64 | 0.70 | 1.09× | 0.82 | 0.80 | 0.98× |
| BVH4 CPU occlusion | 0.47 | 0.56 | 1.19× | 0.65 | 0.68 | 1.05× |
| BVH4 CPU closest hit with opacity | 1.17 | 1.22 | 1.04× | 1.41 | 1.38 | 0.98× |
| BVH4 CPU occlusion with opacity | 0.96 | 1.05 | 1.09× | 1.25 | 1.23 | 0.98× |
| BVH4 CPU refit | 2.03 | 1.64 | 0.81× | 2.58 | 2.21 | 0.86× |
| BVH4 CPU optimize | 7.98 | 5.71 | 0.72× | 13.75 | 6.96 | 0.51× |
| BVH8 CPU build | 7.78 | 6.35 | 0.82× | 8.47 | 7.65 | 0.90× |
| BVH8 CPU closest hit | 1.13 | 1.02 | 0.90× | 1.31 | 1.18 | 0.90× |
| BVH8 CPU occlusion | 1.03 | 0.85 | 0.83× | 1.11 | 0.94 | 0.85× |
| BVH8 CPU closest hit with opacity | 1.67 | 1.55 | 0.93× | 1.98 | 1.78 | 0.90× |
| BVH8 CPU occlusion with opacity | 1.63 | 1.46 | 0.90× | 1.81 | 1.66 | 0.92× |
| BVH8 CPU refit | 2.31 | 1.57 | 0.68× | 3.34 | 2.69 | 0.81× |
| BVH8 CPU optimize | 8.10 | 5.60 | 0.69× | 13.96 | 7.33 | 0.53× |
| DOBB build | 14.43 | 9.05 | 0.63× | — | — | — |
| DOBB closest hit | 2.65 | 1.88 | 0.71× | — | — | — |
| DOBB occlusion | 2.59 | 1.61 | 0.62× | — | — | — |
| Bonsai HQ build | 3.89 | 3.45 | 0.89× | — | — | — |
| Bonsai HQ closest hit | 1.92 | 1.89 | 0.98× | — | — | — |
| Bonsai HQ occlusion | 1.61 | 1.64 | 1.02× | — | — | — |

<details>
<summary>Single-thread timings on the same machine</summary>

| Operation | C++ f32 | Rust f32 | Ratio | C++ f64 | Rust f64 | Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Build | 6.88 | 7.84 | 1.14× | 18.00 | 15.65 | 0.87× |
| Closest hit | 10.76 | 10.93 | 1.02× | 12.24 | 11.62 | 0.95× |
| Occlusion | 9.12 | 9.43 | 1.03× | 10.76 | 10.14 | 0.94× |
| Convert to MBVH4 | 1.38 | 1.35 | 0.98× | 1.24 | 1.10 | 0.89× |
| Convert to MBVH8 | 1.35 | 1.14 | 0.84× | 1.44 | 1.30 | 0.90× |
| Optimize | 13.88 | 11.26 | 0.81× | 15.38 | 12.92 | 0.84× |
| Spatial HQ build | 28.43 | 25.69 | 0.90× | 32.81 | 28.85 | 0.88× |
| Refit | 0.42 | 0.40 | 0.95× | 0.49 | 0.46 | 0.94× |
| Fit leaves | 0.47 | 0.27 | 0.57× | 0.48 | 0.31 | 0.65× |
| Compact | 0.22 | 0.27 | 1.23× | 0.26 | 0.29 | 1.12× |
| Verbose refit | 0.56 | 0.38 | 0.68× | 0.67 | 0.50 | 0.75× |
| MBVH4 refit | 0.32 | 0.38 | 1.19× | 0.38 | 0.45 | 1.18× |
| MBVH8 refit | 0.29 | 0.32 | 1.10× | 0.35 | 0.41 | 1.17× |
| Full sweep build | 17.37 | 15.08 | 0.87× | 18.25 | 17.75 | 0.97× |
| H-PLOC build | 8.30 | 7.47 | 0.90× | 9.35 | 8.68 | 0.93× |
| Binned build with presplitting | 18.10 | 15.88 | 0.88× | 19.09 | 17.25 | 0.90× |
| Binned build | 10.13 | 10.71 | 1.06× | 18.24 | 15.68 | 0.86× |
| BVH4 CPU build | 20.40 | 17.50 | 0.86× | 21.59 | 19.22 | 0.89× |
| BVH4 CPU closest hit | 3.17 | 3.56 | 1.12× | 3.61 | 3.99 | 1.11× |
| BVH4 CPU occlusion | 2.27 | 2.72 | 1.20× | 2.74 | 3.26 | 1.19× |
| BVH4 CPU closest hit with opacity | 6.40 | 6.60 | 1.03× | 7.15 | 7.32 | 1.02× |
| BVH4 CPU occlusion with opacity | 5.22 | 5.53 | 1.06× | 6.02 | 6.35 | 1.05× |
| BVH4 CPU refit | 2.84 | 2.39 | 0.84× | 3.57 | 3.55 | 0.99× |
| BVH4 CPU optimize | 16.61 | 13.89 | 0.84× | 18.90 | 16.54 | 0.88× |
| BVH8 CPU build | 20.45 | 17.61 | 0.86× | 22.12 | 19.83 | 0.90× |
| BVH8 CPU closest hit | 5.52 | 5.36 | 0.97× | 6.39 | 6.12 | 0.96× |
| BVH8 CPU occlusion | 5.31 | 4.31 | 0.81× | 5.42 | 5.02 | 0.93× |
| BVH8 CPU closest hit with opacity | 8.97 | 8.27 | 0.92× | 10.13 | 9.63 | 0.95× |
| BVH8 CPU occlusion with opacity | 8.69 | 8.04 | 0.93× | 8.97 | 9.05 | 1.01× |
| BVH8 CPU refit | 3.09 | 2.65 | 0.86× | 4.12 | 3.81 | 0.92× |
| BVH8 CPU optimize | 17.08 | 14.19 | 0.83× | 19.36 | 16.88 | 0.87× |
| DOBB build | 25.48 | 22.55 | 0.89× | — | — | — |
| DOBB closest hit | 13.49 | 9.85 | 0.73× | — | — | — |
| DOBB occlusion | 13.80 | 8.58 | 0.62× | — | — | — |
| Bonsai HQ build | 10.68 | 11.80 | 1.10× | — | — | — |
| Bonsai HQ closest hit | 10.53 | 10.66 | 1.01× | — | — | — |
| Bonsai HQ occlusion | 9.13 | 9.31 | 1.02× | — | — | — |

</details>

<!-- /timings -->

<details>
<summary>Linux x86-64 · BVH4 and BVH8 results at 21b085b</summary>

The [native x86 job](https://github.com/larsbrubaker/tinybvh-rust/actions/runs/51848060917/job/160294153690) ran the same bunny workload with AVX2 and FMA available. These are median milliseconds from five timed runs after warmup. All hit, shadow and traversal cost comparisons matched. Hosted runner speeds vary, so compare the two languages within each row.

| Layout | Query | C++ · 1 worker | Rust · 1 worker | C++ · 4 workers | Rust · 4 workers |
| :--- | :--- | ---: | ---: | ---: | ---: |
| BVH4 f32 | Closest hit | 5.14 | 5.78 | 1.95 | 2.54 |
| BVH4 f32 | Occlusion | 3.52 | 5.22 | 1.33 | 2.00 |
| BVH4 f32 | Closest hit with opacity | 10.26 | 11.31 | 3.58 | 4.54 |
| BVH4 f32 | Occlusion with opacity | 7.61 | 10.09 | 2.87 | 3.92 |
| BVH4 f64 | Closest hit | 5.55 | 6.36 | 2.18 | 2.71 |
| BVH4 f64 | Occlusion | 4.12 | 6.52 | 1.56 | 2.44 |
| BVH4 f64 | Closest hit with opacity | 10.94 | 11.69 | 4.07 | 4.71 |
| BVH4 f64 | Occlusion with opacity | 7.99 | 12.34 | 3.26 | 4.73 |
| BVH8 f32 | Closest hit | 4.38 | 6.79 | 1.74 | 2.78 |
| BVH8 f32 | Occlusion | 3.56 | 6.64 | 1.39 | 2.27 |
| BVH8 f32 | Closest hit with opacity | 8.16 | 11.62 | 3.05 | 4.70 |
| BVH8 f32 | Occlusion with opacity | 7.44 | 11.75 | 2.76 | 4.27 |
| BVH8 f64 | Closest hit | 8.19 | 7.76 | 3.29 | 3.40 |
| BVH8 f64 | Occlusion | 7.86 | 8.31 | 3.40 | 2.92 |
| BVH8 f64 | Closest hit with opacity | 13.91 | 12.30 | 5.29 | 5.19 |
| BVH8 f64 | Occlusion with opacity | 13.38 | 14.19 | 5.63 | 5.16 |

</details>

<details>
<summary>Method, compiler settings and how to update these numbers</summary>

Run `python3 benches/readme.py` on an idle reference machine with the C++ submodule initialized. It runs the native and packed comparisons, rejects reported output differences and replaces both tables. CI checks the benchmark inputs with `python3 benches/readme.py --check` so library or benchmark changes require a fresh run.

For a scalar baseline or a direct native comparison, run

```sh
RUSTFLAGS="-C target-cpu=native" cargo bench --bench compare
NATIVE_CPP=1 RUSTFLAGS="-C target-cpu=native" cargo bench --bench compare
```

Both runs time the same upstream bunny triangle data and 65,536 orthographic rays. They report median milliseconds over five timed repetitions after warmup, including per-batch scheduling. The first run compares the scalar builder with identical fields and traversal costs required. The second enables upstream's platform builder. Single precision uses Bonsai on AArch64 (NEON) and AVX-capable x86-64. All comparisons require identical hit fields, shadow flags and traversal costs. The remaining timings measure conversion to MBVH4 and MBVH8, four optimizer iterations on an independently built midpoint tree and scalar BuildHQ with eight bins.

The **Binned build** row uses the native SIMD builder for f32 when available and the scalar builder for f64. It measures the direct Rust and C++ library calls with their default allocators. Both sides compact serially outside the timer before comparing the tree.

The H-PLOC and presplit rows time construction from the same input triangles. Presplitting uses the scalar binned builder with a 30% split budget and the post-pass enabled. Both sides compact the presplit tree serially after timing. The comparison checks all initialized binary node fields and primitive indices. H-PLOC is compared in its original emission order. The pinned C++ H-PLOC builder runs serially in both tables. Rust can compute Morton codes and cluster independent ranges in parallel on native CPUs. Use the single-worker table to compare serial performance.

The full sweep row times construction alone. Large subtrees share workers in proportion to their triangle counts. Two-triangle ranges need only one cost comparison. Each axis keeps the bounds beside each primitive ID so both passes read them in order. This trades memory for fewer scattered reads. The three sorted arrays and partition buffer use an extra 96 bytes per fragment in f32 or 192 bytes in f64 compared with storing IDs alone. After timing, both implementations compact the resulting tree serially so the comparison can check every node field and primitive index independently of parallel allocation order.

Both implementations convert the same binary tree to MBVH4 first and MBVH8 second. If the source is unordered, the MBVH4 timing includes compaction. MBVH8 then uses the ordered tree. The benchmark compares primitive order, node bounds, leaf spans and child indices outside the timers.

For refit, both implementations start with a serial midpoint tree and move every vertex by 0.25 along Z before timing the bounds update. C++ refits serially. For BVH2, Rust workers refit complete subtrees within disjoint node ranges. A reverse pass finishes parents that span ranges and their ancestors. For MBVH4 and MBVH8, [workers](src/wide_bands.rs) update leaves and their parents in independent groups of subtrees. A reverse pass finishes shared ancestors. Narrow or deep trees can fall back to parallel leaf updates and a serial parent pass. Both paths combine child bounds in slot order. The benchmark checks every bound and excludes the initial wide conversion from refit timings. For verbose trees, workers follow parent links and merge bounds when both children finish. Reports that cross worker boundaries are processed after the workers join. The verbose timing excludes conversion and checks every reachable node’s bounds. This isolates refit from schedule-dependent node numbering in the threaded C++ builder. The benchmark compares optimized, HQ and refitted node fields and primitive order at both worker counts.

The leaf fitting and compaction rows use another serial midpoint tree. Each implementation fits four primitives per leaf, then compacts that result. The timer excludes construction and measures each operation separately. The benchmark checks the final node fields and primitive order against C++. Ratios are Rust elapsed time divided by C++ elapsed time.

The **with opacity** rows repeat the closest-hit and occlusion batches on the same packed trees. Each triangle gets a deterministic 8×8 opacity map. Attaching the maps is outside the timer. Both sides retain one extra word for hits exactly on the last triangle’s outer edge. The comparison checks the hit distance, barycentrics, primitive ID, occlusion flag and traversal cost for every ray.

Add `PACKED=1` to either benchmark command to compare BVH4_CPU, BVH8_CPU and single-precision DOBB. With native SIMD enabled, this run also measures Bonsai HQ build, closest-hit and occlusion times. Both CPU layouts use the same scalar binary builder with forced splits. The packed refit rows include updating BVH2 after a 0.25 translation along Z, collapsing the hierarchy again and writing its traversal blocks. Packed optimization times four reinsertion iterations and another conversion. Both steps require identical SAH bits and block counts. DOBB uses the scalar builder followed by triangle pairing and eight-way widening. Upstream provides DOBB and the Bonsai HQ SIMD builder only in single precision. The second command enables native C++ traversal kernels and selects matching NEON, SSE4.2 or AVX2 arithmetic on supported hosts. Each comparison reports differences in hit records, occlusion flags and costs separately.

</details>

### Sponza speed test

Run `cargo run --release --example speedtest` from the repository root with the C++ submodule initialized. The example loads Crytek’s 262,267-triangle Sponza scene. It warms up once and averages nine serial refits for BVH2, MBVH4 and MBVH8, following the upstream example.

The table reports millions of primary, shadow and diffuse rays per second. Each column measures three batches of 307,200 rays after warmup. Compare single- and double-precision BVH2, double-precision BVH4 HQ, and single-precision HQ variants of BVH2, BVH4, BVH8 and BVH_GPU. All seven run on the CPU, including the host traversal of BVH_GPU.

- Use `-- --builders` for build times and tree quality. Compare midpoint, reference, full sweep, presplitting with and without a post-pass, double precision, native SIMD when available, and spatial splits.
- Use `-- --optimize` for the change in surface area heuristic (SAH) and ray cost after optimizing the reference and full-sweep trees, followed by optimized BVH8 throughput.
- Use `-- --compressed` to measure CPU traversal of compressed BVH8 nodes with triangle edges and precomputed transforms.
- Use `-- --full` for the threaded primary-ray benchmark on the optimized full-sweep tree. Each worker takes 10,000 rays at a time. The last 7,600 rays stay untouched because the C++ loop stops after 245 whole batches. The output shows throughput for the 2,450,000 rays actually traced and the original calculation using all 2,457,600 rays.
- Use `-- --serial` for one worker or omit it to use available CPU threads for building and tracing.
- Use `-- --scalar` to disable SIMD builders and select scalar packed traversal. The flags can be combined.

The [Sponza test](tests/speedtest.rs) compares the unrounded C++ node counts, SAH, endpoint overlap (EPO) and ray costs wherever the original example reports them. A dash means the example omits that metric. Its ray cost includes the warmup in the total and divides by the number of rays in the three timed passes. Throughput excludes warmup. The full-batch test keeps the warmup hits for the next three passes, matching the C++ worker loop.

```sh
cargo run --release --example speedtest -- --full --compressed
cargo test --release --test speedtest -- --test-threads=1
```
- The example reproduces the random sequences and argument order for Apple Clang on macOS and GCC with glibc on Linux. Other C runtimes may generate different diffuse rays.

The parity test compiles the upstream camera and secondary-ray loops. It checks each ray, hit, traversal cost and shadow result. For single-precision triangle BVH2, `intersect_mesh_batch_with_fma` and `occluded_mesh_batch_with_fma` let you match the reference compiler’s fused or separate slab arithmetic.

### Find a lower-cost tree

[![Open the optimizer with Suzanne and her bounding boxes](https://raw.githubusercontent.com/larsbrubaker/tinybvh-rust/main/README_OPTIMIZER.png)](https://larsbrubaker.github.io/tinybvh-rust/?model=optimizer)

In [Example 19](https://larsbrubaker.github.io/tinybvh-rust/?model=optimizer), select **Find best of 240 settings** to trace the same 256 rays through each tree. The lowest mean traversal cost wins. Ties keep the earlier result, starting with the baseline. Switch between object and interior rays to see how the workload changes the result.

**One reinsertion pass** shows the proposed edit even if it costs more. Use **Cost** and click a pixel to inspect the ray from that camera position. The table reports the surface area heuristic (SAH), endpoint overlap (EPO) and mean cost of the representative rays. Those rays stay fixed as you orbit.

### Native optimizer

The [optimizer](examples/optimizer.rs) measures tree quality on a representative ray set. Try a small sweep on Suzanne. It saves a tree when the mean traversal cost improves on the baseline. Once you see `Saved`, run the second command to resume from disk and test five reinsertion passes.

```sh
cargo run --release --example optimizer -- --mesh cpp-reference/testdata/suzanne.bin --scalar --rays 256 --max-bins 8 --prefix target/suzanne
cargo run --release --example optimizer -- --mesh cpp-reference/testdata/suzanne.bin --scalar --rays 256 --iterations 5 --prefix target/suzanne
```

Both stages embed the original mesh and packed vertex colors in new cache files, so `Bvh::load` can open them directly. The optimizer still accepts older caches without embedded geometry when you supply the original mesh. Use a separate `--prefix` per mesh.

Add `--epo` to report endpoint overlap during the sweep and use it to select reinsertion moves. With no arguments, the example runs all 240 bin settings on Sponza with two million rays. If the baseline wins, the optimizer leaves any existing cache untouched.

Run `cargo test --release --test optimizer_sponza` to compare that full sweep with C++. It checks all generated ray origins and directions, then compares SAH, the eight worker cost sums and the mean cost for the baseline and every bin setting.

To compare full sweep, binned SAH and spatial splits on the same rays, run the CPU part of stage three. The CSV includes seven fresh trees and any saved candidates under the selected prefix. Three rows show the effect of 50 optimization iterations. Each CPU time averages ten serial BVH8 passes after one warmup.

```sh
cargo run --release --example optimizer -- --report --mesh cpp-reference/testdata/suzanne.bin --prefix target/suzanne --scalar --rays 256 --epo
```

Add `--hploc FILE` to compare a prebuilt H-PLOC tree for the same mesh and triangle order. Without that flag, `--report` looks for `hploc/<mesh stem>.hploc` beside the mesh. For Bistro, pass `--mesh cpp-reference/testdata/bistro_ext_part1.bin`. The optimizer appends part two and looks for `hploc/bistro.hploc`.

To import your own ordered binary tree in either precision, use `Bvh::from_ordered_nodes`. Start at node zero, reserve slot one and store siblings in forward pairs starting at even indices. The leaves must partition the primitive permutation from left to right. The constructor checks the hierarchy and bounds before returning a refittable tree.

### Measure traversal work with bvhopt

The [offline analyzer](examples/bvhopt.rs) ports the sampling and traversal measurements from upstream’s newer `tools/bvhopt.cpp`. Try a fixed camera and put the more frequently visited child first.

```sh
cargo run --release --example bvhopt -- cpp-reference/testdata/suzanne.bin -camera -hotorder -rays 1024
```

One set of rays estimates how often each node is visited. A separate set scores the resulting trees. Compare the plain and weighted rows to see how those estimates affect BVH4 and BVH8. The last column counts four primitive slots for each group of up to four triangles. The binary GPU row models a walk that skips the root box test. All rows report average work per ray on the CPU.

Omit `-camera` to sample around the scene. Use `-seed` for reproducible inputs and `-visitmin` to adjust when a child falls back to its surface area ratio. The defaults are 100,000 primary rays per set and eight visits. This command currently analyzes the initial tree. Use the native optimizer above to search for and save a lower-cost tree.

#### Check mesh quality and baseline costs

Use `--baseline` to compare the starting surface area heuristic (SAH) and endpoint overlap (EPO) scores for the eight targets. Targets with the same leaf size share a build. A limit of zero lets SAH choose the leaf size.

```sh
cargo run --release --example bvhopt -- cpp-reference/testdata/suzanne.bin --baseline --target all -audit
```

`-audit` reports non-finite, zero-area and duplicate triangles. Replace it with `-fix` to exclude those triangles from the baseline tree while leaving the file and surviving triangle IDs unchanged. Duplicate detection keeps the first copy even if colors differ. Reversing the winding makes a distinct triangle. Add `-nosplits` to measure the baseline without spatial splits.

#### Inspect the density grid

The optimizer estimates how much triangle area lies inside a box by sampling a 3D grid. Compare the total area deposited in the grid with the interpolated estimate at the mesh bounds. Use `-epores` to change the resolution from 128 cells per axis. Doubling it uses roughly eight times the memory.

```sh
cargo run --release --example bvhopt -- cpp-reference/testdata/suzanne.bin --density -epores 32
```

#### Compare optimizer starting trees

Try the six-candidate sweep with four workers. The CSV gives SAH and EPO immediately after construction, then the fractional cost removed by subtree rebuilding, the resulting SAH and EPO, node slots and reference count.

```sh
cargo run --release --example bvhopt -- cpp-reference/testdata/suzanne.bin --candidates --target bvh -sweep -threads 4
```

The default compares SBVH and Bonsai HQ. Add `-prepass` to try 50 rebuilds per eligible subtree. Alternatively, use `-profile fast` for one tree, `-profile hq` for two with rebuilding or `-profile extreme` for all 53 with rebuilding. Larger sweeps distribute candidates across available CPUs. Use `-noexplode` to keep the builder’s leaf sizes. This comparison stops before optimizer rounds and winner selection.

#### Measure subtree optimization

Use `--stage-zero` to see the initial cost from the optimizer’s density estimate. Each subtree gets credit for the triangle area it already contains. Set `-epoguide 0` for surface area alone. The default weight is 0.5. The cost is unnormalized, so compare it within the same mesh and settings.

To try two bottom-up sweeps, run

```sh
cargo run --release --example bvhopt -- cpp-reference/testdata/suzanne.bin --stage-zero --target bvh -profile fast -epores 32 -reinsert 5 -sweeps 2 -treelet 6,8 -agglom 12 -anneal 0.02 -rebuild 8 -attempts 4 -exact 8 -leaf 4
```

This example runs five serial reinsertion iterations and two treelet sweeps. The exact search considers six branches in smaller subtrees and eight near the top. Clustering considers twelve on eligible nodes. The last sweep accepts improvements only.

The rebuild step tries four alternatives for each of up to eight subtrees. With `-leaf 4`, the optimizer merges eligible spatial references and considers collapsing subtrees into leaves of up to four references. Add `-nounsplit` to skip merging. Before the final collapse, `-exact 8` searches all partitions of eligible subtrees with up to eight references and chooses leaf sizes and topology together. The `bottom_wins` column counts accepted replacements. Compare `initial_cost` with `subtree_cost` and check `rebuilt` and `merged` for accepted changes. Without `-rounds` or `--rung`, these diagnostics run each requested stage once in sequence and refresh the area estimates between stages.

#### Run the optimizer for several rounds

```sh
cargo run --release --example bvhopt -- cpp-reference/testdata/suzanne.bin --stage-zero --target bvh -profile fast -rounds 3 -fast -fastmu 3 -reinsert 4 -treelet 4,5 -exact 7 -epores 12
```

`-profile fast` selects one starting tree. `-fast` uses the native parallel optimizer for reinsertion. Omit `-fast` to run the serial search. The default stopping rule ends the search when the relative improvement in surface area cost is at most 0.01%.

To try one upstream effort level, use `--rung fast`, `--rung hq` or `--rung extreme` with `--stage-zero`. For example, `-profile fast --rung hq -rounds 2` runs the HQ search on one starting tree for at most two rounds. Explicit effort flags take precedence, including zero where it disables a pass.

Add `-epogate -gatepatience 2` to judge each round by exact triangle overlap and surface area. A round that fails to lower the score is undone. Two retries are allowed before the third consecutive failure stops the search. Compare `entry_score` and `round_score` within a run. The separate `final_sah` column measures the tree after final leaf sizing. Each starting tree gets its own row.

#### Choose the best effort level for each starting tree

```sh
cargo run --release --example bvhopt -- cpp-reference/testdata/suzanne.bin --ladder sah --target all -profile hq -rounds 2 -reinsert 4 -treelet 5,6 -exact 7
```

Each starting tree gets a fast run and an independent HQ run. The lower score wins, with ties going to fast. Use `-profile extreme` to add a third run and expand the starting set to 53 candidates. The example limits the work per run so you can compare all eight layouts quickly.

`--ladder sah` minimizes surface area cost. `--ladder epo` accounts for triangle overlap and rolls back rounds that fail to improve that metric. Each row reports the scores before final leaf sizing, the winning profile, and both costs after sizing. Blank score columns indicate profiles that did not run. Use `--ladder raycost` to rank profiles by traversal work on fit rays. For Bonsai, this also measures the binned, full sweep and H-PLOC top trees before optimizing. The scalar reference falls back to the same spatial builder for all three. The `gate_target` column identifies the layout used for all targets sharing a leaf budget. Ray cost requires unfiltered geometry. The tool reports results in CSV and does not yet write optimized files.

```sh
cargo run --release --example bvhopt -- cpp-reference/testdata/suzanne.bin --ladder raycost --target all -profile hq -epores 12 -rays 257 -rounds 1 -reinsert 4 -treelet 5,6 -exact 7
```

#### Judge rounds with measured rays

```sh
cargo run --release --example bvhopt -- cpp-reference/testdata/suzanne.bin --stage-zero --target all -profile fast -rounds 2 -fast -reinsert 3 -sweeps 1 -treelet 4,5 -exact 7 -epores 12 -rays 257 -gate
```

`-gate` measures node and primitive tests on a temporary collapsed tree. A rejected round restores the previous tree. The optimizer uses the fit rays here and reserves the separate scoring rays for comparing candidates. Targets with the same leaf budget share a run. The CSV names the representative layout in `gate_target`. Select one target to measure that layout independently.

`-gatetime` uses the fastest of `-timingruns` traversal samples, three by default. These scores vary by machine and load. Both AMD hardware layouts use deterministic work counts because they lack a CPU traversal kernel. As in upstream, active geometry filtering with `-fix` disables the measured gate.

#### Calibrate traversal costs

To estimate the cost of a triangle test relative to a node test, run calibration on an idle machine.

```sh
cargo run --release --example bvhopt -- cpp-reference/testdata/suzanne.bin -calibrate --target all -rays 24576
```

Choose a comma-separated list such as `--target bvh4cpu,bvh8cpu` to compare specific layouts. All timings use CPU traversal, including for layouts designed for GPUs.

| Targets | What calibration measures |
| --- | --- |
| `bvh`, `bvhgpu` | Binary trees with and without a root box test |
| `bvh4cpu`, `bvh8cpu` | Packed CPU traversal with the native kernel |
| `bvh4gpu`, `bvh8cwbvh` | CPU traversal of four-wide and compressed eight-wide GPU data |
| `bvh4amdhw`, `cwbvh8amdhw` | No CPU traversal available. The tool reports this and skips timing. |

The analyzer groups misses separately and divides hits by distance, then times eight builds in rotating order. Add `-fitdetail` to see individual samples and `-timingruns 8` for more passes. A dash under `c_int` means there is no usable estimate. Read the verdict before using the result. The command leaves the library defaults unchanged.

## Ray explorer

### Run the native demo while editing

From `tinybvh-rust` in a Rust Apps checkout, run **`cargo dev`**. See the [native and browser setup guide](demo/README.md) for dependencies and scene arguments. Install the watcher once with `cargo install cargo-watch` if needed. The command starts the same demo as `cargo run` and restarts it when you save changes to the library, examples, demo, shaders or shared AGG controls. Keep the terminal open and press Ctrl+C to stop. The first build compiles the native graphics dependencies.

### Explore in the browser

[Open the demo](https://larsbrubaker.github.io/tinybvh-rust/), select **Cost**, click the shell to pin a ray, then switch from **Midpoint** to **Binned SAH**. The camera and ray stay fixed. Compare the number of visited nodes and triangle tests.

| View | What to look for |
| --- | --- |
| Shaded | Gold boxes mark the selected tree level. Mint boxes show the nodes the ray entered. |
| Depth | Deepest node reached by each ray, starting at zero. The scale tops out at 24. |
| Cost | Node visits plus triangle tests per ray. The scale tops out at 85. |

Choose **DOBB** to see an eight-way tree with rotated bounds. The node count covers packed interior nodes. A leaf occupies a slot in its parent. The level slider stops at 3 for this layout to keep the overlay readable, then restores your previous setting when you return to a binary tree. DOBB requires at least three triangles.

Drag to orbit, middle-drag to pan and scroll to zoom. Hold Command or Ctrl and drag to rotate from any tool. Add Shift to pan or Option/Alt to zoom. Right drag accepts the same modifiers. The ring shows the temporary tool until release. Click a face, edge or corner on the AGG tumble cube to align the view. Arrow keys rotate, Shift + arrows pan and + / − zoom. **F** fits, **O** switches projection, **T** switches between turntable and free rotation, and **Home** resets.

Bookmark a scene with a model link such as [the viewer](https://larsbrubaker.github.io/tinybvh-rust/?model=viewer). Local STL files stay in memory.

| Example | Scene | Feature |
| --- | --- | --- |
| 01 | 8,192 random triangles | A single test ray |
| 02 · 03 | Sponza spheres | Custom primitives and shadows in f32 and f64 |
| 04 · 05 | Eight bunnies | Two-level instancing in f32 and f64 |
| 06 | Falling sphere | Collision detection and tree rebuilds |
| 07 | 1,024 rays | WebGPU batch, CPU fallback and CSV comparison |
| 07a · 07b | Compressed wide BVH | WebGPU closest hits and bounded shadows with edges or transforms |
| 08 | Sponza heatmap | Traversal cost at 1600 × 900 |
| 09 | ASCII sphere flake | Terminal rendering at 16 samples per character |
| 10 | Sponza normals | BVH4 traversal in bundles of 64 rays |
| 11 | AMD BOX32 | Portable WebGPU traversal of the four-way hardware layout |
| 12 | Sponza path tracer | Accumulate samples and watch indirect lighting converge |
| 13 | Voxel car | Traverse sparse groups, bricks and colored voxels |
| 14 | [Sponza BVH study](https://larsbrubaker.github.io/tinybvh-rust/?model=xray) | Compare MBVH8 and DOBB with leaf X-rays and traversal heatmaps |
| 15 | [Dragon grid](https://larsbrubaker.github.io/tinybvh-rust/?model=gpu2) | Trace 3,375 instances of one mesh with progressive WebGPU lighting |
| 16 · 16a | Hair strands | Follow curved and straight splines with roving capsules |
| 17 · 17a · 17b | Mango tree | Compare [masked leaves](https://larsbrubaker.github.io/tinybvh-rust/?model=foliage), [unmasked leaves](https://larsbrubaker.github.io/tinybvh-rust/?model=foliage_raw) and [voxels](https://larsbrubaker.github.io/tinybvh-rust/?model=foliage_voxel) |
| 18 | [Sponza wavefront](https://larsbrubaker.github.io/tinybvh-rust/?model=wavefront) | Refine a 720p view with direct light, a diffuse bounce and shadow rays |
| 19 | [BVH optimizer](https://larsbrubaker.github.io/tinybvh-rust/?model=optimizer) | Compare 240 spatial bin settings on Suzanne and inspect a reinsertion pass |

| [16 · Curly hair](https://larsbrubaker.github.io/tinybvh-rust/?model=hair_curly) | [16a · Straight hair](https://larsbrubaker.github.io/tinybvh-rust/?model=hair_straight) |
| :---: | :---: |
| [![Open the curly hair demo](https://raw.githubusercontent.com/larsbrubaker/tinybvh-rust/main/README_HAIR_CURLY.png)](https://larsbrubaker.github.io/tinybvh-rust/?model=hair_curly) | [![Open the straight hair demo](https://raw.githubusercontent.com/larsbrubaker/tinybvh-rust/main/README_HAIR_STRAIGHT.png)](https://larsbrubaker.github.io/tinybvh-rust/?model=hair_straight) |
| 98 strands · 6,175 spline segments | 100 strands · 5,829 spline segments |

| [17 · Leaf opacity maps](https://larsbrubaker.github.io/tinybvh-rust/?model=foliage) | [17b · Voxel reconstruction](https://larsbrubaker.github.io/tinybvh-rust/?model=foliage_voxel) |
| :---: | :---: |
| [![Trace the textured tree](https://raw.githubusercontent.com/larsbrubaker/tinybvh-rust/main/README_FOLIAGE.png)](https://larsbrubaker.github.io/tinybvh-rust/?model=foliage) | [![Trace the voxel tree](https://raw.githubusercontent.com/larsbrubaker/tinybvh-rust/main/README_FOLIAGE_VOXEL.png)](https://larsbrubaker.github.io/tinybvh-rust/?model=foliage_voxel) |
| 51,251 masked leaf triangles | 256³ voxels sampled along three axes |

These renders and the voxel reconstruction are based on [Mango Tree](https://sketchfab.com/3d-models/mango-tree-4b186052228d43d8b3fbb63213677de8) by [stealth86](https://sketchfab.com/stealth86), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

<details>
<summary>Example details and reference comparisons</summary>

Choose **Example 01** to trace the upstream minimal example's ray through 8,192 random triangles. The same example runs with `cargo run --example minimal` in a checkout. A fixed Park-Miller sequence replaces platform-dependent C rand() for reproducibility. The scalar builders receive the same generated geometry in the C++ comparison. The [example inventory and integration notes](https://github.com/larsbrubaker/tinybvh-rust/blob/main/PORTING_PLAN.md) track the remaining work.

Examples 02 and 03 use the original Sponza test data from the pinned TinyBVH revision. Each triangle produces one sphere. Both the camera rays and the directional shadow rays use custom geometry callbacks.

Examples 04 and 05 place eight copies of the sphere bunny in Sponza. Single precision uses a point light with shadows. Double precision keeps the upstream float camera and uses directional lighting. Example 06 rebuilds the top-level tree as a falling sphere collides with the mesh. Use **Step** for one physics tick, **Play** to advance between renders, or **Reset** to return to the first tick. Native example tests render independent scanlines on available CPUs.

From a checkout with the submodule initialized, render Examples 02–05 without a window.

```sh
cargo run --release --example instancing_double -- --sequence
```

Choose `custom`, `custom_double`, `instancing` or `instancing_double`. Each writes an 800 × 600 PPM image to `target/<example>/`. Add `--sequence` for three more camera poses or `--out DIR` to choose a directory. Native tests compare all 16 frames pixel by pixel with C++. The explorer uses the shared tumble cube for navigation.

The collision example uses single-precision shading by default. Add `?fabs=64` to match C++ standard libraries that promote the unqualified fabs call to double. The test harness probes that expression before comparing frames. Native tests check every sphere height through tick 1,024. Rust and Chromium compare all pixels at ticks 1, 2, 28 and 1,024 with the original C++ example. The browser also reloads tick 28 and checks that the same frame returns.

Example 07 runs the upstream `minimal_gpu` batch of 1,024 rays on WebGPU when available. The viewer still renders on the CPU. Download the CSV for individual results. The browser compares each distance, barycentric coordinate and triangle ID with Rust on the CPU. Run `node demo/batch-test.cjs` with Playwright available and the demo served on port 8743 to compare the CSV against C++ `BVH_GPU::Intersect`. Set `REQUIRE_GPU=1` to require an adapter. This checks the host reference. OpenCL device comparisons remain pending.

**07a and 07b** trace the same scene through a compressed eight-way BVH. Choose **edges** for three 16-byte blocks per triangle or **transforms** for four. The second half of the ray fan spans all eight octants. Each primary has a second query with a shorter distance limit. The interactive view and inspector use the binary CPU tree.

The test compares the WebGPU output with `BVH8_CWBVH::Intersect` and `IsOccluded` on the C++ host. Each layout produced **817 hits, 207 misses and 662 blocked shadows** on Apple Metal and software WebGPU. Download the CSV to inspect each hit, shadow limit and comparison. These are traversal tests for the layout used by `gpu2`. For the instanced scene and lighting comparison, see Example 15.

Example 08 reproduces the 1600 × 900 Sponza viewer. It maps the sum of node visits and triangle tests to the upstream heat palette, saturating at 256. White pixels miss the scene. The browser uses fused single-precision ray-box arithmetic to match C++ hosts advertising FP_FAST_FMAF. The native viewer accepts `--fused` or `--unfused` to match the reference compiler.

Example 09 renders 259 tessellated spheres as a 120 × 50 character image. Run `cargo run --release --example renderer` for the terminal version. Both versions trace 16 samples per character and compare the complete output with the original C++ example. Native rendering uses the available CPUs for tree construction and the batch of 96,000 rays.

Example 10 reproduces the upstream ray-bundle viewer. It builds a spatial BVH4 over Sponza, traces 16 × 16 tiles in packets of 64 rays and displays the surface normals.

The two native viewers can exchange the original 24-byte `camera.bin`. These commands render four Sponza heatmaps and then start the ray-bundle viewer from the last pose.

```sh
cargo run --release --example viewer -- --sequence --save-camera target/camera.bin
cargo run --release --example raybundle -- --camera target/camera.bin
```

Images go to `target/viewer/` and `target/raybundle/`. Add `--save-bvh target/bistro_opt.bvh` to the first command to save the tree with its vertex colors. Use `--serial-build` for repeatable node numbering. Frames render in parallel in both modes.

Example 11 builds the upstream AMD BOX32 buffer from 8,192 triangles with spatial splits. The WebGPU shader decodes it in software and traces the same 1,024 rays as Example 07. The tests check the packed buffer against C++ and the hit records against the C++ host traversal. Native AMD hardware instructions still require device validation.

Example 12 loads nine meshes on demand (78 MiB of geometry, 1,697,195 triangles). Select **Add sample** for one pass or **Refine** to keep sampling. Each pass estimates direct light and traces two diffuse bounces. A camera move clears the light sums and keeps the current random seed for that frame. **Reset view** also restarts the seed sequence.

Run the [path tracer](examples/pt.rs) from a checkout to save eight 800 × 600 images, including three camera moves and progressive samples between poses.

```sh
cargo run --release --example pt -- --sequence --save-camera target/pt-camera.bin
```

Use `--camera FILE` to start from a viewer or path tracer camera. The images go to `target/pt/` by default. Use `--reverse-rng` for C++ compilers that evaluate the random vector components from right to left. The [comparison test](tests/pt.rs) checks the compiler’s evaluation order for both light sampling and diffuse bounces. It compares the floating-point light sums and displayed pixels against the [upstream path tracer](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_pt.cpp).

Example 13 loads the upstream voxel car. The grid stores 44,692 colored voxels in 8 × 8 × 8 bricks. A ray can skip an empty group of 64 bricks in a single step. The browser and native tests compare all 480,000 pixels of the original camera view. The C++ test driver needs zlib headers and the tests use gzip to unpack the same grid.

In **Example 14**, choose one of 25 Sponza viewpoints and switch between **MBVH8** and **DOBB** without moving the camera. MBVH8 uses compressed axis-aligned boxes. DOBB can rotate boxes in nodes with leaf slots.

- **Leaf X-ray** brightens pixels where the primary ray visits more leaves.
- **Traversal heatmap** shows node visits in red, triangle tests in green and box tests in blue. Refine up to eight samples to average the work of primary rays, two diffuse bounces and shadow rays.

The [native sweep](examples/dobb_test.rs) writes images and detailed reports for both layouts. Try one viewpoint with two samples first.

```sh
cargo run --release --features diagnostics --example dobb_test -- --views 1 --samples 2 --heatmap
```

The [exhaustive Sponza comparison](tests/dobb_sweep.rs) matched all 128 million pixel values across both layouts, both modes and every accumulation step. [Validation details](PORTING_PLAN.md#upstream-examples) include the scene files and commands.

Open the two PPM images in `target/dobb-sweep/` and compare their costs by depth in `sponza-heatmap.txt`. The command also prints per-view CSV counters. Omit `--heatmap` for leaf X-rays. The default sweep runs 25 viewpoints at eight samples each, using available CPU workers. Use `--threads 1` for serial rendering or `--reverse-rng` to match a C++ compiler with right-to-left argument evaluation.

Use `--scene bistro` for the two-part Bistro exterior. For Hairball, extract `cpp-reference/testdata/hairball.zip` and pass `--scene hairball --data <directory>` pointing to the folder containing `hairball.bin`. The other upstream scene choices require `white_oak.bin`, `powerplant.bin` or `dragon_scene.bin`, which are absent from the pinned checkout.

**Example 15** shares one 871,306-triangle dragon across a 15 × 15 × 15 grid. A top-level BVH selects instances before the ray enters the dragon’s compressed eight-way tree. The camera starts facing into the grid. WebGPU traces up to three bounces per path and accumulates samples until you move. Without WebGPU, the viewer shows CPU depth.

Run `cargo run --release --example gpu2` for the native build and query stages. Append `-- --serial` for one worker. The 17,775 probes include one per instance and a 160 × 90 view through the grid. The C++ host, Rust and WebGPU on Metal and SwiftShader agree on every distance, barycentric coordinate, packed ID and shadow flag, including **12,248 hits and 10,369 blocked shadows**.

The OpenCL kernel uses different floating-point operations. Select `CwKernel::OpenClFused` with `set_kernel` to reproduce the [Apple M5 captures](tests/data/README.md) for both triangle formats. The Rust and WebAssembly color conversion also matches all 2,048 pixels from the OpenCL `Finalize` kernel on inputs around each 8-bit threshold.
**Five 1280 × 720 frames matched on Apple M5.** The browser runs Generate, Extend, Shade and Connect in strips of up to 64 rows. At full resolution the path and shadow buffers occupy 16.25 MiB. The test reads the visible canvas after each sample and checks all 4,608,000 pixels against the original OpenCL kernels with deterministic shadow accumulation. The upstream parallel shadow pass can lose contributions when two workers update the same pixel. The [reference procedure](tests/data/README.md#camera-and-lighting) explains how to reproduce both schedules.

### Query mixed GPU instances

The explorer’s [`MixedQuery`](demo/app/src/gpu.rs) can trace one batch through binary and compressed trees on the same WebGPU device. It uses eight storage buffers and returns distance, barycentrics, packed IDs, shadow flags and traversal counts. It lives in the demo so the core crate stays dependency-free.

The [mixed-layout test](demo/README.md#mixed-gpu-instance-test) checks **11,880 rays** against an independent Rust calculation and the pinned OpenCL kernels. It covers overlapping instances, opacity maps, translations and a transform with reflection, shear and nonuniform scale. On the hypotenuse of a triangle, binary and edge-encoded trees accept the hit. Precomputed compressed triangles exclude that edge.

The [glTF host packer](demo/scene/src/host.rs) also reproduces the pinned sample’s buffer writes. With multiple static meshes, the sample overwrites earlier triangles. The upload helper rejects that configuration. The [host tests](demo/scene/tests/host.rs) compare those writes offline against the original C++ loops.

### Render the Sponza wavefront example

[![Open Example 18, Sponza after four samples per pixel](https://raw.githubusercontent.com/larsbrubaker/tinybvh-rust/main/README_SPONZA.png)](https://larsbrubaker.github.io/tinybvh-rust/?model=wavefront)

[Open Example 18](https://larsbrubaker.github.io/tinybvh-rust/?model=wavefront) and choose **Refine** to accumulate light or **Add sample** to advance one pass. The shared camera controls restart accumulation when you move. Refresh restores the selected view. The native and WebAssembly explorers trace the packed GPU layout on the CPU. Both use the same [Rust math](demo/scene/src/portable.rs) for blue noise and subsequent random samples. The separate [browser reference test](demo/wavefront-test.cjs) uses host math to compare all 3,686,400 pixels across the first four passes with the upstream kernels running serially.

The [native port of tiny_bvh_gpu.cpp](examples/gpu.rs) loads Sponza, adds the overhead light and renders progressive samples at 1280 × 720. It uses CPU workers to run the wavefront algorithm over the same GPU buffers. The [release test](tests/gpu_example.rs) compares every primary path record, accumulated color and output pixel against serial Clang execution of the upstream kernels for the first 720p frame, ten consecutive 128 × 72 samples and a nine-frame sequence with camera motion. Hardware results can differ.

```sh
cargo run --release --example gpu -- --scalar --samples 10 target/sponza.ppm
```

Add `--serial` to use one worker. Omit `--scalar` to select the native builder.

### Inspect AMD device inputs

The [BOX32](examples/amd_hwrt.rs) and [GFX12](examples/amd_hwrt_bvh8.rs) examples build Sponza, trace a mouse ray and export buffers and launch parameters. Both run on the CPU. The [comparison](tests/amd_example.rs) records the C++ host calls without executing AMD kernels.

```sh
cargo run --release --example amd_hwrt -- --units 17 --mouse 640 360 --out target/amd4
cargo run --release --example amd_hwrt_bvh8 -- --units 17 --mouse 640 360 --out target/amd8
```

### Render the scene loader’s default OBJ view

The upstream [scene example](examples/gltf.rs) starts with an OBJ file. The pinned sources omit `dragon.obj`, so this port uses Suzanne. Supply `--obj mesh.obj` for another triangulated mesh. The loader accepts positions, UVs and vertex normals with positive or relative indices. Authored normals control smooth shading. Faces without them use the geometric normal.

Use `mtllib` and `usemtl` for diffuse colors, diffuse maps, normal maps and bump maps. Place the MTL and image files alongside the OBJ. The [texture loader](examples/gltf/texture.rs) reads sequential JPEG, PNG, TGA, uncompressed 24/32-bit BMP, binary PGM/PPM and TinyScene LDR caches. The upstream example treats pixels with an RGB sum of five or less as transparent and traces up to eight surfaces.

Add `--cache-textures` to write TinyScene LDR caches beside the OBJ textures. For example, `stone.png` produces `stone.bin`. Only three-character extensions qualify. Existing files are preserved. The loader reads matching caches automatically, so remove a stale cache after editing an image. The example recognizes the pinned MTL texture options when finding filenames. Like TinyScene, this shader ignores the option values and uses `bump_height` for bump strength.

The renderer loads the pinned `fairytale.jpeg` sky by default. Use `--sky` to supply an RGB JPEG, RGB PNG, Radiance HDR or TinyScene sky cache. Try `--sky cpp-reference/testdata/nightsky.hdr` for the pinned night scene. To reuse the decoded sky, add `--save-sky target/sky.bin` on the first run and `--sky target/sky.bin` on later runs. Saving requires a new file.

```sh
cargo run --release --example gltf -- --save-camera target/camera.bin > scene.ppm
```

### Reproduce the dragon render

```sh
cargo run --release --example gpu2 -- --camera
cargo run --release --example gpu2 -- --render target/dragons.ppm
cargo run --release --example gpu2 -- --serial --render target/dragons-serial.ppm
cmp target/dragons.ppm target/dragons-serial.ppm
```

The first command traces primary rays. The next two render five samples at 1280 × 720 in safe Rust. The threaded renderer assigns separate pixels to workers and accumulates each pixel’s shadows in reverse bounce order. Both modes produced identical PPM files on the M5.

| Compared with Apple M5 OpenCL | Native Rust | WebGPU on Metal | WebGPU on SwiftShader |
| --- | ---: | ---: | ---: |
| Generate and Extend, two camera views | 1,843,200 paths matched | 1,843,200 matched | 1,843,200 matched |
| Five 64 × 36 frames | All pixels matched | All pixels matched | All pixels matched |
| Five 1280 × 720 frames | All pixels matched | All pixels matched | All pixels matched |

The [math tables and test commands](tests/data/README.md#camera-and-lighting) reproduce the M5 camera arithmetic on other processors. The 720p comparison checks 4,608,000 displayed RGB pixels per backend with ordered shadow accumulation. These results cover the tested views and devices.

### Hair intersection and shading

**Examples 16 and 16a** trace each strand as a cubic B-spline. Short capsules follow the curve, and the surface normal at the nearest intersection determines the color. Orbit with the tumble cube to see where strands cross. Hardware WebGPU renders at 1280 × 720. With a software adapter or no WebGPU, the interactive viewer runs Rust in WebAssembly at 640 × 360.

The [hair comparison](tests/data/README.md#hair-rendering) covers both original camera frames at 1280 × 720. Native Rust, WebAssembly, Metal and SwiftShader each matched all 1,843,200 records, including traversal counts, hit distances, curve parameters, IDs, directions, normals and colors.

```sh
cargo run --release --example gpu_hair -- --render target/threaded
cargo run --release --example gpu_hair -- --serial --render target/serial
cmp target/threaded/hair-curly.ppm target/serial/hair-curly.ppm
cmp target/threaded/hair-straight.ppm target/serial/hair-straight.ppm
```

### Foliage and opacity maps

Example 17 traces three instanced glTF meshes against an HDR sky. Example 17a shows the upstream first launch, which returns early when there is no saved camera. Magenta flags hits on transparent texels. Saving the default camera enables opacity maps and the voxel view in the original program. The browser exposes all three views directly and downloads about 57 MiB on first use.

The standalone scene crate keeps glTF and image decoding out of the BVH library. Run these commands from the repository root. The renderer writes a PNG in the current directory. Substitute `raw` or `voxel` for `masked` to render the other views.

```sh
cargo run --release --manifest-path demo/scene/Cargo.toml --bin foliage -- masked
cargo test --release --manifest-path demo/scene/Cargo.toml
```

The native and WebAssembly explorers compute sky texture coordinates with the same [Rust math](demo/scene/src/portable.rs) for every camera position. This avoids baking the build machine’s rounding into the sky. A regression test checks all 480,000 default sky coordinates. Only the separate C++ comparison tests use host-generated coordinates.

</details>

<details>
<summary>Build and test the browser demo</summary>

The browser app uses the [rust-apps](https://github.com/larsbrubaker/rust-apps) checkout layout. Place `tinybvh-rust`, `agg-gui`, `agg-rust` and `tess2-rust` side by side using the [pinned revisions](.github/actions/build-demo/action.yml). Follow the [demo setup guide](demo/README.md) for the AGG GUI patch. The library builds independently of these UI dependencies.

Five [Thingi10K](https://larsbrubaker.github.io/Thingi10K/) presets use public domain or CC0 models. Local binary STL files stay in your browser. To build, install the wasm32-unknown-unknown Rust target and wasm-bindgen-cli 0.2.130, run `bash demo/build.sh`, then serve `demo/site` with a local HTTP server.

With Playwright and Chromium installed, run `node demo/app-test.cjs` to test the shared Rust application. The [verification instructions](demo/README.md#verification) cover native and browser frame comparisons, theme changes and navigation. The earlier JavaScript client lives under `demo/reference`. Its comparison scripts require the [reference build](demo/README.md#browser-build).

</details>

## API guide

Use [`math` and `double::math`](src/math.rs) for vector operations and row-major transforms.
`transform_point` applies translation and homogeneous division. Use `transform_vector`
for a ray direction so translation leaves it unchanged. For packed geometry,
[`math::add_xyz`](src/single.rs) adds an offset to XYZ and preserves every bit
of the fourth component, including a primitive ID stored as a float.

| Task | Starting point |
| --- | --- |
| Single-precision C protocol | [`c_api::SingleHandle`](src/c_api/single.rs) |
| Double-precision C protocol | [`c_api::DoubleHandle`](src/c_api/handle.rs) |
| Fast construction | `Bvh::build_quick` |
| General triangle queries | `Bvh::build` |
| Spatial splits | `Bvh::build_hq`, `Bvh::build_hq_strided` |
| Cache a triangle tree | `Bvh::save`, `Bvh::load`, `Bvh::load_with_mesh` |
| Sparse voxels | `VoxelSet::set`, `VoxelSet::update_top_grid`, `Instance::from_voxels` |
| Instances | `Instance::new`, `Bvh::build_instances` |
| Packed CPU traversal | `CpuBvh::<4>`, `CpuBvh::<8>` |
| Discrete oriented boxes (f32) | `DobbBvh::build`, `DobbBvh::from_bvh`, `DobbBvh::from_wide` |
| GPU memory layouts | `GpuBvh`, `Gpu4Bvh`, `CwBvh`, `Amd4Bvh`, `Amd8Bvh` |

<details>
<summary>Discrete oriented boxes</summary>

`DobbBvh::build(&mesh, 0)` pairs triangles, refits the tree and selects an eight-way layout by surface area. For indexed and interleaved data, use `build_indexed` and `build_strided`. To start from an ARM Bonsai tree, pass it to `from_bvh`. Start with ordinary triangle geometry, without spatial splits or presplitting. The tree must have an interior root after pairing.

Use `DobbBvh::from_bvh_configured` or `DobbBvh::from_wide_configured` with `DobbOptions` to select the upstream `DOBB_ALPHA` threshold per conversion. The default `alpha` of 0.9 requires a reduction of more than 10% in the summed child surface area before a node rotates. Set `alpha` to 0 to keep boxes axis-aligned, or set `force_internal_aabb` to keep only nodes without leaf children from rotating. The [rotation table](src/dobb/lut.rs) exposes 44 component values in `rotation_values` and their row-major indices in `rotation_indices`.

To match an unsuffixed C++ threshold such as `#define DOBB_ALPHA 0.9`, use `DobbOptions<f64>` with `DobbBvh::from_bvh_with_f64_alpha` or `DobbBvh::from_wide_with_f64_alpha`. The geometry and area sums stay in single precision. The final multiplication and comparison use double precision, which can change the chosen rotation near a tie.

Each 80-byte `DobbNode` stores up to eight quantized boxes. A rotation of 255 selects world space. Other values index `DobbLut::get().rotations`. The C++ traversal cost counts interior visits. The explorer adds triangle tests to that count for its **Cost** view. Enable the `diagnostics` feature for per-node and per-leaf callbacks.

</details>

<details>
<summary>Trace a scene with single-precision C API layout IDs</summary>

[`SingleHandle`](src/c_api/single.rs) supports all nine single-precision layouts. A binary top-level tree can mix `Layout::Bvh`, `Layout::Cpu4` and `Layout::Cpu8` instances. For nested trees, `hit.inst` identifies the innermost placement that owns the hit primitive. This example builds one mesh and places it twice. The ray hits the translated copy.

```rust
use tinybvh_rust::{c_api::{Layout, Quality, SingleHandle, SingleInstance}, Ray};
fn main() -> Result<(), tinybvh_rust::c_api::Code> {
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    let mut part = SingleHandle::new(Layout::Cpu8 as i32)?;
    part.build(&mesh, Quality::Default)?;
    let mut placements = [SingleInstance::new(0); 2];
    placements[1].transform[3] = 2.;
    let mut scene = SingleHandle::new(Layout::Bvh as i32)?;
    scene.build_tlas(&mut placements, &[&part])?;
    let mut ray = Ray::new([2.25, 0.25, 2.], [0., 0., -1.], 4.);
    scene.intersect(&mut ray)?;
    assert_eq!((ray.hit.inst, ray.hit.t), (1, 2.));
    Ok(())
}
```

For batches of 64 rays, use `intersect_bundle` and `is_occluded_bundle` on CPU4 or on the top-level tree. Group rays with the same visibility mask together. The AVX2 top-level kernel uses the first ray’s mask for the entire group.

Use `build_indexed` with `u32` indices or `build_strided` with 16-byte aligned vertex records. Keep intermediate trees for refits and optimization. The six additional layouts expose their buffers through `SingleHandle::buffer`.

| Layout | CPU ray queries | Cache input | Cache output |
|---|---|---|---|
| `Gpu` | Yes | BVH2 with geometry | None |
| `Gpu4`, `Cw` | Yes | Native or BVH2 with geometry | Native |
| `Amd4`, `Amd8` | Unsupported | Native or BVH2 with geometry | Native |
| `Dobb` | Yes | None | None |

Use `Quality::Default` for all six. The GPU layouts also accept `Quality::High`. Rebuild these layouts when geometry changes. Static GPU loads discard the intermediate tree, so run optimization before saving. See the [C++ comparisons](tests/support/c_gpu_layouts.rs) and [cache exchange tests](tests/support/c_gpu_cache.rs).

**Cache a mesh once.** Call `part.save("part.cpu8")?` to store the packed traversal blocks. For a reusable binary cache, build a `Layout::Bvh` handle and save it with its geometry. Both CPU4 and CPU8 can load that binary file with `load(path, None)`. A packed load supports traversal and drops the intermediate trees needed for edits. Use `save_bytes` and `load_bytes` to keep the exchange in memory.

**Trace custom shapes.** Implement [`CustomGeometry`](src/geometry.rs) and install both query callbacks with `set_custom_geometry(Some(&shapes))`. Use `build_custom(&shapes)` to compute bounds or `build_aabbs(&boxes)` to supply min/max pairs. Direct `SingleHandle` queries pass `ray.inst_idx` to the callback. It defaults to zero and is independent of the previous hit. A bounds build keeps the callbacks. A triangle rebuild clears them. The [disk example in the tests](tests/support/c_single_custom.rs) also shows how to change the callbacks without rebuilding the tree.

</details>

<details>
<summary>Moving double-precision callers from the TinyBVH C API</summary>

For applications that accept user-supplied rays, the protocol handles preserve TinyBVH’s validation rules. A NaN in the sum of the direction, distance limit and origin returns `Code::Fatal` on layouts that validate rays. The tree stays usable. For [bundles](tests/support/c_invalid_bundle.rs), a scalar query can update earlier lanes before reporting an error. The AVX2 path only validates rays during per-ray fallback and writes the results after the bundle succeeds.

Use [`c_api`](src/c_api.rs) when your caller already uses the layout IDs, build flags or status codes in `tiny_bvh_c.h`. The API is pure Rust. The reference C++ library runs only in comparison tests.

For C-compatible ray storage, use [`c_api::SingleRay` or `c_api::DoubleRay`](src/c_api/ray_records.rs). These 64-byte-aligned records include a cached reciprocal, an opaque `usize` in the auxiliary pointer slot and 56 application bytes. Call `set_direction` to update the direction and reciprocal together. The `init` method resets a reused ray while keeping both application fields. Read packed numeric hit fields by value.

```rust
use tinybvh_rust::c_api::{DoubleHandle, DoubleRay, Layout, Quality};

let triangles = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
let mut tree = DoubleHandle::new(Layout::Cpu4Double as i32).unwrap();
tree.build(&triangles, Quality::Default).unwrap();
let mut ray = DoubleRay::new([0.25, 0.25, 2.], [0., 0., -1.], 4.);
ray.hit.user[..4].copy_from_slice(&42u32.to_ne_bytes());
tree.intersect_record(&mut ray).unwrap();
let distance = ray.hit.t;
assert_eq!(distance, 2.);
assert_eq!(&ray.hit.user[..4], &42u32.to_ne_bytes());
```

Both handles support `intersect_record` and `is_occluded_record`. The single-precision handle also supports `intersect_record_bundle` and `is_occluded_record_bundle` for 64 lanes. Internally the handles pass compact rays to Rust traversal and custom geometry callbacks. The application fields stay with the caller.

To supply your own scheduler, use `SingleHandle::new_with_context` or `DoubleHandle::new_with_context`. Each handle copies the hooks from a [`BvhContext`](src/context.rs) at creation. The callbacks need a `'static` lifetime because a job can submit more work. Set `BUILD_THREADED` and clear `BUILD_USE_SIMD` for the [tested scalar paths](tests/c_scheduler.rs). The [layout tests](tests/c_layout_hooks.rs) check packed conversion and GPU optimization. The [maintenance tests](tests/c_maintenance_hooks.rs) cover refits, explicit optimization and `BUILD_POST_OPTIMIZE`. [Spatial builds](tests/c_hq_hooks.rs) support hooks in both precisions. For [single-precision SIMD binning](tests/c_simd_hooks.rs), set `BUILD_THREADED | BUILD_USE_SIMD | BUILD_BINNED`. For [Bonsai](tests/c_bonsai_hooks.rs), clear `BUILD_BINNED`. Add `BUILD_SPATIAL_SPLITS` for Bonsai HQ.

```rust
use tinybvh_rust::{c_api::{DoubleHandle, Layout, Quality}, double::Ray};

fn main() -> Result<(), tinybvh_rust::c_api::Code> {
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    let mut tree = DoubleHandle::new(Layout::Double as i32)?;
    tree.build(&mesh, Quality::Default)?;
    let mut ray = Ray::new([0.25, 0.25, 2.], [0., 0., -1.], 4.);
    tree.intersect(&mut ray)?;
    assert_eq!(ray.hit.t, 2.);
    Ok(())
}
```

Choose `Layout::Cpu4Double` for packed BVH4 traversal. Both layouts support indexed triangles and interleaved records through `build_indexed` and `build_strided`. Quick builds require unindexed binary geometry. A cache file that cannot be opened leaves the previous tree available. Check `last_error()` on the calling thread for a readable diagnostic. The process-wide callback receives the error code and the same text.

Use `last_error_bytes()` for exact C diagnostics, including inside the callback. The 511-byte limit can split a UTF-8 character. The text view uses replacement characters for invalid bytes. The byte view preserves the original bytes and omits the terminating zero. Successful calls leave the previous error intact.

`Config` describes the pinned C build and its record sizes. Rust uses borrowed slices and checked lengths. Use `info()` for counts, flags and bounds. `buffer(Buffer::Nodes)` borrows binary nodes or packed cache lines. Binary trees also expose the primitive permutation through `Buffer::PrimIndices`. Release these borrows before editing the tree.

For a moving mesh, pass the replacement positions to `refit`, `refit_indexed` or `refit_strided`. Keep the source primitive count fixed. Full-sweep presplit trees support refit. Rebuild spatial-split and binned presplit trees. Call `optimize(0)` to use the iteration count in the settings, or pass a positive count.

For binary trees in either precision, the C-compatible handles allow [128 pending right children](tests/support/c_depth.rs) during a cost query or conversion for optimization. A deeper tree can still fit if traversal visits enough right branches. On overflow, `sah_cost()` returns `Code::Fatal` and the handle remains usable. An overflow during `optimize()` invalidates the handle. The typed Rust trees use growable stacks for these operations.

Keep the intermediate trees if you need edits. With `BUILD_DISCARD_INTERMEDIATES`, packed BVH4 still supports ray queries. A cost query returns `Code::Fatal` and leaves the tree usable. Calling `optimize` in this state invalidates the handle, matching the C interface. Create a new handle to continue.

**Reuse a cached mesh at multiple positions.** Save a binary tree once, load it as a packed CPU4 tree and place it in a binary top-level tree. Each instance starts with an identity transform and all visibility bits enabled. Set its transform and mask before building. The top-level tree borrows the mesh handles and keeps its own copy of the placements.

```rust
use tinybvh_rust::{c_api::{DoubleHandle, DoubleInstance, Layout, Quality}, double::Ray};

fn main() -> Result<(), tinybvh_rust::c_api::Code> {
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
    let mut source = DoubleHandle::new(Layout::Double as i32)?;
    source.build(&mesh, Quality::Default)?;
    let bytes = source.save_bytes()?;

    let mut blas = DoubleHandle::new(Layout::Cpu4Double as i32)?;
    blas.load_bytes("mesh", &bytes, None)?;
    let mut instances = [DoubleInstance::new(0)];
    instances[0].transform[3] = 2.0;
    let mut top = DoubleHandle::new(Layout::Double as i32)?;
    top.build_tlas(&mut instances, &[&blas])?;

    let mut ray = Ray::new([2.25, 0.25, 2.], [0., 0., -1.], 4.);
    top.intersect(&mut ray)?;
    assert_eq!(ray.hit.t, 2.);
    Ok(())
}
```

Both handle types accept `build_tlas_with_allocator` when the application supplies the placement buffer. The callback receives the instance count and returns a vector with room for that many placements. Returning `None` or too little capacity gives `Code::OutOfMemory` before changing the scene or any placement fields. The default `build_tlas` reserves this buffer with `try_reserve_exact`. The handle allocator separately supplies the list of bottom-level references.

A single-precision bottom-level tree built from boxes can supply bounds before its traversal callbacks are installed. Install callbacks before building a scene that will trace those boxes. Rust reports `Code::InvalidArgument` if traversal reaches an unbound box tree.

Use `save(path)` and `load(path, None)` for files. File loads own embedded geometry. `load_bytes` can borrow the image, so keep it alive while using the handle. For a typed binary tree, `BvhSlot::reload_owned` copies embedded geometry out of a temporary buffer. Loading a packed CPU4 cache discards intermediate trees.

When supplying external geometry to a binary load, check both the primitive count and whether the mesh uses indices. A count mismatch preserves the previous tree. An index format mismatch can leave the handle empty.

</details>

<details>
<summary>Handle allocation and error recovery</summary>

Both protocol handles accept an [allocator](src/c_api/allocation.rs) for the header, the selected layout and the list of bottom-level trees in a scene. Binary midpoint, scalar binned, full sweep, H-PLOC, spatial (SBVH), TLAS, custom geometry and box builds also use it for nodes, primitive indices and fragment bounds. TLAS builds reserve these three arrays before writing inverse transforms or world bounds. A refused BLAS list leaves the old tree usable. A failed tree allocation invalidates the handle. Single precision also supports caller storage for binned, Bonsai and Bonsai HQ builds on NEON and AVX. Bonsai uses the allocator for the grid, cell order, pruning and top-tree candidates. Bonsai HQ requests two classification masks, partition summaries, worker tasks and space for packing cells. Packing replaces the original index buffer. A smaller binned rebuild can reuse the current node and index buffers. Binary GPU builds use the same allocator for the source hierarchy, GPU nodes and ordered vertices. Return a vector with room for `part.count()` elements. This example limits each individual request to 64 KiB.

```rust
use std::sync::Arc;
use tinybvh_rust::{c_api::{Code, DoubleHandle, HandleAllocator, HandlePart, Layout}, BvhContext};

struct Limit(usize);
impl HandleAllocator for Limit {
    fn allocate<T>(&self, part: HandlePart) -> Option<Vec<T>> {
        let count = part.count();
        if count.checked_mul(size_of::<T>())? > self.0 {
            return None;
        }
        let mut storage = Vec::new();
        storage.try_reserve_exact(count).ok()?;
        Some(storage)
    }
}

fn main() -> Result<(), Code> {
    let pool = Arc::new(Limit(64 * 1024));
    let tree = DoubleHandle::new_with_allocator(
        Layout::Double as i32, &BvhContext::default(), pool,
    )?;
    assert_eq!(tree.layout(), Layout::Double);
    Ok(())
}
```

If the layout request fails, the handle releases the header before reporting `Code::OutOfMemory`. If a replacement scene cannot allocate its list, the previous scene stays usable. Override `release` to receive each original vector after Rust drops its contents. The request sizes reflect Rust types.

**A failed binary buffer request invalidates the handle.** Drop it and create a new one before retrying. Successful rebuilds can reuse all three buffers when the mesh fits.

Scheduled binned and full sweep builds request a fresh atomic node counter before starting jobs. Full sweep also requests partition flags, three arrays of sort indices, the right-hand costs, three arrays of sorted bounds and a temporary array. The [scheduler comparison](tests/c_scheduler.rs) checks these requests and their releases against C++ with immediate and queued jobs.

With presplitting enabled, the scalar builders reserve room for the split budget and request a priority per triangle and a piece count per available slot. The number of fragments actually produced determines whether the scalar binned or full sweep builder starts worker jobs. H-PLOC requests a temporary tree, Morton keys, neighbor distances and cluster storage. It reuses the cluster buffer as a stack when writing the final tree.

The [binned SIMD builders](tests/c_simd_hooks.rs) decide whether to use workers from the original triangle count. A build with 49,999 triangles stays serial even when presplitting takes it over 50,000 fragments. At 50,000 triangles the threaded AVX path requests partition scratch for the full budget, including unused slots. If an active presplit budget is invalid, the handle returns `Code::InvalidArgument` before replacing the previous tree.

The spatial builder requests three node slots per input triangle and half that many index and fragment slots, rounded down. It requests partition storage after preparing the fragments. Large threaded builds also request two counters and three bin arrays. Compaction replaces the node and index buffers unless the root is a leaf. A rejected request invalidates the handle. Rust waits for submitted jobs before reporting a worker allocation failure.

Binary and binary GPU handles also use the allocator during optimization. They request a parent-linked tree and two buffers for sorting primitive IDs. When reinsertion runs, it also requests a compact node pool and ten work buffers. A refusal during explicit or post-build optimization invalidates the handle. [The comparison tests](tests/support/c_optimizer_alloc.rs) cover both precisions.

[Binary cache loads](tests/support/c_cache_alloc.rs) request node and primitive ID storage from the handle allocator. With embedded geometry, both `load` and `load_bytes` also request vertex bytes and any face index bytes. Providing external geometry skips those copies. Rust limits spare node capacity using the number of index records in the file and always reserves enough space for the live nodes.

[Loading a binary cache into BVH_GPU](tests/support/c_gpu_convert.rs) uses the allocator for both the temporary binary tree and the converted output. The load releases the binary tree before returning. Subsequent builds reuse the GPU node buffer when it has enough space.

[Direct CPU4 and CPU8 builds](src/c_api/protocol_cpu.rs) use the handle allocator for the binary tree, wide nodes, conversion workspace and packed lines. Rebuilding, refitting and optimizing reuse buffers that fit. With `BUILD_DISCARD_INTERMEDIATES`, only the packed output survives and further edits require a rebuild.

[Direct GPU builds](src/c_api/protocol_wide_source.rs) retain the binary and wide trees for optimization. GPU4 and AMD BOX32 reuse their output buffers. CWBVH and GFX12 can grow and trim their node buffers, and CWBVH tracks its triangle buffer separately. When presplitting creates extra fragments, `info().prim_count` and the packed file header report the fragment count. For example, [the cache test](tests/c_packed_presplit.rs) splits 19 triangles into 38 fragments. Pass 38 to CPU reload. The 19 original triangle IDs still index the source mesh, even when the postpass removes duplicate references. [The C++ comparison](tests/support/c_wide_build.h) checks host buffer contents and allocation failures across all seven packed CPU and GPU layouts.

[DOBB builds](src/dobb/protocol.rs) use caller-provided storage for temporary decisions, wide nodes, projections and packed output. Both SAH weights affect the build. Changing the traversal cost also changes the reported ray cost on an existing handle. Each interior visit adds the traversal cost truncated to an integer. DOBB does not support native cache loads. [The cache comparison](tests/support/c_cache_transition.rs) checks what remains in each live handle after successful and rejected loads.

[Converting a binary cache to CPU4 or CPU8](tests/support/c_wide_convert.rs) uses the handle allocator for the binary tree, wide nodes, conversion scratch and final traversal lines. The saved memory settings control when binary nodes are released and whether the loader computes the exact wide node count. Worker-local plans and job lists still use Rust storage.

The same [file and memory tests](tests/support/c_wide_convert.rs) check GPU4, CWBVH and both AMD formats. The allocator supplies the output blocks and the separate CWBVH triangle stream. The eight-way conversions also use it for pending nodes, buffer growth and the final trimmed copy.

[Native packed cache loads](tests/support/c_packed_alloc.rs) request 64-byte CPU lines or 16-byte GPU blocks. CWBVH requests separate node and triangle buffers. A truncated file or a mismatched primitive count leaves the previous tree usable. An allocator refusal invalidates the handle. Rust returns only storage acquired from the allocator and ignores addresses stored in the file.

The example limits individual requests only. Other converted layouts, geometry copies, worker-local fragment vectors and auxiliary scratch can still allocate separately.

</details>

<details>
<summary>Precision, threading and builder options</summary>

The default types use f32 coordinates and u32 indices. Import `tinybvh_rust::double::{Bvh, Ray, FAR}` for f64 and u64. The builders automatically split large meshes across available native CPUs. `build_with_threads` and `build_quick_with_threads` take an explicit worker limit. Pass 1 for serial execution or 0 for automatic scheduling. Batched closest-hit and shadow queries use `intersect_batch` and `occluded_batch` with the same limits. WebAssembly stays sequential.

For the upstream `Build` selection rules, use `build_configured`, `build_indexed_configured` or `build_strided_configured`. Full sweep takes priority over H-PLOC. Otherwise f32 defaults to Bonsai on AVX or NEON hosts. Set `simd: None` for scalar construction. The shorter `Bvh::build` always uses scalar binned SAH.

For regular scalar SAH, set `BuildSettings { bins: 16, simd: None, ..Default::default() }` to reproduce a C++ build with `BVHBINS=16`. The default is eight. The same count applies to bounds, instances and scalar presplit fragments. Spatial splitting uses `hq_bins` independently. SIMD builders retain their own binning rules.

This double-precision example alternates between 13 and 14 spatial bins by depth, then runs 25 optimization iterations.

```rust
use tinybvh_rust::{double::{Bvh, Triangle}, BuildSettings};

fn spatial_tree(mesh: &[Triangle]) -> Bvh<'_> {
    Bvh::build_configured(mesh, BuildSettings {
        use_spatial_splits: true,
        binned_bvh: true,
        hq_bins: 13,
        hq_odd_even: true,
        post_optimize: Some(25),
        ..Default::default()
    })
}
```

Set `BuildSettings::costs` to `SahCosts { traversal: 0.75, intersection: 2.25 }` to model triangle tests that cost three times as much as visiting a node. Both weights default to 1. TinyBVH stores them as f32 in both precisions. The BVH2 builder uses them to choose splits, and `intersect` adds the weights as it visits nodes and tests primitives, truncating once at the end. Use `tree.costs()` to inspect the values after loading a cache.

Spatial splitting with `binned_bvh: true` selects SBVH on every host. The typed Rust builders accept at least two bins per axis. Counts above 128 use heap storage, equivalent to raising C++ `MAXHQBINS`. Set `hq_bins: 256` and `hq_odd_even: true` to [alternate 256 and 257 bins](tests/hq_context.rs). Memory use grows with the bin count and the number of active slices. The C settings setter and SBVH builder retain the upstream default limit of 128 bins at every depth. [C handles can load and query](tests/c_external_cache.rs) trees built with larger counts. To rebuild one with the default C SBVH builder, first set a supported count. Tune `min_spatial_overlap` and `spatial_skip_smallest_axis` to control which candidate splits are evaluated. With SIMD and the default Bonsai selection, spatial splitting selects Bonsai HQ for f32.

For an ARM SBVH in either precision, set `use_spatial_splits: true`, `binned_bvh: true` and `simd: Some(SimdBuilder::Neon)`. When both zero signs occur in a bin, ARM selects −0 for the minimum and +0 for the maximum. The scalar `Bvh::build_hq` keeps the last operand on ties. The [C++ comparison](tests/hq_zero.rs) includes both sign orders and an uneven three-worker build.

Use `build_with_options` to select a `BuildMethod` and enable `keep_splitting`. Midpoint, binned SAH and full sweep can split independent subtrees across native workers. H-PLOC can distribute Morton coding and [clustering](src/hploc_parallel.rs) across native workers. Clustering splits ranges of at least 8,192 primitives and preserves serial merge order on ties. With a caller-supplied scheduler, H-PLOC stays serial. For large full sweeps, two workers sort X and Y together, then sort Z. With three or more workers, all three axes sort concurrently.

Native full sweeps reuse [background workers](src/build_pool.rs) for axis sorting across builds and precisions. Call `tinybvh_rust::shutdown_builtin_pool()` between builds to release them. The next threaded sort starts fresh workers. Borrowed subtree and refit tasks use scoped threads. WebAssembly runs serially.

Use `Bvh::build_simd` for the upstream single-precision SIMD builder. Both algorithms run in safe Rust on any CPU. Select `SimdBuilder::Avx` to reproduce x86 ordering or `SimdBuilder::Neon` for ARM ordering. The default options use Bonsai. Set `bonsai` to `None` for binned SAH.

```rust
use tinybvh_rust::{Bvh, SimdBuilder, SimdBuildOptions};

let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
let mut options = SimdBuildOptions::new(SimdBuilder::Avx);
options.presplit_factor = Some(0.3);
let tree = Bvh::build_simd(&mesh, options);
assert_eq!(tree.primitive_indices(), &[0]);
```

[SIMD cache exchange](tests/simd_cache.rs) preserves the build settings for later rebuilds, including Bonsai parameters, worker policy and presplitting. Like upstream, a direct `build_simd` leaves the cached leaf-size hint at zero even when forced splits produce single-triangle leaves. `build_configured` records the bound after dispatch.

Use `build_simd_indexed` or `build_simd_strided` with the same options for shared vertices and interleaved records. A presplit tree can contain several references to the same triangle. The optional post-pass removes duplicate references within leaves and retains the original leaf offsets. Rebuild presplit trees when geometry changes.

For the single-precision x86 binned builder, use `Bvh::build_avx(mesh, threads, force)`. Use `build_avx_indexed` for shared vertices or `build_avx_strided` for interleaved positions and attributes. The builder and the packed traversal kernel are independent choices.

**Matching AVX hit ties.** Set `threads` to `1` to match serial C++ primitive order. Threaded builds with at least 50,000 input triangles can use a different order. At the root, AVX partitions more than 50,000 references in 24 slices. Each level uses two fewer slices. A ray hitting overlapping triangles at the same distance can therefore return a different primitive ID. Match the [C++ threading mode](tests/native_simd.rs) when comparing hits. The tree still uses the same slice boundaries when a subtree has only one worker left.

For binary triangle and bounds trees, [MaintenanceSlicing](src/maintenance_slicing.rs) sets the parallel threshold, nodes per task and task cap for `fit_leaves_with_slicing` and `compact_with_slicing`. For example, `tree.fit_leaves_with_slicing(4, MaintenanceSlicing::new(8192, 1200, 7).with_pending(128), 0, None)` fits leaves to four primitives using available CPUs. Pass `Some(&ctx)` to supply a scheduler. Both precisions use the same controls.

For scheduled spatial builds in either precision, pass [HqSlicing](src/hq_slicing.rs) to `Bvh::build_hq_with_context` or its indexed and strided variants. For example, `HqSlicing::new(12_000, 5_000, 9).with_preparation(7_000, 5)` sets the inclusive binning threshold, primitives per slice and slice cap, then the preparation batch size and cap. Use `&BvhContext::default()` for the built-in worker pool. The [C++ comparisons](tests/hq_context.rs) cover both custom and default limits.

If your C++ build overrides `MT_SIMD_MAX_SLICES` or `MT_SIMD_SLICE_THRESHOLD`, use [SimdSlicing](src/simd_slicing.rs) for the corresponding Rust build. For example, `SimdSlicing::new(7, 12_500).build(&mesh, settings, None)` uses native scheduling. Pass `Some(&ctx)` for caller scheduling. The same options apply to `build_indexed` and `build_strided`. Use `.with_preparation(1024, 7)` to match `MT_PREP_TASK_PRIMS=1024` and `MT_PREP_MAX_TASKS=7` for fragment preparation and the Bonsai passes. The slice budget applies to threaded SIMD builds and binned Bonsai top trees. It is independent of the worker limit and is supplied again on rebuild.

The single-precision `build_neon` and `build_bonsai` methods reproduce the ARM binned and default Bonsai algorithms in portable safe Rust. Both take a mesh, worker limit and forced-split flag. Use `build_neon_indexed` or `build_bonsai_indexed` for shared vertices. Their `_strided` counterparts take a `VertexSlice` and optional indices. All four borrow the original geometry. The ARM C++ comparisons use a 32-byte stride. Use `build_bonsai_with_options` to configure the grid, pruning and top tree. The ARM tests compare against the actual NEON kernels.

For **Bonsai HQ**, set `options.spatial_splits = true` with Bonsai enabled. It replaces the regular grid and presplitting step with adaptive partitions. Each partition compares the cost of clipping triangles against keeping them whole. The builder allows up to 50% extra references and uses the selected Bonsai pruning and top-tree settings.

Use `Bvh::build_hq` for the scalar spatial builder. A clipped triangle can occur in several leaves under its original primitive ID. Rebuild after geometry changes because refitting would lose the clipped bounds. For both precisions, `Bvh::build_hq_binned::<32, 32>(mesh, options)` uses 32 bins throughout and `::<8, 9>` alternates by depth. The default is eight bins. Set `HqOptions { leaf_prims: 4, keep_splitting: true, threads: 0 }` to stop forced splits at four primitives. Large nodes share binning work across native CPUs and combine results in input order.

Use `Bvh::build_presplit(mesh, PresplitOptions::default())` to assign triangle splits before SAH construction. The default budget is 30% of the triangle count. Priority calculations run across native workers and sums are accumulated in original order. The post-pass can leave unused slots in `primitive_indices()`. Use `primitive_count()` for the number of active references. Rebuild after changing geometry.

</details>

<details>
<summary>Vertex formats, custom geometry, instances and bounds</summary>

Use `VertexSlice::new` and `build_strided` to borrow interleaved native-endian XYZ data. Enable `set_watertight(true)` on each triangle tree for the upstream watertight test. `set_opacity_micro_maps` takes 32-bit words in primitive order. You can attach or replace maps on an existing `Bvh` or `CpuBvh`, including packed trees loaded from a cache. Pass an empty slice and resolution 0 to disable them. On exact triangle edges the upstream index can go beyond a primitive’s words. The Rust lookup honors supplied padding and treats missing storage as transparent.

Use `Instance::new` with a bottom-level tree and a row-major transform. Use `Instance::from_cpu4` and `Instance::from_cpu8` to mix packed and binary trees in the same scene. Build a top-level tree with `Bvh::build_instances` or cap native workers with `Bvh::build_instances_with_threads`. A ray visits instances that share a mask bit with it. Read `hit.inst` and `hit.prim` separately, or use `hit.packed_prim(8)` for the single-precision example’s packed format. Use invertible transforms for tracing.

`Ray::new` preserves the direction you provide. For the upstream `NORMALIZE_RAY_DIR` behavior, use `Ray::new_normalized(origin, direction, limit)` or `Ray::normalized_with_mask(origin, direction, limit, mask)` in either precision. The limit stays unchanged.

`Ray::with_mask(origin, direction, limit, mask)` keeps the low 16 bits of its mask, matching the C++ constructor. Both `Ray::new` and new instances default to `0xffff`. The public `ray.mask` and `instance.mask` fields are now `u32`. Assign them directly for visibility bits 16 through 31. Convert existing `u16` variables with `u32::from(mask)`.

**Active instance and previous hit.** In both precisions, `ray.inst_idx` names the object being tested and `ray.hit.inst` names the object that produced the closest hit so far. When updating code that constructs a `Ray` with a struct literal, add `inst_idx: 0` or use `Ray::new`. Custom callbacks that need the current placement should read `ray.inst_idx`.

```rust
use tinybvh_rust::double::Ray;

let mut ray = Ray::new([0., 0., 4.], [0., 0., -1.], 10.);
ray.hit.inst = 7;
ray.inst_idx = 42;
ray.set_hit_prim(9);
assert_eq!((ray.hit.inst, ray.hit.prim), (42, 9));
assert_eq!(ray.hit.t, 10.);
```

`set_hit_prim` records the two IDs and leaves distance and barycentrics alone. Pass unshifted IDs even when you plan to pack a hit. Standalone GPU4 and CWBVH traversal preserve the previous instance field, matching the C++ host queries. AVX2 bundles begin with a shared active ID of zero and leave the individual input IDs intact.

For the 16-byte intersection prefix used by packed f32 rays, use `hit.pack(8).to_ne_bytes()` and `PackedHit::from_ne_bytes(bytes).unpack(8)`. The record stores `t`, `u`, `v` and the combined ID in native byte order. The caller supplies the same bit count in both directions. Eight bits allow 256 instances with up to 16,777,216 primitives per instance. Excess ID bits are discarded. Keep separate IDs for the default 32-bit setting and all double-precision queries. The C++ auxiliary pointer and user data are outside this record.

For a successful single-ray hit from NEON or SSE/AVX2 BVH4, or AVX2 BVH8, use `hit.pack_simd_leaf(8)` to reproduce the native C++ record. Both encodings agree when the primitive ID fits. If it overflows, the SIMD kernel adds the full primitive ID to the shifted instance ID, so the decoded instance can change. Preserve the previous record on a miss.

The default tests compare traversal with 4, 8, 10 and 12 instance bits. To compare every packed width against C++ as in x86 CI, run

```sh
cargo test --release --test packed_hit traversal -- --include-ignored --test-threads=4
```

For instances updated elsewhere, use `Instance::from_precomputed(&blas, transform, inverse, (min, max))` before `Bvh::build_instances`. Both matrices are row-major. Supply a matching inverse and world-space bounds enclosing the transformed geometry. The builder uses those values verbatim. Call `instance.with_precomputed(transform, inverse, (min, max))` to keep an existing bottom-level tree and its visibility mask.

Use `is_tlas`, `is_blas`, `is_indexed` and `has_custom_geometry` to inspect a tree. When a ray visits a custom primitive through an instance, both callbacks receive the selected instance in `ray.inst_idx`, the ray mask and the current distance limit in `ray.hit.t`. On a hit, traversal fills in the instance ID. The callback supplies the distance, barycentrics and primitive ID.

`Bvh::build_aabb` accepts a slice of minimum and maximum coordinate pairs. The returned `BoundsBvh` owns its nodes and primitive permutation. It supports the same preorder walks, counts, depth and SAH statistics as `Bvh`. A bounds-only tree has no triangle intersections. Use `gpu_nodes()` on the single-precision version for the upstream BVH_GPU node buffer.

Use `split_leaves`, `fit_leaves`, `merge_leaves`, `compact` and `optimize` directly on a `BoundsBvh`. Split children inherit their parent's bounds. A collapsed root can retain detached nodes even after compaction, so use `node_count()` for the reachable count. Rebuild when the source boxes move.

If you already have boxes for your custom primitives, call `Bvh::build_aabb(&boxes).with_custom_geometry(&primitives)`. This reuses both allocations and skips the bounds callback. Supply one enclosing box per primitive in the original order. The tree checks the count at attachment time. Both precisions support this path.

To tune construction, pass `BuildSettings` to `build_aabb_configured`, `build_custom_configured` or `build_instances_configured`. All three follow TinyBVH’s `BuildFromBounds` path, which uses scalar binned SAH. Only `costs`, `bins`, `threads` and `keep_splitting` apply. A top-level tree uses its own traversal cost and adds the cost returned by each bottom-level tree it visits.

</details>

<details>
<summary>Tree maintenance and optimization</summary>

`is_refittable()` reports the upstream flag. Full sweep can set this flag on presplit geometry even when several leaves reference one triangle. For a refittable triangle tree, pass one replacement triangle per source face. Each leaf expands its fragments to the bounds of the complete moved triangle. A loaded indexed cache can include spare faces, so check `source_count()` on the loaded tree. Use `has_ordered_nodes()`, `is_over_aabbs()`, `is_over_indices()` and `has_opacity_micro_maps()` to inspect the layout and attached maps.

For animated meshes with unchanged triangle counts, use `refit`, `refit_indexed` or `refit_strided`. Each uses available native CPUs for large meshes. Append `_with_threads` and pass a final worker limit to control concurrency. A limit of one keeps the single reverse sweep. WebAssembly always uses this serial path.

Use `fit_leaves`, `split_leaves` and `merge_leaves` to change leaf sizes. `node_count` only counts reachable nodes. Use `collect_nodes(root)` for a preorder list or `collect_nodes_into(root, &mut buffer)` to reuse storage large enough for the subtree. Use `compact` to reorder a branching tree and remove unreachable storage. A single-leaf root keeps its storage, as in TinyBVH. Repeated fits can exhaust the fixed C++ node pool. Rust grows its storage in that case. Cache exchange tests cover fits that stay within the upstream capacity.

For large trees, `fit_leaves` and `compact` use available native CPUs. Leaf fitting groups short scans onto fewer native threads to reduce startup time. A custom scheduler still receives every C++ slice. Use `fit_leaves_with_threads(4, 1)` to fit at most four primitives per leaf on one worker. Pass the same worker limit to `compact_with_threads` to control the subsequent rewrite. Zero selects available CPUs.

To use your own scheduler, call `tree.fit_leaves_with_context(4, true, &ctx)` and `tree.compact_with_context(true, &ctx)`. Both operations use the [BvhContext](src/context.rs) parallel loop starting at 8,192 stored nodes when enough work is available. The loop must run each index exactly once before it returns. Pass `false` to force serial execution. These methods also work on bounds-only trees.

Compare `sah_cost` and `epo_cost` on the same mesh. The endpoint overlap calculation clips triangles against node bounds and is much more expensive than SAH.

Use `tree.epo_cost()` to measure endpoint overlap blended with SAH. To schedule the work yourself, pass a [BvhContext](src/context.rs) to `tree.subtree_epo_cost_with_context(0, true, &ctx)`. A nonzero root returns the raw overlap sum for that subtree. Your loop callback must visit every slice exactly once before returning. TinyBVH Rust combines the results in slice order even when workers finish out of order.

The default blend matches `W_EPO=0.71f`. To reproduce a different C++ setting, use `tree.epo_cost_with_weight(EpoWeight::F32(0.1), 0)` for `0.1f` or `EpoWeight::F64(0.1)` for `0.1`. The suffix affects rounding even on double-precision trees. The second argument limits worker count, with zero selecting available CPUs. Use `tree.epo_cost_with_weight_and_context(weight, &ctx)` for a custom scheduler. Zero total triangle area returns the SAH cost for any weight.

For reinsertion optimization, call `tree.optimize(25, 8, 0.1)` with the upstream defaults for iteration count, initial search stride and convergence threshold. `VerboseBvh::from_bvh` provides explicit child and parent links for editing. It owns a copy of the primitive order. Use `optimize_with_threads` to cap native workers, then `sort_indices` and `to_bvh` to produce a compact binary tree.

To provide your own loop, call `tree.optimize_with_context(25, 8, 0.1, true, &ctx)` on a binary or verbose tree. Pass `false` to force serial execution. Each round schedules the search, winner checks, cycle checks, moves and bounds updates. Node and leaf counts independently determine how many tasks run. The first split occurs at 16,384 entries. The optimizer combines partial costs in slice order.

For a retained CPU4 or CPU8 tree, use `refit_with_context(&mesh, &ctx)` or `optimize_with_context(25, 8, &ctx)`. Both rebuild the wide layout and packed blocks. A custom loop uses the upstream stack limit for parallel collapse. If you need a recoverable error for very deep inputs, use the C protocol handles. They return `Code::Fatal` and require a fresh handle after this error.

With the native worker path, workers search for moves and check the destination paths. The optimizer resolves competing claims and removes cycles in a fixed order. During full refits, workers apply independent moves inside their own node ranges before updating bounds. Moves spanning ranges run first on the calling thread. Sparse follow-up passes update only affected paths. The [parallel optimizer test](tests/parallel_optimize.rs) compares the resulting links, bounds and primitive order with C++ in both precisions. [Verus checks](verification/move_claims.rs) that distinct winners cannot own the same node once the claims are fixed.

</details>

<details>
<summary>Wide trees and packed CPU layouts</summary>

**Converting indexed trees**

For edits, use `VerboseBvh::from_bvh_with_costs(&tree, tree.costs())` followed by `verbose.to_bvh()` to keep face indices, saved build settings and the original traversal costs. The simpler `VerboseBvh::from_bvh(&tree)` starts with the upstream default costs.

Use `Bvh::from_verbose(&verbose)` only when you want the behavior of a fresh C++ destination. It starts with default costs and build settings and reads consecutive triples of vertices, even when the source used face indices. This can change the winding or put triangles outside the copied bounds. Conversion fails if any live primitive lacks a complete vertex triple. Unused faces at the end of a presplit cache need no extra vertices. Use `Bvh::from_verbose_with_costs` to set the destination costs explicitly.

After editing a `VerboseBvh`, use `refit_with_threads(&mesh, limit)` to update non-indexed triangle bounds. Zero selects available CPUs. Use `refit_subtree(root, true)` to keep leaf bounds intact and recompute only the interior bounds below the selected root, including the root itself. Indexed and spatial trees require this mode.

TinyBVH 1.9.2’s `check_fit(root, skip_leaves)` walks the selected subtree and discards the computed bounds. It reports no mismatches. Use `refit_subtree` to update the stored boxes.

Use `Mbvh::<4>::from_bvh(&tree, 0)` or `Mbvh::<8>::from_bvh(&tree, 4)` to collapse a binary tree. The second argument limits leaf merging. Zero disables merging. After updating the original geometry, call `wide.refit(&tree)` with the same primitive order. Large meshes use available native workers to update leaves and independent groups of parents. Use `wide.refit_with_threads(&tree, limit)` to cap refit workers and `Mbvh::with_threads` to cap conversion workers. In both precisions, 1 selects serial execution and 0 uses available CPUs. Large trees can calculate collapse costs and write each wide level on multiple native workers. Child numbering stays in breadth-first order.

If you already have a slot distribution, [`WideDecode`](src/wide_decode.rs) lets you decode one level at a time into your own buffers. Call `decode_count`, replace the counts with exclusive offsets starting at the next level, then call `decode_write`. For a single node, `decode_walk` lists its children in slot order and `decode_emit` writes their links and leaf records. The [bunny test](tests/decode_bunny.rs) shows the full loop for four and eight slots.

Use `wide.block_layout_with_threads(node_blocks, leaf_blocks, threads)` to compute packed offsets. Zero selects available CPUs and one forces serial execution. Native builds parallelize independent subtrees from 16,384 nodes, with at least 8,192 nodes per worker. Narrow trees fall back to serial layout.

Use `wide.block_layout_parallel(tasks, node_blocks, leaf_blocks, blocks, base, order)` when you supply the output buffers and want to handle fallback yourself. A zero return means the tree was too narrow for the requested split. All three buffers stay unchanged.

`Mbvh::for_cpu_layout_configured(&mut tree, options)` splits oversized leaves and sets the merge limit to four. It keeps your costs and quad pricing setting. For per-node probabilities, call `tree.split_leaves(4)` before computing weights so they match the resulting node order. The packed CPU wrappers always price groups of four.

To price a conversion independently of the binary build, pass `WideOptions` to `Mbvh::from_bvh_configured`. Set `costs` for traversal and intersection, `probabilities` for per-node weights and `quads` to charge for complete groups of four triangles. The reported SAH uses the actual triangle count.

Use `DynamicMbvh` to retain the binary source for optimization. You can build it from triangle soup, indexed faces, strided vertices, or an embedded binary cache. Both widths support single and double precision. Set `use_spatial_splits` to select BuildHQ.

```rust
use tinybvh_rust::{double::DynamicMbvh, BuildSettings};

let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
let moved = mesh.map(|tri| tri.map(|[x, y, z]| [x, y, z + 1.]));
let mut tree = DynamicMbvh::<4>::build(&mesh, BuildSettings::default());
tree.refit(&moved);
assert_eq!(tree.wide().nodes()[0].min[2], 1.);
```

`tree.optimize(25, 8)` optimizes the retained binary source and repeats the wide collapse. As in C++, `tree.refit` updates only the wide bounds. Optimize before moving vertices, or refit the wide tree again after optimization.

[`WideNode<4>` and `WideNode<8>`](src/wide.rs) follow TinyBVH’s field order and record sizes. When constructing either with a struct literal, include `reserved: [0; 3]`. Only the first `child_count` child indices are active.

Use [`MbvhSlot`](src/wide_slot.rs) to transfer or borrow a hierarchy. `reference_from` shares the wide nodes and binary source. `drop_reference` resets the receiver. `release_ownership` transfers both levels and leaves the original slot empty with its settings intact.

```rust
use tinybvh_rust::{double::{Bvh, MbvhSlot}, BuildSettings};

let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
let source = Bvh::build(&mesh);
let mut slot = MbvhSlot::<4>::from_bvh(&source, Default::default());
let transferred = slot.release_ownership().unwrap();
assert!(slot.wide().is_none());
assert!(std::ptr::eq(transferred.binary().unwrap(), &source));

slot.rebuild(&mesh, BuildSettings::default());
assert!(slot.owns_binary());
```

For an unordered source, `MbvhSlot::convert_from(&mut source, options)` compacts it in place before borrowing it. Inspect `wide_state()` and `binary_state()` even after a transfer. The [ownership tests](tests/mbvh_ownership.rs) show how opacity maps and costs behave when the two levels have different settings.

Both `CpuBvh` widths accept `build_configured`, `build_indexed_configured` and `build_strided_configured`. They apply the same costs to the binary build and wide conversion. To repack an existing tree with different costs, call `CpuBvh::from_bvh_with_costs`.

Use `CpuBvh::<4>::build(mesh, 0)` or `CpuBvh::<8>::build_hq(mesh, 0)` for packed CPU traversal. Both layouts own their triangle data, support native worker batches and expose 64-byte cache lines. BVH4 accepts bundles of 8 through 256 rays in multiples of eight. Use `tree.set_kernel(CpuKernel::native())` for runtime CPU detection. Select the upstream traversal behavior with `tree.set_kernel(CpuKernel::Avx2)`. You can change this on a loaded tree without changing its cache bytes.

Enable the `diagnostics` feature and use `intersect_debug`, `intersect_octant_debug` or `intersect_batch_debug` to get the counts returned by C++ builds with `_DEBUG`. SIMD BVH4 counts outer traversal passes, starting at one even on a root miss. Scalar traversal and SIMD BVH8 count interior nodes. Ordinary single-ray SIMD queries still return zero for traversal cost.

For instance trees, `Bvh::intersect_debug` includes the cost of traversing each child tree. Use `intersect_bundle_debug` on BVH4 or instance trees for multiples of eight rays from 8 through 256. The single-precision `Bvh::intersect_bundle_avx2_debug` counts coherent packets together and includes individual ray costs when a packet falls back to single-ray traversal.

For packed trees, `subtree_sah_cost(i)` takes the breadth-first MBVH node index. Only the root is normalized. The first non-root query builds an index using four bytes per non-root node. Native packed files omit leaf counts, so on reload repeated trailing IDs are treated as padding.

#### Emitting individual CPU nodes

`CpuBvh::emit_node` writes one interior and its immediate leaf blocks. Leaf IDs do nothing. Once you know the offsets, you can emit nodes in any order. This double-precision example emits them in reverse and checks the result against a complete conversion.

```rust
use tinybvh_rust::double::{Bvh, CacheLine, CpuBvh, Mbvh};

fn main() {
    let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]; 13];
    let mut tree = Bvh::build(&mesh);
    let wide = Mbvh::<8>::for_cpu_layout(&mut tree, 1);
    let layout = wide.block_layout(
        CpuBvh::<8>::NODE_LINES as u32,
        CpuBvh::<8>::LEAF_LINES as u32,
    );
    let null = layout.blocks[0];
    let mut lines = vec![CacheLine([0; 64]); null as usize + CpuBvh::<8>::LEAF_LINES];

    for &id in layout.order.iter().rev() {
        CpuBvh::<8>::emit_node(&mut lines, &tree, wide.nodes(), &layout.base, null, id);
    }
    assert_eq!(lines, CpuBvh::<8>::from_bvh(&mut tree, 1).lines());
}
```

BVH8 needs a zeroed null leaf after the last subtree. BVH4 ignores the null address. Use zeroed storage for reproducible padding since direct emission preserves the unused bytes of single-precision leaves.

#### Updating moving meshes

`Tri4Leaf` exposes one packed CPU leaf in both precisions. Call `set_data(v0, edge1, edge2, primitive_id, slot)` with a slot from zero through three. `intersect(slot, &ray, t_max, None)` tests just that triangle in the open interval `(0, t_max)`. Pass `Some((&words, resolution))` for opacity micro maps. The explicit limit replaces the ray’s stored limit for this query.

#### Editing packed CPU trees

Use `DynamicCpuBvh` to retain the binary and wide hierarchies for edits. The same API is available in `tinybvh_rust::double`. Refitting preserves primitive order and recomputes the wide layout. Rebuild spatially split trees when vertices move.

```rust
use tinybvh_rust::{BuildSettings, DynamicCpuBvh, Ray, FAR};

let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
let moved = mesh.map(|tri| tri.map(|[x, y, z]| [x, y, z + 1.]));
let mut tree = DynamicCpuBvh::<4>::build(&mesh, BuildSettings::default());
tree.refit(&moved);

let mut ray = Ray::new([0.25, 0.25, 3.], [0., 0., -1.], FAR);
tree.packed().intersect(&mut ray);
assert_eq!(ray.hit.t, 2.);
```

Use `refit_indexed` or `refit_strided` for shared or interleaved vertices. Call `tree.optimize(4, 8)` for four reinsertion iterations. Once edits are complete, `tree.into_packed()` releases both source hierarchies. Reloading a packed cache restores traversal data only.

| `BuildSettings` field | Default | Effect |
| --- | --- | --- |
| `discard_intermediates` | `false` | Set to `true` to release the binary and wide trees during an owned CPU build. Check `tree.intermediates()` before editing. Refit and optimization require a retained source. |
| `minimize_mem_use` | `true` | Count the exact wide nodes for a fresh compact conversion. Set to `false` to skip counting and reserve the binary node count plus two. |

For a caller-owned `DynamicMbvh`, use `CpuBvh::from_mbvh(&mut source, settings)` to update the source in place. For ongoing edits, pass the source by value to `DynamicCpuBvh::from_mbvh(source, settings)` and recover it with `into_parts()`. Both paths preserve the external tree even when discard is enabled. The destination sets the wide traversal and intersection costs. The original binary costs still govern optimization.

`Mbvh::allocated_nodes()` includes spare slots retained across edits. For explicit control, `Mbvh::from_bvh_with_pool` accepts the compact and memory-minimization flags separately. Noncompact conversion uses the retained binary pool. For verbose trees, use `Bvh::from_verbose_with_pool(&verbose, costs, compact)` to choose between the source’s used and allocated slots.

For cache compatibility, `is_rebuildable()` reflects how the tree was built. A packed CPU tree converted from an external binary tree reports false even after reload. Rust owns the packed blocks in either case. Use `may_have_holes()` to inspect the upstream flag after merging or compacting a verbose tree.

#### Traversal kernels

For BVH4 and BVH8, use `intersect` and `is_occluded` to select the ray octant automatically. If the signs are known at compile time, call `intersect_octant::<true, false, true>(&mut ray)` or `is_occluded_octant::<true, false, true>(&ray)` for the positive X, negative Y, positive Z octant. Each flag means `ray.reciprocal()[axis] >= 0.0`. A direction of negative zero has a negative reciprocal. Incorrect flags can skip hits. With a negative ray limit, scalar BVH4 and BVH8 still count the root visit and preserve the incoming hit.

| Kernel | BVH4 f32 | BVH4 f64 | BVH8 f32 | BVH8 f64 |
| --- | --- | --- | --- | --- |
| `Scalar` (default) | Scalar | Scalar | Scalar | Scalar |
| `Neon` | NEON | NEON | Scalar | Scalar |
| `Sse42` | SSE4.2 | Scalar | Scalar | Scalar |
| `Avx2` | AVX2 + FMA | AVX2 + FMA | AVX2 + FMA | Scalar |

The kernels reproduce operand order, distance comparisons and tie breaking in portable Rust. They do not require those instructions on the host. As in upstream release builds, specialized single-ray kernels report zero traversal cost. `set_arm_kernel(true)` selects `Neon`.

The default `intersect_bundle` and `is_occluded_bundle` methods take 64 rays. For other multiples of eight from 8 to 256, pass arrays to `intersect_bundle_sized` and `is_occluded_bundle_sized`. The compiler infers the size from the arrays. These methods work on BVH4 and on top-level trees in both precisions. The single-precision TLAS also supports `intersect_bundle_avx2_sized` and `is_occluded_bundle_avx2_sized`.

With `CpuKernel::Avx2`, single-precision BVH4's `intersect_bundle` and `is_occluded_bundle` group eight-ray packets by direction. Packets that span octants and trees with opacity maps use individual queries. For a top-level tree, call `intersect_bundle_avx2` or `is_occluded_bundle_avx2` and select the same kernel on the packed instance trees. The first ray supplies the visibility mask for all 64 rays. Bundle calls return the upstream traversal cost, including individual fallback queries.

</details>

<details>
<summary>GPU layouts and host traversal</summary>

**Single-leaf GPU uploads.** Use `GpuBvh::vertices()` or `DynamicGpuBvh::packed().vertices()` to upload the current mesh. The low-level `SingleHandle::buffer(Buffer::Triangles)` mirrors a C++ early return when the binary root is a leaf. That view can be absent on the first build or still contain vertices from a previous build. Rust host ray queries always use the current geometry.

For `DynamicGpuBvh`, call `packed()` to access the GPU layout. Use `nodes().len()` for the number of GPU records to upload. `allocated_nodes()` includes spare slots. Direct conversions reserve space based on used binary nodes. To reserve for the full binary pool, pass `false` as the last argument to `GpuBvh::from_bvh_with_pool(&tree, costs, compact)`, `DynamicGpuBvh::from_bvh_with_pool(tree, threads, costs, compact)` or `GpuInstanceBvh::from_bvh_with_pool(tree, threads, compact)`. Instance builds reserve the full pool. Bounding box builds start compact. Optimization can grow either pool.

`GpuBvh::from_bvh` exports 64-byte nodes and ordered triangle data. Leaf references have a seven-bit count and a 24-bit offset. Keep both within range before conversion. The Rust converter populates vertices even for a single root leaf, where upstream returns early.

`GpuBvh::build_configured`, `build_indexed_configured` and `build_strided_configured` apply the same `BuildSettings` costs to construction and host ray queries. To reuse an existing BVH2 with different traversal costs, use `GpuBvh::from_bvh_with_costs`. The conversion leaves the node and vertex bytes unchanged.

`Gpu4Bvh`, `CwBvh`, `Amd4Bvh` and `Amd8Bvh` accept the same three configured build methods. Each layout applies its own leaf limits and saves the costs in its cache header. Configured CWBVH builds default to edge triangles and scalar slot ordering. To choose the output independently of the builder, use `CwFormat { precomputed: true, avx2_order: true }.build(&mesh, settings)`. The same format supports `build_indexed` and `build_strided`. GPU4 host traversal charges the selected costs for each node visit and triangle test.

To pack an existing eight-way tree, use `CwFormat::default().from_wide(&tree, &wide, threads)`. Split the binary leaves at three primitives before creating `wide`. Keep the binary tree and its primitive permutation paired with that exact wide tree.

Use `cache_header()`, `is_refittable()`, `is_rebuildable()`, `may_have_holes()`, `has_ordered_nodes()`, `is_over_aabbs()`, `is_over_indices()` and `has_opacity_micro_maps()` to inspect layout metadata. A borrowed binary source may stay unordered after its wide copy becomes ordered. The source refit flag alone does not supply the intermediate nodes needed for a refit.

`DobbBvh` applies opacity maps to both closest-hit and shadow queries. Attach them with `set_opacity_micro_maps(&words, resolution)` in primitive order or use resolution zero to clear them. A standalone `Mbvh` copies the supplied map words so it can outlive the input. A DOBB converted from that wide tree shares its snapshot. Changing the original binary tree’s maps has no effect on either result.

Each editable CPU layout has its own map setting. Setting maps on the packed tree leaves its wide and binary sources unchanged. Refit and optimization inherit the source maps when the destination has none. If both have maps, use the same starting word and resolution. [The reconversion tests](tests/map_conflict.rs) cover the conflict checks.

GPU upload layouts keep map metadata. Their packed blocks and cache files omit the words, so a fresh load clears the flag. In-place reload keeps the destination’s resolution. Voxel traversal always checks nonzero voxel values, even with the inherited opacity flag enabled.

To keep optimizing after packing, choose `DynamicGpuBvh`, `DynamicGpu4Bvh`, `DynamicAmd4Bvh`, `DynamicAmd8Bvh` or `DynamicCwBvh`. Start with `build(&mesh, settings)`, `build_indexed` or `build_strided`. Pass a final `CwFormat` argument for compressed trees. Call `optimize(iterations, mu)` to update the hierarchy and its packed buffers. Use `packed()` to borrow the result or `into_packed()` to release the intermediate trees. Packed cache files omit those trees.

Compare `sah_cost()` before and after optimization. For `subtree_sah_cost(index)`, use a node index from `binary()` for `DynamicGpuBvh` or from `wide()` for the other four layouts. Wide costs use bounds before quantization.

For bounding boxes, `GpuBvh::build_aabb(&boxes)` and `build_aabb_configured` return a `GpuBoundsBvh`. It keeps a binary tree for optimization and exposes compact nodes and a primitive permutation. Supply your own primitive intersections. Each GPU leaf can encode at most 127 IDs. Check the binary tree’s leaf sizes before using the packed data, especially with coincident boxes.

`CwBvh::slot_permutation` returns the eight four-bit source lane indices and the 48 quantized bounds bytes for a wide node. Empty slots use lane 15. The last argument selects AVX2 ordering, including its tie rules.

For single-precision instances, `GpuBvh::build_instances(&instances)` returns a `GpuInstanceBvh`. Convert an existing top-level tree with `GpuInstanceBvh::from_bvh(tree, threads)`. After `optimize(iterations, mu)`, upload both `nodes()` and `primitive_indices()` again. Leaf offsets address that permutation. The shader also needs the instance records and bottom-level buffers. Use `binary()` for host ray queries.

Each packed leaf stores at most 127 instance IDs and a 24-bit offset. For coincident instances, use `build_instances_configured` with `keep_splitting` enabled. If you only need a one-time export from an existing binary tree, pair `tree.gpu_instance_nodes()` with `tree.primitive_indices()`.

`Gpu4Bvh::from_bvh` converts the single-precision tree to the uncompressed BVH4_GPU format. `blocks()` returns four 32-bit words per block, including the byte-quantized bounds, child references and triangle data. The CPU emulation follows the upstream child sorting network. Leaf sizes must fit 15 bits and relative offsets must fit 16 bits.

To control spare storage during conversion, use `Gpu4Bvh::from_wide_with_pool`, `Amd8Bvh::from_wide_with_pool` or `CwFormat::from_wide_with_pool`. The final argument matches TinyBVH’s `compact` flag. Passing `false` sizes GPU4 from all reserved wide nodes or keeps spare blocks in the eight-way layouts. The existing `from_wide` methods use `true`. Compare `allocated_blocks()` with the length of the upload slice to see how many 16-byte blocks are reserved. Only used blocks go into the payload, and a native cache reload drops spare capacity.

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
let cpu = tinybvh_rust::CpuBvh::<4>::load(&bytes).unwrap();
let (wide, source) = tinybvh_rust::Mbvh::<8>::load(&bytes).unwrap();
```

The tree borrows embedded geometry from the byte slice. To omit geometry, pass `false` and supply the original mesh to `load_with_mesh`, `load_indexed` or `load_strided`. Preserve triangle order and bounds. Reapply runtime options such as opacity maps after loading.

When you supply matching geometry, a binary cache only needs the header, object, nodes and primitive IDs. The loader skips any saved vertices and faces. [The file and memory comparisons](tests/c_external_cache.rs) check the same behavior for both precisions. Without external geometry, the loader requires complete embedded records.

When reloading a binary tree, a mismatched primitive count leaves the previous tree intact. If the count matches but the file and caller disagree on whether the mesh is indexed, TinyBVH clears the tree before reading any nodes. Without external geometry, a missing or zero vertex count clears the tree. This includes a file that ends inside the nodes or primitive IDs after a complete object header. Rust skips allocation requests for the missing records. Load a complete cache or rebuild the tree before querying that handle again.

Save a BVH2 tree once with embedded geometry and load it directly into CPU4, CPU8, MBVH4 or MBVH8 in either precision. The MBVH loader returns the source tree alongside the wide nodes because the leaves refer to its primitive order. Packed CPU trees own their data and can outlive the input bytes.

Single-precision caches can also load into `GpuBvh`, `Gpu4Bvh`, `CwBvh`, `Amd4Bvh` and `Amd8Bvh`. Use `CwFormat::load` to select AVX2 ordering or precomputed triangles during conversion. Packed layouts read their own native files directly. Conversion retains the source build flags and uses the destination’s default traversal and intersection costs. The two GPU layouts with fixed leaf fields reject oversized references during loading. Rebuild older AMD caches before device upload if `has_aligned_nodes()` returns false.

#### Scheduling triangle builds

Use `build_binned_with_context` or `build_full_sweep_with_context` to control job submission in either precision. Both builders use serial execution below 50,000 triangles or when either the spawn or barrier hook is missing. Full sweep also calls the parallel loop twice for the three axes, once to sort and once to gather bounds.

```rust
use tinybvh_rust::{Bvh, BvhContext, SahCosts};

let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
let ctx = BvhContext::default();
let tree = Bvh::build_binned_with_context(&mesh, false, SahCosts::default(), 8, true, &ctx);
assert_eq!(tree.primitive_count(), 1);
```

For settings such as presplitting, pass `BuildSettings` and a context to one of these methods. The scalar binned and full-sweep builders check the 50,000 threshold **after** presplitting. A smaller mesh can therefore launch jobs. Setting `threads` to 1 disables job submission. Otherwise the scheduler controls concurrency.

| Input | Method |
| --- | --- |
| Triangle array | `build_scalar_with_context` |
| Shared vertices and faces | `build_scalar_indexed_with_context` |
| Interleaved vertices with optional faces | `build_scalar_strided_with_context` |
| Bounding boxes | `build_aabb_with_context` |
| Custom geometry | `build_custom_with_context` |
| Borrowed or owned placements | `build_instances_with_context` or `build_owned_instances_with_context` |

The scalar methods disable SIMD. Post-optimization uses your loop hook. For spatial splits, set `use_spatial_splits: true`. Scheduled spatial jobs share a copy of the triangle positions. Boxes, custom geometry and placements always use binned SAH and ignore triangle-only flags.

For binned SIMD on a triangle array, call `Bvh::build_configured_with_context(&mesh, settings, &ctx)` with `binned_bvh: true` and `simd: SimdBuilder::native()`. Use single precision and check that a native builder is available. See the [comparison with C++](tests/simd_context.rs).

For [Bonsai or Bonsai HQ](tests/bonsai_context.rs), clear `binned_bvh`. The scheduler handles grid or spatial partitioning, mini trees, pruning and top-tree construction. For example, this selects Bonsai HQ on supported CPUs.

```rust
use tinybvh_rust::{BuildSettings, Bvh, BvhContext, SimdBuilder};

let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
if let Some(builder) = SimdBuilder::native() {
    let settings = BuildSettings {
        simd: Some(builder),
        binned_bvh: false,
        use_spatial_splits: true,
        ..BuildSettings::default()
    };
    let tree = Bvh::build_configured_with_context(&mesh, settings, &BvhContext::default());
    assert_eq!(tree.primitive_indices(), &[0]);
}
```

Threading starts at 50,000 input triangles. A single build can reach several barriers. For example, Bonsai HQ waits for all partition jobs before packing the cells. The next stage can submit more jobs.

For an external scheduler, supply static callbacks because owned jobs can submit further jobs. The root barrier must wait for every descendant. The [scheduler test](tests/support/c_wide_convert.rs) runs nested jobs on separate threads and checks packed output against C++ in all seven CPU and GPU handle layouts. The mesh itself stays borrowed on the host. Concurrent jobs can assign sibling pairs in different orders. Call `compact_with_threads(1)` on each tree before comparing physical layouts across different execution schedules.

#### Rebuilding a hierarchy

Use `BvhSlot` for repeated builds over changing meshes. A smaller build can reuse the previous node and index buffers. `allocated_nodes()` reports TinyBVH’s logical capacity, while `nodes().len()` reports the slots in use.

**New in 0.2.0.** For spatial splits, `slot.set_leaf_quads(true)` prices each candidate leaf in groups of four primitives. For example, a five-triangle leaf costs eight intersection tests. The tree still stores the actual triangle references. This setting survives rebuilds and ownership transfers. Loading a binary cache restores its stored setting. Use `tree.leaf_quads()` to inspect it.

```rust
use tinybvh_rust::{double::BvhSlot, BuildSettings};

let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]; 17];
let mut slot = BvhSlot::default();
let settings = BuildSettings::default();
slot.rebuild(&mesh, settings);
slot.rebuild_quick(&mesh[..1], settings);

let tree = slot.tree().unwrap();
assert_eq!(tree.allocated_nodes(), 34);
assert_eq!(tree.nodes().len(), 2);
```

For indexed or interleaved meshes, use `rebuild_indexed` or `rebuild_strided`. An owned `MbvhSlot` also retains its binary pool. **Build history can affect the resulting tree.** Bonsai HQ uses spare slots for clipping. To reproduce a fresh C++ build, start with a fresh receiver. To reproduce a rebuild, use the same sequence of inputs and settings.

#### Reloading a cache

The typed loaders also read the older Conference and Sponza files in the upstream test data. They translate the earlier field offsets and restore the original SAH costs. The C protocol handles expect the current layout.

**Opacity maps stay with the caller.** A cache records the map resolution. Reattach the map words after a fresh load to get the same visibility results. Loading into an existing receiver keeps its current maps and resolution. The binary header also records whether the tree used embedded geometry when you saved it. The `include_geometry` argument controls whether the new file contains the vertices and indices.

[Direct scalar builders](tests/support/cache_options.rs) save the worker policy, full-sweep and H-PLOC flags, and forced-split settings. Like C++, `build_hq` enables spatial splitting only for the build call. `build_hq_binned` saves the base bin count, odd-depth increment and leaf limit. The native format can encode fixed counts and one extra bin on odd levels. A custom pair such as `<8, 12>` reloads with the base count of 8 for both levels. The tree itself retains its original topology.

The binary cache preserves TinyBVH’s `threadedBuild` flag. It records builder state and can differ from the actual worker count. For example, a midpoint rebuild or a one-triangle full sweep keeps the receiver’s previous flag even if you change the worker limit.

For the current number of primitive references, use `tree.primitive_indices().len()`. The cache’s `nextFrag` counter can retain a previous spatial build’s value after a rebuild. Rust preserves it for cache compatibility and ignores it when allocating storage.

For repeated BVH2 loads, use `BvhSlot`. It preserves opacity maps and the watertight setting. The C++ loader checks the file layout and the external triangle count before releasing the old tree. Later errors can leave the slot empty. A loaded cache preserves its recorded capacity for saving. Conversions limit spare allocations to validated data, and the next rebuild starts a new construction pool.

| Reload result | What `slot.tree()` returns |
| --- | --- |
| Valid cache and matching geometry | The replacement tree |
| Wrong layout, precision or external triangle count | The previous tree, if any |
| Indexed geometry supplied for a non-indexed file or vice versa | `None` |
| TLAS file or missing requested embedded geometry | `None` |

```rust
use tinybvh_rust::{Bvh, BvhSlot};
let mesh = [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]];
let mut bytes = Vec::new();
let tree = Bvh::build(&mesh);
tree.save(&mut bytes, false).unwrap();
let mut slot = BvhSlot::from(tree);
slot.reload_with_mesh(&bytes, &mesh).unwrap();
let owned = slot.release_ownership().unwrap();
assert!(slot.tree().is_none());
assert_eq!(owned.primitive_indices(), &[0]);
```

Borrow a loaded tree through `slot.tree()`. To transfer its buffers without copying them, call `release_ownership()`. The empty slot keeps its flags, costs, opacity maps and watertight setting for reuse.

Call `slot.free_geometry()` to detach embedded vertices and faces. The slot retains the nodes and primitive order in `slot.detached_bounds()` for inspection and SAH calculations. `slot.tree()` returns `None` until you reload geometry. Caller-supplied vertices and faces stay attached. The original cache bytes remain yours.

Use `reload` for embedded geometry, `reload_indexed` for indexed triangles or `reload_strided` for interleaved records.

For presplit meshes, prefer `save(&mut bytes, true)` and `reload`. A cache without geometry records the fragment count, which can exceed the original face count. In that case `reload_indexed` needs a face slice padded to the saved count with valid records. A binary handle built with `build_strided` can preserve those extra records in an embedded cache. If the buffer is short or the spare indices are invalid, Rust embeds only the original faces.

Turning off presplitting for the next build leaves existing fragments intact. On reload, repeated IDs in reachable leaves and an unused final face can identify a padded indexed mesh. The loader rejects gaps between live IDs. The cache format cannot always distinguish spare trailing faces from damage that produces the same ID pattern.

To convert a BVH2 cache with your own scheduler, use `CpuBvh::<4>::load_with_context(&bytes, &ctx)?`. The same method works for CPU8, MBVH4/8, GPU4, CWBVH and both AMD layouts. The cache’s saved threading flag controls whether the supplied parallel loop can run. Loading an already packed file skips conversion. The C-compatible handles use the scheduler copied at creation.

If a scheduled collapse runs out of stack space, the typed loader returns `InvalidData`. The C-compatible handle reports `Code::Fatal` and becomes unusable. See the [cache comparisons](tests/support/c_load_schedule.rs) for both paths.

To replace an existing packed tree, call `tree.reload(&bytes, expected_triangles)?`. This accepts the tree’s own native format and checks the expected count before replacement. Use `load` for BVH2 conversion. Failed reloads leave the tree unchanged.

- CPU4 and CPU8 preserve the traversal kernel and borrowed opacity maps. A larger replacement requires maps with space for every new triangle. Map entries still correspond to primitive IDs.
- GPU4, CWBVH, BOX32 and GFX12 preserve the opacity flag. The caller manages the actual maps. CWBVH keeps the selected traversal kernel and reads the triangle encoding from the replacement.

These are native TinyBVH 1.9.2 caches for the default threaded 64-bit build. C++ writes process addresses and padding into its object header. Rust uses stable placeholders. Configured builds retain the selected build settings across save and reload. The short-form builders write normalized settings. Tests compare deterministic fields and payload bytes in both directions. Whole files can differ. Binary caches retain detached children after leaf fitting. Loading validates their ranges and clears the saved leaf-size hint so subsequent splits check the actual tree. Rebuild when changing ABI or build flags. Instance trees and callback geometry are outside this format.

</details>

## Validation

```sh
git clone --recurse-submodules --shallow-submodules https://github.com/larsbrubaker/tinybvh-rust
cd tinybvh-rust
cargo test --all-features
cargo test --release --all-features
bash verification/check.sh --install-toolchain
```

The integration test compiles the pinned TinyBVH 1.9.2 headers with C++17 and uses C++20 for the DOBB example’s `std::popcount`. Set `CXX` to select a compiler. Identical input bytes drive both implementations. Tests compare each initialized node field, the primitive permutation, reciprocal directions, traversal costs, occlusion and hit fields bit for bit. They exclude the reserved slot, padding and pointers. Passing this corpus establishes agreement on those cases only.

### Formal checks

Verus checks [both hit-ID setters](src/hit_ids.rs) for every input and previous hit. For single-precision packed hits, it proves agreement with C++ for all instance widths from 1 through 31 bits.

Verus checks the [ray validation code](src/c_api/ray_bits.rs) for every 32-bit and 64-bit encoding of the validation sum. The [C++ comparison](tests/support/c_invalid_ray.rs) checks the floating-point additions, exact error messages and whether a later query can still use the tree.

Verus proves that the scalar midpoint, binned SAH and forced partition loops terminate, stay in bounds and preserve every primitive ID, including repeated IDs. The proof assumes valid callbacks on the original IDs. The [scalar traversal proof](verification/verify.rs) also checks stack order, bounds and spill storage. With valid subtree sizes and child choices, each descent or return to a deferred sibling reduces remaining work. Complete builder correctness, floating-point geometry and the full traversal loop remain open.

<details>
<summary>Additional properties checked by Verus</summary>

The proof script checks a pinned Verus download against SHA-256. It verifies production split arithmetic and size decrease, the worker budget split and sibling index remapping under their stated preconditions. The [publication proof](verification/scheduled_publish.rs) checks that two jobs writing disjoint, in-bounds ID ranges under the output lock can finish in either order without changing the result. For spatial splits it checks the bin count at both depth parities and proves that axis pruning preserves at least one eligible axis when any are available.

For SIMD construction, [Verus](src/plane_sides.rs) checks that the converted bin index stays in range and that omitting the upper clamp during partitioning preserves the side of every split. The [C++ comparison](tests/simd_reference.cpp) exercises all seven bin boundaries along each axis, with and without forced splits.

For the ARM builder, Verus checks that the [64-word scan](src/zero_block.rs) detects negative zero in any lane. [Runtime tests](src/neon_zero.rs) cover unaligned starts and partial blocks. The scan selects the bounds comparison that preserves the upstream sign on zero ties.

The [fragment test](tests/fragment.rs) compares both precision layouts and the exact bounds after 2,916 point extensions. Given three vertex classifications, [Verus](src/hq_tasks.rs) proves that a triangle has zero or two edges crossing the split plane. For spatial clipping, it checks the closing edge of each polygon and bounds the number of output vertices under the stated plane assumptions. [Direct comparisons](src/hq_clip_test.rs) check C++ bin counts and floating-point bounds bit for bit across both precisions, including signed zeros and vertices exactly on a plane. The [centroid proofs](verification/verify.rs) check the integer sort key for every f32 and f64 bit pattern after the coordinate sum.

The [cache record proofs](verification/cache_records.rs) check that consecutive sections consume exactly their declared bytes, preserve the remaining data and reject overflow or truncation before indexing. The [face coverage proof](src/reload_policy.rs) checks that all referenced IDs form a contiguous prefix. Only padded inputs may leave a suffix unused.

For binary cache reloads, Verus checks which validated header combinations keep the old tree, clear it or proceed to decoding. The [vertex addressing proofs](verification/reload_triples.rs) check all three offsets for each accepted primitive. For converted indexed trees with enough consecutive vertices, adding spare records leaves the declared primitive count unchanged. The [wide ownership proofs](verification/wide_maps.rs) check the exact opacity resolutions retained through release and rebuilding. For wide conversion it proves that successful prefix sums assign consecutive child ranges, including empty ranges for leaves. These checks cover the decision and offset calculations. File parsing, thread execution and floating-point results are tested separately.

Verus checks [packet selection and retirement](verification/bundle_packets.rs) for all 32 supported bundle sizes, [emission ranges](verification/emission.rs) for CPU nodes with up to eight leaf children, and [bin addressing](verification/regular_bins.rs) for representable centroid positions and scratch sizes. C++ comparisons check the floating-point values.

For [balanced leaf splits](verification/split_groups.rs), Verus checks that each child is smaller than the parent, their ranges cover the original span and their group counts differ by at most one. The left range ends on a whole group. The comparison assumes the C++ ceiling calculation does not overflow.

For [MBVH refit](verification/wide_refit.rs), Verus checks that reading consecutive siblings in order gives the same nodes as following each child ID. It also checks that skipping leaves preserves the child boundary and that translating global child IDs into a worker’s slice preserves their order. The proof assumes the decoder emits consecutive IDs within a valid range and advances its output cursor monotonically. [Decode tests](tests/wide_decode.rs) check these assumptions in both precisions.

For verbose refit, Verus checks that worker-local and global parent indices address the same node. Given one report per child, only the second report triggers a merge.

Verus checks that the serial and parallel block layout passes compute identical child offsets and totals given the same ordered child spans and a representable 32-bit total. It also checks that every coordinate and primitive ID of a four-triangle leaf fits in its cache line at either precision.

Verus checks that the leaf-fitting merge preserves the original counts for valid child spans and sizes in postorder without overflow. For nonoverlapping CPU spatial leaves of three or five cache lines, it checks that writing counts from one through four into initially clear two-bit fields preserves neighboring fields. It also verifies DOBB child-index and rotation packing for every 32-bit input.

For opacity maps, a separate proof bounds the computed index to its row and checks that the integer expression fits in 32 signed bits. It assumes a resolution from 1 to 46,340 and consistent truncated interior coordinates. Floating-point rounding on triangle edges is outside the proof. The DOBB tests visit every microtriangle in an eight-by-eight map and compare hit fields and shadow results with C++.

For BVH4, Verus checks the five comparisons that order four children for each of eight ray octants. It proves that sorting preserves duplicate counts and that the packed keys recover the original lanes for every 32-bit input pattern. Separate bit-vector proofs check that writing a lane to a vacant two-bit field preserves the other octants and that descending into the highest matching rank leaves exactly the lower matching ranks to visit. These proofs assume the hit mask and floating-point distances have already been computed.

For CPU leaves with one to four primitives it proves that each lane selects an in-range entry and unused lanes repeat the last primitive. For a nonempty set of matching lanes it proves that the selected index is the highest matching lane. For quad pricing it proves that the rounded count is divisible by four and adds at most three lanes when the addition fits in u64. For leaf fitting it proves that the reserved sibling pairs leave between one and the requested maximum number of primitives in the final leaf. For compaction it checks that each translated sibling pair lies inside its worker’s output span. For ordered trees it checks that both child indices lie in the suffix visited before their parent during refit. For parallel refit it verifies that both children of a local pair are in range and follow their parent. It checks that combining visibility masks selects the union of their matches and that the ray constructor filters exactly the upper 16 bits. It proves both directions of ID packing for every split of the 32-bit word, including truncation of oversized inputs. For valid opacity map bit indices, the proof checks that the word address stays within the selected primitive’s record and the supplied slice.

For Bonsai it proves that consecutive nonempty cell ranges are disjoint and their offsets and counts fit in the node fields, assuming the histogram fits the index buffer. It also verifies the choice between reserved and vacated sibling pairs when grafting a top tree, given valid cell and root counts and a correctly sized list of vacated pairs. For Bonsai HQ it proves that proportional fragment budgets fit both children, conserve the parent capacity and strictly decrease. Given a valid fragment span and space for two masks, it also verifies that the span stays in the mask selected by partition depth. For AVX partitioning it verifies the swap position and the left prefix bound at each step. For bundles it proves that packet and lane indices round-trip through a slot below 64. For AVX2 BVH8 it checks that sorting keys retain the lane and the upper 29 distance bits.

For the Sponza sampler, Verus checks that the two reads for each of the first four samples select the right pages and stay within the 512 KiB blue-noise buffer for any positive frame height. For the wavefront camera it proves that each 24-bit pixel ID survives initialization and subsequent changes of depth and flags. The reciprocal square root and sine proofs check the interval bounds and reconstruction of their 24-bit and 23-bit input keys. For hair segments it verifies the packed segment offsets, the reciprocal table index and the four control points, including duplication of the endpoints.

For CWBVH bounds it checks that the encoded mantissa recovers every quantized byte and preserves the fixed exponent. For CWBVH leaves it proves that the start slot and triangle count round-trip. Each bit in the decoded mask is set exactly when it falls inside the assigned triangle range, leaving all eight interior-child slots clear. It also checks that AMD node IDs preserve offsets and type bits. Cache proofs cover byte ranges, placement of the two cost fields and four-child permutations. For GFX12, they check that pair descriptors fit inside the record and never overlap. Voxel proofs check address bounds and coordinate recovery within a brick. DOBB proofs cover rotation lookup indices and the packed child address and rotation byte. Floating-point geometry, traversal and complete cache decoding remain outside that proof.

</details>

## License

[MIT](LICENSE). The C++ reference is pinned as a Git submodule. The demo distributes the [MatterCAD artwork notice](https://larsbrubaker.github.io/tinybvh-rust/MatterCAD-LICENSE.txt) with its shared AGG controls.
