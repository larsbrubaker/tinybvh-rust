# TinyBVH Rust

[API documentation](https://docs.rs/tinybvh-rust) · [Interactive ray explorer](https://larsbrubaker.github.io/tinybvh-rust/) · [Rust and C++ benchmarks](https://github.com/larsbrubaker/tinybvh-rust#native-performance)

Build a bounding volume hierarchy over a triangle mesh, find the closest ray hit, or check whether a segment is blocked. This port of [Jacco Bikker’s TinyBVH](https://github.com/jbikker/tinybvh) uses safe Rust and has **no dependencies**. You can use it without a C++ compiler.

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

## Choosing a builder

- Use `Bvh::build_quick` for midpoint splits when geometry changes frequently.
- Use `Bvh::build` for a surface area heuristic build, then reuse the tree for many rays.
- Use `Bvh::build_indexed` when triangles share a vertex array.

The optional `diagnostics` feature exposes traversal instrumentation. The interactive application, benchmarks, C++ comparison harness and formal verification tools live in the [repository](https://github.com/larsbrubaker/tinybvh-rust).

## Compatibility

Version 0.2.0 is an early release. The project compares deterministic outputs against TinyBVH 1.9.2 in both precisions. Full API coverage, bit identity across all configurations and performance parity remain in progress. See the [coverage plan](https://github.com/larsbrubaker/tinybvh-rust/blob/main/PORTING_PLAN.md) for tested cases and limitations.

Released under the [MIT license](https://github.com/larsbrubaker/tinybvh-rust/blob/main/LICENSE).
