# TinyBVH parity plan

Target [TinyBVH 1.9.2](https://github.com/jbikker/tinybvh/tree/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2). The gitlink is the revision of record. No extension phase until the complete upstream surface is implemented, compared and reviewed.

| Area | Evidence or remaining work |
| --- | --- |
| Float BVH2 | Default unindexed BuildQuick and single-threaded scalar Build, closest hit and occlusion compared by tests/parity.rs. Other settings pending. |
| Geometry | Indexed and strided geometry, masks, packed IDs, opacity maps, custom primitives, spheres, watertight mode and bundles pending. |
| Construction | Full sweep, HQ spatial splits, HPLOC, Bonsai, forced splits, AABBs, presplits, parallel and SIMD paths pending. |
| Maintenance | Refit, optimization, compact, statistics, verbose layout, conversion, ownership equivalents, serialization and cache compatibility pending. |
| Instancing | BLASInstance, TLAS, transformed rays and mixed layouts pending. |
| Precision and platforms | Double variants, ARM and x86 specializations, stack limits and floating-point configuration matrix pending. |
| Other layouts | MBVH4/8, BVH_GPU, BVH4_GPU, BVH4/8_CPU, BVH8_CWBVH, AMD HW layouts, DOBB and voxel paths pending. |
| Distribution | C API, kernels, tools, upstream regression tests and benchmarks pending. Keep language bindings separate from the safe core. |

Before declaring completion, reconcile each overload, configuration and layout against the headers and C API. Pair every deterministic result with a byte comparison, including serialized data. Track independent invariants separately. Extend proofs from range arithmetic to permutation preservation, valid child indexing, traversal progress and bounded storage. A green sample corpus alone cannot close an area.

For upstream updates, diff the headers, examples and tests, run both pins on identical inputs and document every changed expectation before advancing the gitlink.

## Upstream examples

The pinned examples directory has 24 translation units. The groups below use filenames without the tiny_bvh_ prefix or .cpp suffix. Validate each executable against its corresponding C++ run and record platform differences. Keep shared source files with the example that uses them.

| Group | Sources | Status |
| --- | --- | --- |
| First ray | minimal | Demo and native example, deterministic random stream. The original host rand sequence varies by platform. |
| CPU | viewer, renderer, pt, raybundle, speedtest | Pending. Validate camera, shading, path sampling, bundles and benchmark correctness separately. |
| Geometry | custom, custom_double, instancing, instancing_double, collide, foliage, voxel | Pending callbacks, double precision, masks, instance transforms and voxel traversal. |
| Scene loading | gltf, gltf_lib | Pending shared loader and material support. |
| Maintenance | optimizer, dobb_test | Pending tree edits and oriented bounds. |
| GPU | minimal_gpu, gpu, gpu2, gpu_hair | Pending GPU layouts and kernel comparisons. |
| Hardware-specific | minimal_amd_hwrt, amd_hwrt, amd_hwrt_bvh8 | Pending native hardware validation. Track portable shader adaptations separately. |

## Downstream experiments

1. Compare builders in the ray explorer on identical Thingi10K inputs. Record build time, peak memory, closest-hit IDs, hit distances, shadow visibility and throughput with fixed cameras. Compare tie handling explicitly. A smaller tree alone does not establish a speedup.
2. MatterCAD's realistic renderer uses solidmesh-mesh. Start in solidmesh/crates/polygon-mesh/src/ray_tracer/flat_tree/build.rs by adapting TinyBVH's binary nodes to the existing four-way collapse. Preserve the 112-byte node, 40-byte triangle, four-triangle leaf limit, original face IDs, depth limit and conservative bounds. Retain the existing Rust and WGSL traversals as controls. Compare the same closest-hit, any-hit and rendered sample workloads in the SolidMesh GPU benchmark.
3. For a separate GPU experiment use agg-gui-wgpu's WgpuCustomRender hook to encode compute and blit on the existing device. Check storage capacity, workgroup limits and stack overflow. Keep CPU fallback, device-loss recovery and MatterCAD's scene pack cache. Time upload, dispatch and readback separately. WebGPU shader traversal and vendor-specific hardware ray traversal need distinct validation.
4. For CAD picking, compare transformed and clipped picks, bevel face identity and drop support in f64. Keep the existing Traceable interface and containment/iterator semantics.
5. SolidFEM's solidfem-bench/src/corpus/bvh.rs measures arbitrary triangle soup including non-manifold input. Before substituting a tree, reproduce empty input, filtered f64 nearest hits, squared point distance, overlap pair visitation, early exit and every original triangle ID. Compare corpus diagnostics and self-intersection counts. Leave solver code independent.
