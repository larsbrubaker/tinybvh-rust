# TinyBVH parity plan

Target [TinyBVH 1.9.2](https://github.com/jbikker/tinybvh/tree/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2). The gitlink is the revision of record. No extension phase until the complete upstream surface is implemented, compared and reviewed.

| Area | Evidence or remaining work |
| --- | --- |
| Float BVH2 | Default unindexed BuildQuick, closest hit and occlusion compared by tests/parity.rs. Other settings pending. |
| Geometry | Indexed and strided geometry, masks, packed IDs, opacity maps, custom primitives, spheres, watertight mode and bundles pending. |
| Construction | Build, full sweep, HQ spatial splits, HPLOC, Bonsai, forced splits, AABBs, presplits, parallel and SIMD paths pending. |
| Maintenance | Refit, optimization, compact, statistics, verbose layout, conversion, ownership equivalents, serialization and cache compatibility pending. |
| Instancing | BLASInstance, TLAS, transformed rays and mixed layouts pending. |
| Precision and platforms | Double variants, ARM and x86 specializations, stack limits and floating-point configuration matrix pending. |
| Other layouts | MBVH4/8, BVH_GPU, BVH4_GPU, BVH4/8_CPU, BVH8_CWBVH, AMD HW layouts, DOBB and voxel paths pending. |
| Distribution | C API, kernels, tools, upstream regression tests and benchmarks pending. Keep language bindings separate from the safe core. |

Before declaring completion, reconcile each overload, configuration and layout against the headers and C API. Pair every deterministic result with a byte comparison, including serialized data. Track independent invariants separately. Extend proofs from range arithmetic to permutation preservation, valid child indexing, traversal progress and bounded storage. A green sample corpus alone cannot close an area.

For upstream updates, diff the headers, examples and tests, run both pins on identical inputs and document every changed expectation before advancing the gitlink.
