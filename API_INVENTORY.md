# TinyBVH API inventory

Use this list alongside the [parity plan](PORTING_PLAN.md) when reviewing the upstream pin. Each link points to a place to begin tracing an implementation or a comparison. A row can include unimplemented methods.

## What still needs review

- **Ownership and state.** Rust borrows input geometry and owns nodes. Compare observable state changes for reference, release, rebuild, compaction, and failed loads. Check the remaining base flags and cache header fields.
- **Packed layouts.** Audit each overload for retained source trees, subtree SAH, optimization, decoding and reordering. Confirm which upstream templates actually instantiate for each precision. Check SIMD configurations separately.
- **C interface.** [C fixtures](tests/c_double.c) run in a separate process. [Rust comparisons](tests/c_double.rs) check corresponding operations. Allocation callbacks, error reporting, thread pool lifecycle, raw buffer access, ABI validation and failure behavior need their own review. The crate exports a safe Rust API.
- **Other configurations.** Check nested node methods, nonmember functions, compile-time switches, SIMD headers and hardware-specific kernels separately.

## Counting rules

Run `python3 tools/api_inventory.py` with Clang and the C++ submodule present. The scalar C++17 pass counts public methods declared directly on the listed types, including explicit assignment operators and overloads. It counts template declarations once across precisions and widths. It excludes implicit methods, constructors, destructors, inherited members and vector operators. The C header scan includes exported functions and inline helpers. These counts measure review scope. They cannot establish a completion percentage.

<!-- generated -->

**248 public C++ method declarations across 17 types and 43 C functions.**

| Upstream type | Declarations | Rust source | Test entry point | Methods and overload counts |
| --- | ---: | --- | --- | --- |
| `Ray` | 2 | [ray](src/ray.rs) | [parity](tests/parity.rs) | `Normalize`, `SetHitPrim` |
| `BVHBase` | 9 | [geometry](src/geometry.rs) | [parity](tests/parity.rs) | `isRefittable`, `isRebuildable`, `mayHaveHoles`, `hasOrderedNodes`, `isOverAABBs`, `isOverIndices`, `hasOpacityMicroMaps`, `SetOpacityMicroMaps`, `CacheHeader` |
| `BVH` | 51 | [tree](src/tree.rs) | [parity](tests/parity.rs) | `operator=`, `ReferenceFrom`, `ReleaseOwnership`, `DropReference`, `Save`, `Load` ×4, `FreeGeometry`, `BuildQuick` ×2, `Build` ×7, `BuildAABB`, `BuildHQ` ×4, `BuildSIMD` ×4, `Intersect`, `IsOccluded`, `IntersectSphere`, `ConvertFrom`, `SplitLeafs`, `FitLeafs`, `SAHCost`, `EPOCost`, `CollectNodes`, `Refit`, `Compact`, `Optimize`, `MergeLeafs`, `NodeCount`, `LeafCount`, `Depth`, `PrimCount`, `isTLAS`, `isBLAS`, `isIndexed`, `hasCustomGeom`, `IntersectBundle`, `IsOccludedBundle` |
| `BVH_Verbose` | 11 | [verbose](src/verbose.rs) | [verbose](tests/verbose.rs) | `operator=`, `ConvertFrom`, `SAHCost`, `NodeCount`, `Refit`, `CheckFit`, `Compact`, `SortIndices`, `SplitLeafs`, `MergeLeafs`, `Optimize` |
| `MBVH` | 25 | [wide](src/wide.rs) | [wide](tests/wide.rs) | `operator=`, `ReferenceFrom`, `ReleaseOwnership`, `DropReference`, `Build` ×4, `BuildHQ` ×4, `Optimize`, `Refit`, `LeafCount`, `Load`, `SAHCost`, `ConvertFrom`, `DecodeWalk`, `DecodeCount`, `DecodeWrite`, `DecodeEmit`, `ConvertForCPULayout`, `BlockLayout`, `BlockLayoutParallel` |
| `BVH_GPU` | 17 | [gpu](src/gpu.rs) | [gpu](tests/gpu.rs) | `operator=`, `Build` ×5, `BuildAABB`, `BuildHQ` ×4, `Optimize`, `Load`, `SAHCost`, `ConvertFrom`, `Intersect`, `IsOccluded` |
| `BVH4_GPU` | 17 | [gpu4](src/gpu4.rs) | [gpu](tests/gpu.rs) | `operator=`, `Build` ×4, `BuildHQ` ×4, `Save`, `Load` ×2, `Optimize`, `ConvertFrom`, `SAHCost`, `Intersect`, `IsOccluded` |
| `BVH4_AMD_HW` | 15 | [amd4](src/amd4.rs) | [gpu](tests/gpu.rs) | `operator=`, `Build` ×4, `BuildHQ` ×4, `Save`, `Load` ×2, `Optimize`, `ConvertFrom`, `SAHCost` |
| `CWBVH8_AMD_HW` | 15 | [amd8](src/amd8.rs) | [gpu](tests/gpu.rs) | `operator=`, `Build` ×4, `BuildHQ` ×4, `Optimize`, `Save`, `Load` ×2, `ConvertFrom`, `SAHCost` |
| `BVH4_CPU` | 23 | [cpu](src/cpu.rs) | [simd_reference](tests/simd_reference.rs) | `EmitNode`, `operator=`, `Save`, `Load` ×2, `Build` ×4, `BuildHQ` ×4, `Optimize`, `Refit`, `SAHCost`, `ConvertFrom`, `Intersect`, `IsOccluded`, `IntersectOctant`, `IsOccludedOctant`, `IntersectBundle`, `IsOccludedBundle` |
| `BVH8_CPU` | 21 | [cpu](src/cpu.rs) | [simd_reference](tests/simd_reference.rs) | `EmitNode`, `operator=`, `Save`, `Load` ×2, `Build` ×4, `BuildHQ` ×4, `Optimize`, `Refit`, `SAHCost`, `ConvertFrom`, `Intersect`, `IsOccluded`, `IntersectOctant`, `IsOccludedOctant` |
| `BVHTri4Leaf` | 2 | [cpu_leaf](src/cpu_leaf.rs) | [wide](tests/wide.rs) | `SetData`, `Intersect` |
| `BVH8_CWBVH` | 18 | [cwbvh](src/cwbvh.rs) | [gpu](tests/gpu.rs) | `operator=`, `Save`, `Load` ×2, `Build` ×4, `BuildHQ` ×4, `Optimize`, `ConvertFrom`, `SlotPermutation`, `SAHCost`, `Intersect`, `IsOccluded` |
| `DOBB_LUT` | 2 | [dobb/lut](src/dobb/lut.rs) | [dobb](tests/dobb.rs) | `GetRawEntry`, `GetRotationForBasis` |
| `BVH_DOBB` | 10 | [dobb/mod](src/dobb/mod.rs) | [dobb](tests/dobb.rs) | `operator=`, `Build` ×4, `ConvertFrom`, `Intersect`, `IsOccluded`, `GetLUT`, `GetLUTEntry` |
| `BLASInstance` | 2 | [instance](src/instance.rs) | [transforms](tests/transforms.rs) | `Update`, `InvertTransform` |
| `VoxelSet` | 8 | [voxel](src/voxel.rs) | [custom](tests/custom.rs) | `operator=`, `Set`, `UpdateTopGrid`, `GetNormal`, `Intersect` ×2, `IsOccluded` ×2 |

### C entry points

| Area | Functions | Evidence and outstanding checks |
| --- | --- | --- |
| Errors | `tbvh_result_string`, `tbvh_get_last_error`, `tbvh_set_error_callback` | Open. Error callbacks and thread-local text require comparison. |
| Configuration | `tbvh_layout_supported`, `tbvh_get_config`, `tbvh_shutdown_thread_pool`, `tbvh_abi_ok` | Open. Rust uses typed layouts and scoped workers. ABI checks apply to the C executable. |
| Ray setup | `tbvh_safe_rcp`, `tbvh_safe_rcpd`, `tbvh_ray_set_dir`, `tbvh_rayd_set_dir`, `tbvh_ray_init`, `tbvh_rayd_init` | [Ray](src/ray.rs) and [axis cases](tests/axis.rs). Check C inline initialization separately. |
| Instances | `tbvh_instance_init`, `tbvh_instanced_init`, `tbvh_build_tlas`, `tbvh_build_tlasd` | [Instance](src/instance.rs), [transform checks](tests/transforms.rs) and C TLAS fixtures. |
| Lifetime | `tbvh_context_default`, `tbvh_create`, `tbvh_destroy`, `tbvh_get_layout` | C context fixture. Rust ownership replaces handle lifetime. Allocator equivalence remains open. |
| Settings | `tbvh_build_settings_default`, `tbvh_set_build_settings`, `tbvh_get_build_settings` | [BuildSettings](src/lib.rs) and [configured builds](src/settings.rs). Check default and invalid settings. |
| Build | `tbvh_build`, `tbvh_buildd`, `tbvh_build_custom`, `tbvh_set_custom_geometry`, `tbvh_build_aabbs` | [Geometry](src/geometry.rs), [bounds](tests/bounds.rs) and C custom geometry fixtures. |
| Maintenance | `tbvh_refit`, `tbvh_optimize` | [Dynamic CPU trees](src/dynamic.rs), [verbose tests](tests/verbose.rs) and C refit fixture. |
| Traversal | `tbvh_intersect`, `tbvh_intersectd`, `tbvh_is_occluded`, `tbvh_is_occludedd`, `tbvh_intersect_bundle`, `tbvh_is_occluded_bundle` | [C ray and packet comparisons](tests/c_double.rs). Check unsupported layout errors. |
| Inspection | `tbvh_get_info`, `tbvh_get_sah_cost`, `tbvh_get_buffer` | [Statistics](src/stats.rs) and C layout fixture. Raw buffer lifetimes and error paths remain open. |
| Cache | `tbvh_save`, `tbvh_load`, `tbvh_loadd` | [Cache comparisons](tests/cache.rs) and C save/load fixture. Check all failed loads and external geometry. |
