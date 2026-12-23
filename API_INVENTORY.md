# TinyBVH API inventory

Use this list alongside the [parity plan](PORTING_PLAN.md) when reviewing the upstream pin. Each link points to a place to begin tracing an implementation or a comparison. A row can include unimplemented methods.

## What still needs review

- **Ownership and state.** Rust borrows input geometry and owns nodes. Compare observable state changes for reference, release, rebuild and compaction. The [binary](tests/binary_reload.rs), [packed CPU](tests/cpu_reload.rs) and [packed GPU](tests/gpu_reload.rs) fixtures check the member Load overloads, including failed replacements. The binary fixture also checks move construction and assignment, repeated [release](src/binary_reload.rs) and read-only alias observations. [FreeGeometry](tests/free_geometry.rs) checks file-backed and caller-supplied inputs. The MBVH table below covers borrowed and owned sources. [Cache comparisons](tests/cache_maps.rs) cover `opmapN` and binary `ownsGeometry` through conversion, fresh loads and replacement. [Binary cache tests](tests/cache_threads.rs) check the threading flag at the builder threshold and through edits and reloads. [Saved counters](tests/cache_counters.rs) cover `newNodePtr` and `nextFrag` across spatial builds, edits, reloads and receiver reuse. Mutable aliases, allocator-specific effects and remaining base flags and cache header fields still need review.
- **Packed layouts.** Audit each overload for retained source trees, subtree SAH, optimization, decoding and reordering. Confirm which upstream templates actually instantiate for each precision. Check SIMD configurations separately. The [wide decoder](src/wide_decode.rs) implements the four internal decoding passes with [threaded field comparisons](tests/wide_decode.rs). [WideDecode](src/wide_decode.rs) exposes all four scratch-array methods. [Direct comparisons](tests/decode_scratch.rs) cover partial ranges and individual emissions at both widths and precisions. The direct [CPU conversion](tests/cpu_conversion.rs), [parallel block layout](tests/block_parallel.rs) and [strided refit](tests/mbvh_trailing.rs) fixtures cover configurable quad pricing, zero-return fallback and partial final triples.
- **C interface.** [C fixtures](tests/c_double.c) run in a separate process. [Rust comparisons](tests/c_double.rs) check corresponding operations. Buffer tests cover both precisions. [Ray validation](tests/support/c_invalid_ray.rs) checks fatal query diagnostics and recovery. The [worker tests](tests/build_pool.rs) cover repeated shutdown and restart. The [context oracle](tests/context.rs) checks direct scheduler hooks and EPO dispatch. [Handle storage](src/c_api/allocation.rs) covers the header, layout and BLAS list. The placement hook supplies the instance buffer. The [handle tests](tests/c_scheduler.rs) check copied callbacks across scalar rebuilds. [Bounds](tests/c_bounds_hooks.rs) and [packed layout](tests/c_layout_hooks.rs) comparisons extend these checks to instancing and conversion. The [maintenance fixtures](tests/c_maintenance_hooks.rs) compare scheduling through refits, explicit optimization and post-optimization. [Spatial](tests/c_hq_hooks.rs) and [binned SIMD](tests/c_simd_hooks.rs) fixtures compare hooks on indexed and strided input. [Bonsai and Bonsai HQ](tests/c_bonsai_hooks.rs) cover all four top-tree strategies on binary and packed layouts. Allocation callbacks inside tree builders remain open. The crate exports a safe Rust API.
- **Other configurations.** Check nonmember functions, compile-time switches, SIMD headers and hardware-specific kernels separately.

## BVH review

The 51 declarations below include overloads. The links identify evidence and open questions for each group.

| C++ operations | Count | Rust coverage and limits |
| --- | ---: | --- |
| `operator=`, `ReferenceFrom`, `ReleaseOwnership`, `DropReference` | 4 | [Binary ownership tests](tests/binary_reload.rs) cover moves, borrowed observations and release. Mutable aliases and allocator effects remain open. |
| `Save`, `Load`, `FreeGeometry` | 6 | [Cache exchange](tests/cache.rs), [replacement](tests/binary_reload.rs) and [detachment](tests/free_geometry.rs) cover embedded and caller-supplied buffers. [C handle comparisons](tests/c_external_cache.rs) check skipped geometry and receiver state after errors. [Indexed presplits](tests/indexed_presplit_cache.rs) and [padded handles](tests/c_indexed_presplit.rs) check fragment counts and face records. [Compacted caches](tests/compact_presplit.rs) cover fewer live index slots than saved fragments. See the cache ABI limits in the parity plan. |
| `BuildQuick`, `Build` | 9 | [Midpoint and binned builds](tests/support/corpus.rs), [full sweep bounds](tests/sweep_bounds.rs), [scheduled full sweep](tests/sweep_context.rs), [scheduled binned builds](tests/binned_context.rs), [scheduled vertex layouts](tests/scheduled_mesh.rs), [presplit scheduling](tests/scheduled_presplit.rs), [regular bin counts](tests/regular_bins.rs), [custom callbacks](tests/custom.rs) and [instances](tests/tlas_state.rs). [Repeated builds](tests/binary_pool.rs) cover retained and loaded node pools in both precisions. Both [precomputed instance](tests/precomputed_tlas.rs) overloads take bounds and inverse transforms as given. Rust keeps a borrowed BLAS for traversal. |
| `BuildAABB` | 1 | [Bounds-only builds](tests/bounds.rs) use a separate type. [BuildFromBounds](tests/scheduled_bounds.rs) compares caller scheduling for boxes, custom geometry and placements. [Edits](tests/bounds_edit.rs) compare splitting, fitting, compaction, merging and optimization. The pin rejects refitting without vertices. |
| `BuildHQ`, `BuildSIMD` | 8 | [Spatial builders](tests/hq_pairs.rs), [per-bin clipping](src/hq_clip_test.rs) and [SIMD reference](tests/simd_reference.rs). [Spatial scheduling](tests/hq_context.rs) and [binned SIMD scheduling](tests/simd_context.rs) check callback order and physical trees. [Bonsai scheduling](tests/bonsai_context.rs) compares compacted concurrent trees. [Native SIMD builds](tests/native_simd.rs) compare primitive order and ray ties across the slicing threshold. [Bonsai rebuilds](tests/bonsai_pool.rs) compare clipping after a larger build. SIMD builds depend on the target and use single precision. |
| `Intersect`, `IsOccluded`, `IntersectSphere`, `IntersectBundle`, `IsOccludedBundle` | 5 | [Scalar queries](tests/parity.rs), [instance transforms](tests/transforms.rs) and [bundles](tests/support/packets.rs). |
| `ConvertFrom` | 1 | [Fresh destination](tests/verbose_destination.rs), [spare vertices](tests/verbose_spare.rs) and [editing](tests/verbose.rs). [Presplit conversions](tests/verbose_presplit.rs) check retained settings and fresh receivers. [Verbose pool tests](tests/verbose_pool.rs) cover compact and noncompact destinations and compare downstream MBVH capacities. |
| `SplitLeafs`, `FitLeafs`, `MergeLeafs`, `Refit`, `Compact`, `Optimize` | 6 | [Maintenance](tests/geometry.rs), [scheduled Compact](tests/context.rs), [scheduled FitLeafs](tests/fit_context.rs), [optimizer example](tests/optimizer.rs), [caller-scheduled optimization](tests/optimize_context.rs) and [parallel optimization](tests/parallel_optimize.rs). |
| `SAHCost`, `EPOCost`, `CollectNodes`, `NodeCount`, `LeafCount`, `Depth`, `PrimCount` | 7 | [Scalar corpus](tests/support/corpus.rs), [overlap checks](tests/optimizer.rs) and [custom EPO schedulers](tests/context.rs). |
| `isTLAS`, `isBLAS`, `isIndexed`, `hasCustomGeom` | 4 | [Geometry queries](src/geometry.rs), [flags](tests/flags.rs) and [fresh conversion](tests/verbose_destination.rs). The indexed build flag can survive removal of the face buffer. |

## MBVH review

The 25 declarations below exclude the nested node’s `isLeaf`. Each comparison covers the listed inputs. Additional targets and configurations can still expose differences.

| C++ operations | Count | Rust coverage and limits |
| --- | ---: | --- |
| `Build`, `BuildHQ` | 8 | [DynamicMbvh](src/dynamic_wide.rs) accepts triangle soup, indexed, strided and indexed strided geometry. [Construction tests](tests/mbvh_build.cpp) invoke all eight overloads with both widths and precisions. |
| `Optimize`, `Refit` | 2 | [Edit sequences](tests/support/mbvh_build.rs) check optimization before and after refitting wide bounds. [Trailing vertices](tests/mbvh_trailing.rs) checks unindexed slices. The pin ignores the refit node argument. |
| `LeafCount`, `SAHCost` | 2 | [Wide layout tests](tests/support/wide.rs) compare root and subtree queries, including changed costs. |
| `Load` | 1 | [Cache conversion](tests/support/cache_convert.rs) checks loading embedded binary geometry. [Flags](tests/mbvh_flags.rs) compares state after loading. |
| `ConvertFrom` | 1 | [Weighted and quad conversion](tests/wide.cpp) and [parallel decoding](tests/wide_decode.rs) compare named fields. [Memory settings](tests/memory_settings.rs) check compact and noncompact capacities on fresh inputs. [Repeated conversion](tests/mbvh_pool.rs) compares binary and wide capacities after edits, replacement and ownership changes. |
| `DecodeWalk`, `DecodeCount`, `DecodeWrite`, `DecodeEmit` | 4 | [Caller buffers](tests/decode_scratch.rs) and a [complete bunny decode](tests/decode_bunny.rs) exercise [WideDecode](src/wide_decode.rs) on valid distributions. |
| `ConvertForCPULayout` | 1 | [Standalone conversion](tests/cpu_conversion.rs) checks the four-primitive cap with and without quad pricing and per-node probabilities. |
| `BlockLayout`, `BlockLayoutParallel` | 2 | [Block placement](tests/wide.cpp) and [explicit task counts](tests/block_parallel.rs) check offsets, traversal order, untouched scratch and the zero return on narrow trees. |
| Move assignment, `ReferenceFrom`, `ReleaseOwnership`, `DropReference` | 4 | [MbvhSlot](src/wide_slot.rs) tracks both levels. [Borrowed sources](tests/mbvh_ownership.rs) and [owned sources](tests/mbvh_owned.rs) cover 108 snapshots including reset, release, assignment over live storage, opacity and strided HQ rebuilds. Aliases are read-only. Allocator contexts and concurrent mutation through C++ aliases remain outside these comparisons. |

## BVH_Verbose review

| C++ operations | Count | Rust coverage and limits |
| --- | ---: | --- |
| `operator=`, `ConvertFrom` | 2 | [Conversion](tests/verbose_destination.rs) checks fresh receiver costs. Rust moves transfer ownership. The editable tree owns its permutation, so sorting does not write through to a borrowed source. The pin ignores the verbose conversion's compact parameter. |
| `SAHCost`, `NodeCount`, `Compact`, `SortIndices`, `SplitLeafs`, `MergeLeafs` | 6 | [Editing sequences](tests/verbose.rs) and [state flags](tests/flags.rs) compare topology, order and costs. |
| `Refit`, `CheckFit` | 2 | [Bounds checks](tests/check_fit.rs) and [refit](src/verbose_refit.rs) cover whole trees and selected subtrees. Rust restricts leaf updates to supported geometry. |
| `Optimize` | 1 | [Serial example](tests/optimizer.rs) and [parallel moves](tests/parallel_optimize.rs) compare the resulting tree. Worker scheduling can differ. |

## BVH_GPU review

These 17 declarations apply to the single-precision GPU layout. See the [parity plan](PORTING_PLAN.md) for double-precision instantiation limits.

| C++ operations | Count | Rust coverage and limits |
| --- | ---: | --- |
| `operator=`, `ConvertFrom` | 2 | [Conversion](tests/gpu_dynamic.rs) and [metadata](tests/gpu_flags.rs) check source and destination state. Rust transfers ownership of the retained tree. Moved-from C++ storage and allocator callbacks remain outside this comparison. |
| `Build` (triangle forms), `BuildHQ` | 8 | [Dynamic triangle layouts](src/gpu_dynamic.rs) use the binary builder and pack triangle records. [GPU comparisons](tests/gpu.rs) cover direct and indexed construction. [Strided comparisons](tests/gpu_strided.rs) check indexed and unindexed input, pool sizes, packed bytes and host rays. |
| `Build` (instances), `BuildAABB` | 2 | [Top-level instances](tests/gpu_instances.rs) and [boxes](tests/gpu_bounds.rs) check the two buffers used for upload. These trees do not store ordered triangle vertices. |
| `Optimize`, `SAHCost` | 2 | [Retained trees](tests/gpu_dynamic.rs) use binary node IDs and costs. The instance and box tests also compare compact node bytes after optimization. |
| `Load` | 1 | [Cache conversion](tests/support/cache_convert.rs) loads a binary tree with embedded vertices. |
| `Intersect`, `IsOccluded` | 2 | [Host triangle queries](tests/gpu_dynamic.rs) use packed data. Rust supplies vertices for single-leaf roots where the pin returns before filling the buffer. |

## BVH4_CPU and BVH8_CPU review

The layouts share 21 declarations each. BVH4_CPU adds two bundle queries.

| C++ operations | Count per layout | Rust coverage and limits |
| --- | ---: | --- |
| `Build`, `BuildHQ` | 8 | The [wide oracle](tests/wide.cpp) and [Rust comparisons](tests/support/wide.rs) exercise triangle soup, indexed, strided and indexed strided inputs. |
| `Save`, `Load` | 3 | [Cache exchange](tests/cache.rs) and [member reloads](tests/cpu_reload.rs) cover both widths. |
| `operator=`, `ConvertFrom`, `Optimize`, `Refit`, `SAHCost` | 5 | [Conversion](tests/cpu_conversion.rs), [dynamic edits](tests/dynamic.rs), [caller-scheduled refit and optimization](tests/cpu_refit_context.rs) and [subtree costs](tests/packed_sah.rs) exercise owned sources. [External edits](tests/external_cpu.rs) compare source costs, primitive order, wide counts, packed bytes and rays after conversion, refit and optimization. [Memory settings](tests/memory_settings.rs) compare retained pools and cache fields. |
| `EmitNode` | 1 | [Direct emission](tests/emit_node.rs) checks shifted addresses, sparse children, leaf no-ops and BVH8 null leaves. [Invalid ranges](tests/emit_limits.rs) are rejected before writing. |
| `Intersect`, `IsOccluded`, `IntersectOctant`, `IsOccludedOctant` | 4 | [Kernel tests](tests/simd_reference.rs) exercise runtime octant dispatch. [Direct queries](tests/direct_octants.rs) compare all eight sign triples against the C++ templates for both widths and precisions. |
| `IntersectBundle`, `IsOccludedBundle` | 2 for BVH4 only | [Packet comparisons](tests/support/packets.rs) use the default 64 rays. [Alternate sizes](tests/bundle_sizes.rs) compare 8, 24, 72 and 256 rays. AVX2 reference runs require native x86 support. |

## Packed GPU layouts

BVH4_GPU, BVH4_AMD_HW (BOX32), CWBVH8_AMD_HW (GFX12) and BVH8_CWBVH share 15 public declarations each. The two host traversal implementations and the CWBVH slot permutation bring the total to 65. The comparisons below target single precision.

| C++ operations | Count across layouts | Rust coverage and limits |
| --- | ---: | --- |
| `Build`, `BuildHQ` | 32 | [GPU4 and AMD](tests/gpu_wide_dynamic.rs) and [CWBVH](tests/cwbvh_dynamic.rs) compare direct, indexed and strided inputs. [Weighted trees](tests/gpu.rs) include spatial splits. |
| `ConvertFrom` | 4 | [External conversions](tests/wide_gpu_flags.rs) check compact and noncompact node budgets on the three layouts with a compact flag. BOX32 always sizes its pool from used nodes and triangles. Each comparison checks the full upload and the wide ownership byte. |
| `Optimize`, `SAHCost` | 8 | [Dynamic GPU4 and AMD](src/gpu_wide_dynamic.rs) and [dynamic CWBVH](src/cwbvh_dynamic.rs) retain the binary and wide trees. Tests compare subtree costs and reserved blocks before and after optimization. |
| `Save`, `Load` | 12 | [Native reloads](tests/gpu_reload.rs), [binary conversions](tests/support/cache_convert.rs) and [capacity checks](tests/wide_gpu_flags.rs) cover saved blocks and metadata. Loading a native cache discards spare blocks. |
| Move assignment | 4 | Rust moves transfer the owned buffers. Moved-from C++ objects and allocator callbacks need separate review. |
| `Intersect`, `IsOccluded` | 4 | [Host rays](tests/gpu.rs) cover GPU4 and CWBVH. GPU4 uses edge triangles. The pin's optional BVH4_GPU_COMPRESSED_TRIS conversion refers to undefined `t` at tiny_bvh_base.h:6420. The AMD layouts expose no host query methods. |
| `SlotPermutation` | 1 | [Slot comparisons](tests/slot.rs) cover CWBVH ordering and quantization. |

## Counting rules

Run `python3 tools/api_inventory.py` with Clang and the C++ submodule present. The scalar C++17 pass counts public methods declared directly on the listed types and their public nested records, including explicit assignment operators and overloads. It counts template declarations once across precisions and widths. It excludes implicit methods, constructors, destructors, inherited members and vector operators. The C header scan includes exported functions and inline helpers. These counts measure review scope. They cannot establish a completion percentage.

<!-- generated -->

**261 public C++ method declarations across 23 types and 43 C functions.**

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
| `BVHTri4Leaf` | 2 | [cpu_leaf](src/cpu_leaf.rs) | [tri4](tests/tri4.rs) | `SetData`, `Intersect` |
| `BVH8_CWBVH` | 18 | [cwbvh](src/cwbvh.rs) | [gpu](tests/gpu.rs) | `operator=`, `Save`, `Load` ×2, `Build` ×4, `BuildHQ` ×4, `Optimize`, `ConvertFrom`, `SlotPermutation`, `SAHCost`, `Intersect`, `IsOccluded` |
| `DOBB_LUT` | 2 | [dobb/lut](src/dobb/lut.rs) | [dobb](tests/dobb.rs) | `GetRawEntry`, `GetRotationForBasis` |
| `BVH_DOBB` | 10 | [dobb/mod](src/dobb/mod.rs) | [dobb](tests/dobb.rs) | `operator=`, `Build` ×4, `ConvertFrom`, `Intersect`, `IsOccluded`, `GetLUT`, `GetLUTEntry` |
| `BLASInstance` | 2 | [instance](src/instance.rs) | [transforms](tests/transforms.rs) | `Update`, `InvertTransform` |
| `BVHBase::Fragment` | 1 | [hq](src/hq.rs) | [parity](tests/parity.rs) | `Extend` |
| `BVH::BVHNode` | 3 | [sphere](src/sphere.rs) | [parity](tests/parity.rs) | `isLeaf`, `Intersect`, `SurfaceArea` |
| `BVH_GPU::BVHNode` | 1 | [gpu](src/gpu.rs) | [gpu_dynamic](tests/gpu_dynamic.rs) | `isLeaf` |
| `BVH_Verbose::BVHNode` | 2 | [verbose](src/verbose.rs) | [verbose](tests/verbose.rs) | `isLeaf`, `SA` |
| `MBVH::MBVHNode` | 1 | [wide](src/wide.rs) | [wide](tests/wide.rs) | `isLeaf` |
| `BVH_DOBB::BVHNode` | 5 | [dobb/mod](src/dobb/mod.rs) | [dobb](tests/dobb.rs) | `ChildBaseIndex`, `Rotation`, `SetChildBaseIndexRotation`, `OccupiedMask`, `LeafMask` |
| `VoxelSet` | 8 | [voxel](src/voxel.rs) | [custom](tests/custom.rs) | `operator=`, `Set`, `UpdateTopGrid`, `GetNormal`, `Intersect` ×2, `IsOccluded` ×2 |

### C entry points

| Area | Functions | Evidence and outstanding checks |
| --- | --- | --- |
| Errors | `tbvh_result_string`, `tbvh_get_last_error`, `tbvh_set_error_callback` | [Diagnostics](src/c_api.rs) and [C comparisons](tests/support/c_handle.rs) cover result strings, callback ordering, thread-local messages and success after failure. [Cache errors](tests/support/c_error_bytes.rs) check raw diagnostic bytes through the truncation boundary. [Discard tests](tests/support/c_discard.h) compare fatal errors and subsequent invalid-handle results. [TLAS allocation failures](tests/support/c_tlas_alloc.rs) check rollback and retry. Build scratch and node pool failures remain open. |
| Configuration | `tbvh_layout_supported`, `tbvh_get_config`, `tbvh_shutdown_thread_pool`, `tbvh_abi_ok` | [Config](src/c_api/config.rs) reports the reference fields. [ABI tests](tests/support/c_config.rs) compare layout support, sizes and version checks. [Pool tests](tests/build_pool.rs) compare nested jobs, barriers and full sweeps before and after shutdown. |
| Ray setup | `tbvh_safe_rcp`, `tbvh_safe_rcpd`, `tbvh_ray_set_dir`, `tbvh_rayd_set_dir`, `tbvh_ray_init`, `tbvh_rayd_init` | [Ray](src/ray.rs) and [axis cases](tests/axis.rs). The [C driver](tests/c_double.rs) compares both inline initializers, setters and reciprocal clamps. |
| Instances | `tbvh_instance_init`, `tbvh_instanced_init`, `tbvh_build_tlas`, `tbvh_build_tlasd` | [Instance](src/instance.rs), [transform checks](tests/transforms.rs) and TLAS comparisons for [double](tests/support/c_tlas_protocol.rs) and [single](tests/support/c_single_tlas.rs) handles. [Nested instances](tests/support/c_nested.rs) compare masks and instance IDs across two levels. [Active ID tests](tests/support/c_inst_idx.rs) distinguish the input instance from the prior hit. [Bounds tests](tests/tlas_storage.rs) cover missing callbacks and masked instances. |
| Lifetime | `tbvh_context_default`, `tbvh_create`, `tbvh_destroy`, `tbvh_get_layout` | [Creation](tests/c_scheduler.rs) copies scheduler hooks. [Allocator tests](tests/support/c_create_alloc.rs) compare creation failures, BLAS list replacement and release order through destruction. [Storage checks](tests/c_allocation.rs) cover short buffers. |
| Settings | `tbvh_build_settings_default`, `tbvh_set_build_settings`, `tbvh_get_build_settings` | [BuildSettings](src/lib.rs) and [configured builds](src/settings.rs). [Protocol settings](tests/support/c_settings.rs) check defaults, invalid records and all flag combinations. |
| Build | `tbvh_build`, `tbvh_buildd`, `tbvh_build_custom`, `tbvh_set_custom_geometry`, `tbvh_build_aabbs` | [Geometry](src/geometry.rs), [bounds](tests/bounds.rs) and C custom geometry fixtures. [SingleHandle](src/c_api/single.rs) and [DoubleHandle](src/c_api/handle.rs) accept triangle, indexed and strided inputs across all eleven layouts. [Custom handle comparisons](tests/support/c_single_custom.rs) cover callback changes, bounds builds and instancing. [Scheduled layout builds](tests/c_layout_hooks.rs) compare callback order and buffer contents. |
| Maintenance | `tbvh_refit`, `tbvh_optimize` | [Single](tests/support/c_single_maintenance.rs) and [double](tests/support/c_maintenance.rs) tests compare refit and optimization with default and explicit iteration counts. [GPU and DOBB tests](tests/support/c_gpu_layouts.rs) check optimization and rejected edits. The [verbose tests](tests/verbose.rs) check the intermediate edits. |
| Traversal | `tbvh_intersect`, `tbvh_intersectd`, `tbvh_is_occluded`, `tbvh_is_occludedd`, `tbvh_intersect_bundle`, `tbvh_is_occluded_bundle` | [C ray and packet comparisons](tests/c_double.rs). [Double queries](tests/support/c_handle.rs) compare both double layouts, including empty handles. [Single queries](tests/support/c_single_build.rs) cover BVH2, CPU4 and CPU8. [GPU and DOBB queries](tests/support/c_gpu_layouts.rs) include AMD host traversal errors. [Invalid rays](tests/support/c_invalid_ray.rs) and [invalid bundles](tests/support/c_invalid_bundle.rs) compare diagnostics, recovery and output fields. [Bundle errors](tests/support/c_single_discard.rs) include discarded and invalid trees. |
| Inspection | `tbvh_get_info`, `tbvh_get_sah_cost`, `tbvh_get_buffer` | [Double views](src/c_api/inspection.rs) borrow node and index slices. [Inspection tests](tests/support/c_inspect.rs) check flags, counts, bounds, buffer bytes and errors. [Single views](tests/support/c_single_inspect.rs) cover the three CPU layouts. [GPU and DOBB snapshots](tests/support/c_gpu_layouts.rs) check the other six. |
| Cache | `tbvh_save`, `tbvh_load`, `tbvh_loadd` | [Cache comparisons](tests/cache.rs) and file exchange through [single](tests/support/c_single_cache.rs) and [double](tests/support/c_cache_protocol.rs) CPU handles include external geometry, conversions and failed loads. [GPU file exchange](tests/support/c_gpu_cache.rs) checks five conversions from BVH2 and four native formats. [Unsupported operations](tests/support/c_gpu_layouts.rs) include DOBB save and load. |

### Upstream examples

The pin contains 23 programs and one supporting translation unit (`tiny_bvh_gltf_lib.cpp`). See the [coverage table](PORTING_PLAN.md#upstream-examples) for tested inputs and remaining work.

[`amd_hwrt`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_amd_hwrt.cpp), [`amd_hwrt_bvh8`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_amd_hwrt_bvh8.cpp), [`collide`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_collide.cpp), [`custom`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_custom.cpp), [`custom_double`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_custom_double.cpp), [`dobb_test`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_dobb_test.cpp), [`foliage`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_foliage.cpp), [`gltf`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_gltf.cpp), [`gpu`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_gpu.cpp), [`gpu2`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_gpu2.cpp), [`gpu_hair`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_gpu_hair.cpp), [`instancing`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_instancing.cpp), [`instancing_double`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_instancing_double.cpp), [`minimal`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_minimal.cpp), [`minimal_amd_hwrt`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_minimal_amd_hwrt.cpp), [`minimal_gpu`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_minimal_gpu.cpp), [`optimizer`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_optimizer.cpp), [`pt`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_pt.cpp), [`raybundle`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_raybundle.cpp), [`renderer`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_renderer.cpp), [`speedtest`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_speedtest.cpp), [`viewer`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_viewer.cpp), [`voxel`](https://github.com/jbikker/tinybvh/blob/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2/examples/tiny_bvh_voxel.cpp)
