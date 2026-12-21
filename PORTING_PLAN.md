# TinyBVH parity plan

Target [TinyBVH 1.9.2](https://github.com/jbikker/tinybvh/tree/58439efd892f6738f7ffc4e7fcf3cd50ecb9a3b2). The gitlink is the revision of record. No extension phase until the complete upstream surface is implemented, compared and reviewed.

| Area | Evidence or remaining work |
| --- | --- |
| Float and double BVH2 | BuildQuick, scalar Build, full sweep, forced splits, sphere collisions, SAH cost, counts, depth, standalone slabs, normalization, closest hit and occlusion compared by tests/parity.rs. Other settings pending. |
| Geometry | Indexed builds and custom geometry callbacks tested at both widths. Strided and indexed inputs, watertight triangle tests and opacity maps compared at both widths. SIMD bundles pending. Scalar 64-ray TLAS bundles compared for hits, occlusion and cost. |
| Construction | H-PLOC tested at both widths. ARM binned and Bonsai tested for single-precision triangle soup, including forced splits, a custom grid, disabled pruning and all four top-tree choices. BuildAABB compared for both precisions, including GPU node bytes for f32. BuildHQ compared in both precisions for triangle soup, indexed geometry, forced splits, four-primitive leaves, 8 and 32 bins and alternating 8/9 bins. The bunny splits 69,630 triangles into 69,766 references. Presplits checked for binned, full sweep, disabled post-pass and indexed geometry at both widths. Native workers prepare fragments and evaluate priorities. The post-pass leaves three unused reference slots on the bunny in both precisions. Rust compacts gapped leaf ranges before merging or fitting to avoid retaining stale entries. Upstream pool scheduling and SIMD paths remain pending. Safe scoped parallel construction and batch queries tested against serial results. |
| Maintenance | Indexed and unindexed refit compared field by field. SplitLeafs, FitLeafs, MergeLeafs, Compact, CollectNodes, subtree SAH and endpoint overlap compared against scalar C++. Parallel reduction uses 256 fixed slices on large trees. Verbose conversion both ways, split, sort, merge, compact, refit and reinsertion optimization compared in both precisions. The optimizer parallelizes search and reduces claims deterministically. Parallel reinsertion and refit, ownership equivalents, serialization and cache compatibility remain pending. |
| Instancing | BVH2 instances, transforms, 16-bit masks, closest-hit and shadow queries compared at both widths. Single-precision packed output tested with an 8-bit instance index. Mixed BVH2, BVH4_CPU and BVH8_CPU instances checked at both widths with transformed rays, masks, occlusion and 64-ray bundles. Other packing configurations pending. |
| Precision and platforms | Double layouts beyond BVH2, MBVH and packed CPU, remaining ARM and x86 specializations, stack limits and floating-point configuration matrix pending. |
| Other layouts | BVH_GPU node bytes, ordered vertices and CPU traversal checked. Upstream skips single-leaf vertex output, Rust supplies it. MBVH4/8 conversions, refit, leaf counts and SAH compared at both precisions. Probability and quad costs and CPU block offsets compared. BVH4_GPU uncompressed blocks and host traversal checked. Packed CPU4/8 cache lines, closest hits, shadow flags and traversal costs match scalar C++ at both precisions. ARM builds also test native kernels. Leaf padding is zero-initialized on both sides. Parallel block assignment, compressed GPU triangles, BVH8_CWBVH, AMD HW layouts, DOBB and voxel paths pending. |
| Distribution | C API, kernels, tools, upstream regression tests and benchmarks pending. Keep language bindings separate from the safe core. |

Before declaring completion, reconcile each overload, configuration and layout against the headers and C API. Pair every deterministic result with a byte comparison, including serialized data. Track independent invariants separately. Split progress, worker budgeting, child rebasing, 8/24 ID packing and leaf-span bounds, Bonsai pair addressing nonzero Morton neighbor differences and opacity bit addressing have conditional proofs. Verus also checks GPU leaf encoding and the wide-tree stack split under their stated bounds. Verus checks spatial scratch partitioning, presplit budget conservation and exact sweep key packing, including tied keys. The optimizer claim proof covers priority ordering by gain bits and the node ID tie break. Permutation preservation, all callers’ preconditions, traversal progress and bounded storage remain open. A green sample corpus alone cannot close an area.

For upstream updates, diff the headers, examples and tests, run both pins on identical inputs and document every changed expectation before advancing the gitlink.

## Upstream examples

The pinned examples directory has 24 translation units. The groups below use filenames without the tiny_bvh_ prefix or .cpp suffix. Validate each executable against its corresponding C++ run and record platform differences. Keep shared source files with the example that uses them.

| Group | Sources | Status |
| --- | --- | --- |
| First ray | minimal | Demo and native example, deterministic random stream. The original host rand sequence varies by platform. |
| CPU | viewer, renderer, pt, raybundle, speedtest | viewer first frame compared at 1600 × 900 in native and browser tests. The browser targets FP_FAST_FMAF. Renderer compared all 6,089 bytes in the browser and native Rust. Raybundle compared all 640,000 initial pixels in the browser and native Rust against scalar C++. Camera persistence, pt and speedtest remain pending. |
| Custom geometry | custom, custom_double | Both initial frames compared pixel by pixel against the original Tick functions. Interactive keyboard timing differs. |
| Instancing | instancing, instancing_double, collide | Native and browser first frames compared with the upstream examples. Collision replay advances in discrete ticks. Long-run simulation parity pending. |
| Geometry | foliage, voxel | Opacity lookup implemented. Scene loading, material setup and voxels remain pending. |
| Scene loading | gltf, gltf_lib | Pending shared loader and material support. |
| Maintenance | optimizer, dobb_test | Explorer offers four reinsertion iterations. Full optimizer benchmark and oriented bounds pending. |
| GPU | minimal_gpu, gpu, gpu2, gpu_hair | minimal_gpu batch on WebGPU compared with the C++ host traversal. OpenCL comparison and the remaining examples are pending. |
| Hardware-specific | minimal_amd_hwrt, amd_hwrt, amd_hwrt_bvh8 | Pending native hardware validation. Track portable shader adaptations separately. |

## Downstream experiments

1. Compare builders in the ray explorer on identical Thingi10K inputs. Record build time, peak memory, closest-hit IDs, hit distances, shadow visibility and throughput with fixed cameras. Compare tie handling explicitly. A smaller tree alone does not establish a speedup.
2. MatterCAD's realistic renderer uses solidmesh-mesh. Start in solidmesh/crates/polygon-mesh/src/ray_tracer/flat_tree/build.rs by adapting TinyBVH's binary nodes to the existing four-way collapse. Preserve the 112-byte node, 40-byte triangle, four-triangle leaf limit, original face IDs, depth limit and conservative bounds. Retain the existing Rust and WGSL traversals as controls. Compare the same closest-hit, any-hit and rendered sample workloads in the SolidMesh GPU benchmark.
3. For a separate GPU experiment use agg-gui-wgpu's WgpuCustomRender hook to encode compute and blit on the existing device. Check storage capacity, workgroup limits and stack overflow. Keep CPU fallback, device-loss recovery and MatterCAD's scene pack cache. Time upload, dispatch and readback separately. WebGPU shader traversal and vendor-specific hardware ray traversal need distinct validation.
4. For CAD picking, compare transformed and clipped picks, bevel face identity and drop support in f64. Keep the existing Traceable interface and containment/iterator semantics.
5. SolidFEM's solidfem-bench/src/corpus/bvh.rs measures arbitrary triangle soup including non-manifold input. Before substituting a tree, reproduce empty input, filtered f64 nearest hits, squared point distance, overlap pair visitation, early exit and every original triangle ID. Compare corpus diagnostics and self-intersection counts. Leave solver code independent.

## Performance completion criteria

Measure both precisions in release mode on identical data and compiler targets. Compare construction, closest-hit and any-hit timings at one worker and at native parallelism. Record cold and steady-state costs where caches matter. Compare scalar paths first and optimized upstream defaults separately. Account for differences in layout, instruction selection, thread scheduling and allocation. Investigate reproducible regressions and document any remaining hardware or safe Rust constraint before claiming performance parity.

After packing the ARM bin bounds for vectorization, the 69,630-triangle bunny took 2.84 ms to build with ten Rust workers and 2.68 ms in upstream Bonsai on Apple Silicon. One worker took 9.12 ms and 6.74 ms respectively. Both matched hit fields and costs for 65,536 rays. These timings are workload-specific. The portable Rust implementation has a remaining speed gap. Parallel output uses the serial reference's node order. Scheduling-dependent C++ pool allocation order and other SIMD paths remain separate work.


The wide-tree benchmark times four-way then eight-way conversion on the same tree. Upstream can reorder an unordered input during its first conversion. Rust leaves the input unchanged. The first conversion includes that difference. On the same Apple Silicon host, specializing the slot search reduced single-worker eight-way conversion from 2.46 to 1.26 ms for f32 and 3.11 to 1.41 ms for f64. The corresponding C++ medians were 1.35 and 1.44 ms. At a ten-worker limit, f32 eight-way conversion took 1.39 ms against 1.12 ms. Only large independent layers parallelize in the Rust converter.

On the bunny midpoint hierarchy, four optimization iterations matched all C++ output node fields and the primitive permutation at one and ten workers. Skipping redundant compaction and refitting only changed ancestor paths after the first iteration reduced the ten-worker medians to 7.04 ms for f32 and 9.21 ms for f64. C++ took 5.42 and 6.82 ms respectively. The search runs in parallel. Applying the winning moves and refitting affected bounds still run serially.

The packed benchmark uses the same scalar binary builder for both languages to isolate traversal. On Apple Silicon the ARM release comparison originally differed in 24,131 f32 and 4,993 f64 BVH4 hits. Matching the exact fused operation order and highest-lane tie rule eliminated the observed differences. In a ten-worker run BVH4 closest-hit took 1.80 ms versus 1.19 ms in C++ for f32 and 1.77 ms versus 1.15 ms for f64. These local medians are diagnostic. Explicit SIMD throughput and comparable runs on x86 remain open.
