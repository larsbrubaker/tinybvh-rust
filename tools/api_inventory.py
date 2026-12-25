"""Inventory methods, namespace functions and C entry points of the pinned scalar headers."""
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "cpp-reference"
# Each row gives a starting point for review, not a completeness assertion.
AREAS = {
    "Ray": ("ray", "parity"),
    "BVHBase": ("geometry", "parity"),
    "BVH": ("tree", "parity"),
    "BVH_Verbose": ("verbose", "verbose"),
    "MBVH": ("wide", "wide"),
    "BVH_GPU": ("gpu", "gpu"),
    "BVH4_GPU": ("gpu4", "gpu"),
    "BVH4_AMD_HW": ("amd4", "gpu"),
    "CWBVH8_AMD_HW": ("amd8", "gpu"),
    "BVH4_CPU": ("cpu", "simd_reference"),
    "BVH8_CPU": ("cpu", "simd_reference"),
    "BVHTri4Leaf": ("cpu_leaf", "tri4"),
    "BVH8_CWBVH": ("cwbvh", "gpu"),
    "DOBB_LUT": ("dobb/lut", "dobb"),
    "BVH_DOBB": ("dobb/mod", "dobb"),
    "BLASInstance": ("instance", "transforms"),
    "BVHBase::Fragment": ("fragment", "fragment"),
    "BVH::BVHNode": ("sphere", "node_records"),
    "BVH_GPU::BVHNode": ("gpu", "node_records"),
    "BVH_Verbose::BVHNode": ("verbose", "node_records"),
    "MBVH::MBVHNode": ("wide", "node_records"),
    "BVH_DOBB::BVHNode": ("dobb/mod", "node_records"),
    "VoxelSet": ("voxel", "custom"),
}


C_GROUPS = [
    ("Errors", "result_string get_last_error set_error_callback",
     "[Diagnostics](src/c_api.rs) and [C comparisons](tests/support/c_handle.rs) cover result strings, callback ordering, thread-local messages and success after failure. [Cache errors](tests/support/c_error_bytes.rs) check raw diagnostic bytes through the truncation boundary. [Discard tests](tests/support/c_discard.h) compare fatal errors and subsequent invalid-handle results. [TLAS allocation failures](tests/support/c_tlas_alloc.rs) check rollback and retry. [Binary builds](tests/support/c_build_alloc.rs) check failed node, permutation and fragment requests on creation and growth. [Scheduler comparisons](tests/support/c_scheduled_alloc.rs) cover the node counter and nine full sweep requests. [Presplit and H-PLOC comparisons](tests/support/c_presplit_alloc.rs) cover 32 refusals. The same fixture checks 24 spatial refusals through parallel compaction. [Binned SIMD comparisons](tests/support/c_simd_alloc.rs) cover the input pools, counter, presplitting and AVX scratch. [Regular Bonsai](tests/support/c_bonsai_alloc.h) covers all four top-tree choices with serial and scheduled builds. Bonsai HQ covers the single-cell fallback, partition jobs, packed index replacement and top trees. [Binary GPU builds and optimization](tests/support/c_gpu_alloc.rs) compare 42 refusals and buffer reuse. [Binary optimization](tests/support/c_optimizer_alloc.rs) covers 96 refusals across both precisions. Other converted layouts and additional scratch remain open."),
    ("Configuration", "layout_supported get_config shutdown_thread_pool abi_ok",
     "[Config](src/c_api/config.rs) reports the reference fields. [ABI tests](tests/support/c_config.rs) compare layout support, sizes and version checks. [Pool tests](tests/build_pool.rs) compare nested jobs, barriers and full sweeps before and after shutdown."),
    ("Ray setup", "safe_rcp safe_rcpd ray_set_dir rayd_set_dir ray_init rayd_init",
     "[Ray](src/ray.rs) and [axis cases](tests/axis.rs). The [C driver](tests/support/c_ray_records.h) checks both [aligned records](src/c_api/ray_records.rs), direction setters, payloads and 18,428 reciprocal inputs per kernel. [Packet errors](tests/support/c_invalid_bundle.rs) check the state returned on partial failure."),
    ("Instances", "instance_init instanced_init build_tlas build_tlasd",
     "[Instance](src/instance.rs), [transform checks](tests/transforms.rs) and TLAS comparisons for [double](tests/support/c_tlas_protocol.rs) and [single](tests/support/c_single_tlas.rs) handles. [Nested instances](tests/support/c_nested.rs) compare masks and instance IDs across two levels. [Active ID tests](tests/support/c_inst_idx.rs) distinguish the input instance from the prior hit. [Threaded bounds checks](tests/c_bounds_hooks.rs) compare instance layouts, initial bytes, pool sizes and scheduling. [Refusal tests](tests/support/c_bounds_storage.rs) check failed reservations before placement updates. [Threaded refusal comparisons](tests/support/c_bounds_refusal.rs) check all placements and diagnostics through counter failure. [Bounds tests](tests/tlas_storage.rs) cover missing callbacks and masked instances."),
    ("Lifetime", "context_default create destroy get_layout",
     "[Creation](tests/c_scheduler.rs) copies scheduler hooks. [Allocator tests](tests/support/c_create_alloc.rs) compare creation failures, BLAS list replacement and release order through destruction. [Storage checks](tests/c_allocation.rs) cover short buffers."),
    ("Settings", "build_settings_default set_build_settings get_build_settings",
     "[BuildSettings](src/lib.rs) and [configured builds](src/settings.rs). [Protocol settings](tests/support/c_settings.rs) check defaults, invalid records and all flag combinations."),
    ("Build", "build buildd build_custom set_custom_geometry build_aabbs",
     "[Geometry](src/geometry.rs), [bounds](tests/bounds.rs) and C custom geometry fixtures. [SingleHandle](src/c_api/single.rs) and [DoubleHandle](src/c_api/handle.rs) accept triangle, indexed and strided inputs across all eleven layouts. [Custom handle comparisons](tests/support/c_single_custom.rs) cover callback changes, bounds builds and instancing. [Scheduled layout builds](tests/c_layout_hooks.rs) compare callback order and buffer contents."),
    ("Maintenance", "refit optimize",
     "[Single](tests/support/c_single_maintenance.rs) and [double](tests/support/c_maintenance.rs) tests compare refit and optimization with default and explicit iteration counts. [GPU and DOBB tests](tests/support/c_gpu_layouts.rs) check optimization and rejected edits. The [verbose tests](tests/verbose.rs) check the intermediate edits."),
    ("Traversal", "intersect intersectd is_occluded is_occludedd intersect_bundle is_occluded_bundle",
     "[C ray and packet comparisons](tests/c_double.rs). [Double queries](tests/support/c_handle.rs) compare both double layouts, including empty handles. [Single queries](tests/support/c_single_build.rs) cover BVH2, CPU4 and CPU8. [GPU and DOBB queries](tests/support/c_gpu_layouts.rs) include AMD host traversal errors. [Invalid rays](tests/support/c_invalid_ray.rs) and [invalid bundles](tests/support/c_invalid_bundle.rs) compare diagnostics, recovery and output fields. [Bundle errors](tests/support/c_single_discard.rs) include discarded and invalid trees."),
    ("Inspection", "get_info get_sah_cost get_buffer",
     "[Double views](src/c_api/inspection.rs) borrow node and index slices. [Inspection tests](tests/support/c_inspect.rs) check flags, counts, bounds, buffer bytes and errors. [Single views](tests/support/c_single_inspect.rs) cover the three CPU layouts. [GPU and DOBB snapshots](tests/support/c_gpu_layouts.rs) check the other six."),
    ("Cache", "save load loadd",
     "[Cache comparisons](tests/cache.rs) and file exchange through [single](tests/support/c_single_cache.rs) and [double](tests/support/c_cache_protocol.rs) CPU handles include external geometry, conversions and failed loads. [Binary cache allocation](tests/support/c_cache_alloc.rs) covers repeated loads and 22 refusals at both widths. [Native packed cache allocation](tests/support/c_packed_alloc.rs) checks seven layouts and eight refusals. [Wide conversions](tests/support/c_wide_convert.rs) compare caller storage, parallel callbacks, packed bytes and allocation failures across seven CPU and GPU layouts. [Binary GPU conversion](tests/support/c_gpu_convert.rs) checks 15 refusals and buffer reuse after loading. [GPU file exchange](tests/support/c_gpu_cache.rs) checks five conversions from BVH2 and four native formats. [Unsupported operations](tests/support/c_gpu_layouts.rs) include DOBB save and load."),
]


# Only declarations visible to a scalar consumer of tiny_bvh.h. Walk
# namespaces, never bodies, records, or instantiated template children.
def namespace_functions(node, prefix=""):
    if node["kind"] != "NamespaceDecl" or (not prefix and node.get("name") != "tinybvh"):
        return
    for child in node.get("inner", []):
        if child["kind"] == "NamespaceDecl":
            yield from namespace_functions(child, prefix + child.get("name", "") + "::")
        elif child["kind"] in {"FunctionDecl", "FunctionTemplateDecl"} and not child.get("isImplicit"):
            yield prefix + child["name"]


FREE_GROUPS = [
    ("Storage", "malloc64 free64 tinybvh_swap tinybvh_move",
     "Rust uses owned values, slices and moves. [Caller allocation](src/c_api/allocation.rs) covers typed requests. Raw allocation and pointer ownership differ."),
    ("Diagnostics", "tinybvh_set_fatal_error_handler tinybvh_fatal_error",
     "[C protocol errors](src/c_api.rs) report recoverable failures. Direct upstream fatal-handler installation and termination need separate review."),
    ("Bit casts and lanes", "tinybvh_bitcast tinybvh_as_float tinybvh_as_uint tinybvh_as_int tinybvh_getlane_f tinybvh_setlane_f tinybvh_getlane_d tinybvh_getlane_u tinybvh_setlane_u",
     "[Direct comparisons](tests/support/free_lanes.rs) exercise signed and unsigned casts, native 32-bit reads and writes, 64-bit reads, and guard bytes on unaligned slices. Rust uses typed bit and byte conversions for the tested bitcast pairs."),
    ("Numeric helpers", "tinybvh_min tinybvh_max tinybvh_clamp tinybvh_sqrf tinybvh_round tinybvh_halfarea tinybvh_maxdim",
     "[Math helpers](src/math.rs) and [direct comparisons](tests/support/free_vectors.rs) cover operand selection, integer bounds, the empty extent sentinel, dominant axes, squaring and rounding."),
    ("Classification", "tinybvh_isfinite tinybvh_isnan",
     "[Direct checks](tests/support/free_vectors.rs) compare Rust is_finite and is_nan with both C++ precisions, including signed quiet NaNs and subnormals."),
    ("Reciprocals and slabs", "tinybvh_safercp tinybvh_rcp tinybvh_fma tinybvh_intersect_aabb",
     "[Ray operations](src/ray.rs) and [slab endpoints](tests/free_math.rs) cover both vector reciprocals and intersection limits. [Scalar comparisons](tests/support/c_ray_records.rs) sweep both widths. [Multiply-add checks](tests/support/free_operators.h) probe contraction independently for each precision before comparing output words."),
    ("Vectors", "tinybvh_dot tinybvh_cross tinybvh_length tinybvh_normalize",
     "[Direct checks](tests/support/free_vectors.rs) compare single-precision dot products in 2, 3 and 4 dimensions, double-precision dot products in 3 dimensions and both widths of cross, length and normalization."),
    ("Vector operators", "operator+ operator- operator* operator/ operator+= operator*=",
     "[Operator comparisons](tests/support/free_operators.rs) exercise all 37 overloads via [array helpers](src/math.rs), including both operand orders, assignments and [XYZ addition preserving W](src/single.rs)."),
    ("Transforms", "tinybvh_transform_point tinybvh_transform_vector",
     "[Instance code](src/instance.rs) shares [point and vector helpers](src/math.rs). [C++ comparisons](tests/support/free_vectors.h) exercise both matrix types and the double pointer overloads."),
    ("Scheduling", "tinybvh_builtin_spawn tinybvh_builtin_barrier tinybvh_builtin_parallel_for tinybvh_shutdown_builtin_pool tinybvh_spawn tinybvh_barrier tinybvh_parallel_for",
     "[Pool tests](tests/build_pool.rs) and [context comparisons](tests/context.rs) exercise worker and caller hooks."),
    ("Internal subtree callbacks", "impl::BVHBuildAVXSubtree impl::BVHBuildNEONSubtree",
     "[SIMD construction](tests/simd_context.rs) compares the scheduled builds. These are forward declarations in the scalar pass."),
    ("Internal opacity helpers", "impl::tinybvh_opmap_index impl::tinybvh_opmap_opaque",
     "[Scalar comparisons](src/opacity_test.rs) sample boundary indices for every supported resolution and check bit selection through resolution 256. [Word addressing](src/opacity_bits.rs) is verified separately. [Four-lane indices](tests/opacity.cpp) and [packed ray tests](tests/support/simd_opacity.rs) compare native kernels on supported hosts. Run the AVX2 cases on x86 hardware."),
]


def free_table(counts):
    yield "### Namespace functions and operators"
    yield ""
    yield (f"The scalar header declares **{sum(counts.values())} functions and operators "
           f"under {len(counts)} names**, including declarations in `tinybvh::impl`. "
           "The links identify relevant behavior. They do not establish standalone parity for every overload.")
    yield ""
    yield "| Area | Declarations | Names and overload counts | Review notes |"
    yield "| --- | ---: | --- | --- |"
    remaining = dict(counts)
    for label, group, notes in FREE_GROUPS:
        names = group.split()
        terms = []
        total = 0
        for name in names:
            n = remaining.pop(name, 0)
            if not n:
                raise SystemExit(f"Missing or duplicate namespace function in review groups: {name}")
            total += n
            terms.append(f"`{name}`" + (f" ×{n}" if n > 1 else ""))
        yield f"| {label} | {total} | {', '.join(terms)} | {notes} |"
    if remaining:
        raise SystemExit(f"Review new namespace functions: {sorted(remaining)}")
    yield ""


def records(node):
    if node["kind"] in {"NamespaceDecl", "ClassTemplateDecl"}:
        for child in node.get("inner", []):
            yield from records(child)
    if node["kind"] != "CXXRecordDecl" or not node.get("completeDefinition"):
        return
    public = node["tagUsed"] == "struct"
    methods = Counter()
    for child in node.get("inner", []):
        if child["kind"] == "AccessSpecDecl":
            public = child["access"] == "public"
        if public and child["kind"] in {"CXXRecordDecl", "ClassTemplateDecl"}:
            for name, nested in records(child):
                yield node["name"] + "::" + name, nested
        if (public and child["kind"] in {"CXXMethodDecl", "FunctionTemplateDecl"}
                and not child.get("isImplicit")):
            methods[child["name"], bool(child.get("explicitlyDeleted"))] += 1
    if {name for name, _ in methods} - {"operator[]", "operator+="}:
        yield node["name"], methods


def example_inventory():
    programs, helpers = [], []
    for path in sorted((REF / "examples").glob("tiny_bvh_*.cpp")):
        # Fenster supplies main for examples defining an Init callback.
        target = programs if re.search(r"^(?:int main|void Init)\s*\(", path.read_text(), re.M) else helpers
        target.append(path.stem[len("tiny_bvh_"):])
    if not programs or helpers != ["gltf_lib"]:
        raise SystemExit(f"Review example entry points and helper files {helpers}")
    yield "### Upstream examples"
    yield ""
    yield (f"The pin contains {len(programs)} programs and one supporting translation unit "
           "(`tiny_bvh_gltf_lib.cpp`). See the [coverage table](PORTING_PLAN.md#upstream-examples) "
           "for tested inputs and remaining work.")
    yield ""
    pin = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REF, text=True).strip()
    base = f"https://github.com/jbikker/tinybvh/blob/{pin}/examples"
    yield ", ".join(f"[`{name}`]({base}/tiny_bvh_{name}.cpp)" for name in programs)


def inventory():
    # The filter emits adjacent JSON documents for reopened namespaces.
    raw = subprocess.check_output([
        "clang++", "-std=c++17", "-DTINYBVH_NO_SIMD", "-x", "c++", "-fsyntax-only",
        "-Xclang", "-ast-dump=json", "-Xclang", "-ast-dump-filter=tinybvh", "tiny_bvh.h",
    ], text=True, cwd=REF).strip()
    decoder = json.JSONDecoder()
    classes = {}
    free = Counter()
    while raw:
        node, end = decoder.raw_decode(raw)
        classes.update(records(node))
        free.update(namespace_functions(node))
        raw = raw[end:].lstrip()
    if classes.keys() != AREAS.keys():
        raise SystemExit(f"Review changed records: {classes.keys() ^ AREAS.keys()}")
    functions = re.findall(r"^TBVH_(?:API|INLINE) [^\n(]*?\b(tbvh_\w+)\s*\(",
                           (REF / "tiny_bvh_c.h").read_text(), re.M)
    if not functions:
        raise SystemExit("No C declarations found")
    count = sum(sum(group.values()) for group in classes.values())
    yield f"**{count} public C++ method declarations across {len(classes)} types and {len(functions)} C functions.**"
    yield ""
    deleted = sum(n for group in classes.values() for (_, removed), n in group.items() if removed)
    if deleted:
        yield (f"The declaration count includes {deleted} explicitly deleted operations. "
               "The table marks them as deleted because C++ callers cannot use them.")
        yield ""
    yield "| Upstream type | Declarations | Rust source | Test entry point | Methods and overload counts |"
    yield "| --- | ---: | --- | --- | --- |"
    for name, (source, test) in AREAS.items():
        group = classes[name]
        names = ", ".join(
            f"`{key}`" + (f" ×{n}" if n > 1 else "") + (" (deleted)" if removed else "")
            for (key, removed), n in group.items()
        )
        yield (f"| `{name}` | {sum(group.values())} | [{source}](src/{source}.rs) "
               f"| [{test}](tests/{test}.rs) | {names} |")
    yield ""
    yield from free_table(free)
    yield "### C entry points"
    yield ""
    remaining = Counter(functions)
    yield "| Area | Functions | Evidence and outstanding checks |"
    yield "| --- | --- | --- |"
    for label, suffixes, notes in C_GROUPS:
        names = ["tbvh_" + suffix for suffix in suffixes.split()]
        remaining.subtract(names)
        yield f"| {label} | " + ", ".join(f"`{name}`" for name in names) + f" | {notes} |"
    if any(remaining.values()):
        raise SystemExit(f"Review changed C declarations: {+remaining}, {-remaining}")

    yield ""
    yield from example_inventory()


if __name__ == "__main__":
    path = ROOT / "API_INVENTORY.md"
    before, marker, _ = path.read_text().partition("<!-- generated -->")
    if not marker:
        raise SystemExit("Missing inventory marker")
    updated = before + marker + "\n\n" + "\n".join(inventory()) + "\n"
    if sys.argv[1:] == ["--check"]:
        if updated != path.read_text():
            raise SystemExit("Review upstream changes and rerun python3 tools/api_inventory.py")
    elif not sys.argv[1:]:
        path.write_text(updated)
    else:
        raise SystemExit("usage: python3 tools/api_inventory.py [--check]")
