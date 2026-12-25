"""List public methods from the pinned scalar headers, counting overloads once per template."""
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
    while raw:
        node, end = decoder.raw_decode(raw)
        classes.update(records(node))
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
