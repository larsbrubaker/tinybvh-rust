// The header's inline ABI gate asks a linked library for its configuration.
// Supply a different combination of incompatible fields on every call. No
// implementation object is linked into this header-only consumer.
#include "tiny_bvh_c.h"
#include <stdio.h>

#ifdef __cplusplus
#define ALIGNMENT alignof
#else
#define ALIGNMENT _Alignof
#endif

static uint32_t changed, delta;
static tbvh_config base;
void tbvh_get_config(tbvh_config *out) {
    *out = base;
    unsigned bit = 0;
#define CHANGE(field) if (changed & (1u << bit++)) out->field ^= delta
    CHANGE(api_version);
    CHANGE(version_major);
    CHANGE(version_minor);
    CHANGE(version_sub);
    CHANGE(cache_version);
    CHANGE(simd);
    CHANGE(features);
    CHANGE(bvh_bins);
    CHANGE(hq_bins_default);
    CHANGE(hq_bins_max);
    CHANGE(bundle_rays);
    CHANGE(stack_size);
    CHANGE(sizeof_ray);
    CHANGE(sizeof_rayd);
    CHANGE(sizeof_instance);
    CHANGE(sizeof_instanced);
    CHANGE(sizeof_context);
    CHANGE(sizeof_build_settings);
#undef CHANGE
}

#define RECORD(T) printf("%zu %zu\n", sizeof(T), (size_t)ALIGNMENT(T))
#define FIELD(T, name) printf("%zu %zu\n", offsetof(T, name), sizeof(((T *)0)->name))
#define VALUE(key) printf("%u\n", (unsigned)TBVH_##key)

int main(void) {
    RECORD(tbvh_config);
#define CONFIG(name) FIELD(tbvh_config, name)
    CONFIG(api_version);
    CONFIG(version_major);
    CONFIG(version_minor);
    CONFIG(version_sub);
    CONFIG(cache_version);
    CONFIG(simd);
    CONFIG(features);
    CONFIG(bvh_bins);
    CONFIG(hq_bins_default);
    CONFIG(hq_bins_max);
    CONFIG(bundle_rays);
    CONFIG(stack_size);
    CONFIG(sizeof_ray);
    CONFIG(sizeof_rayd);
    CONFIG(sizeof_instance);
    CONFIG(sizeof_instanced);
    CONFIG(sizeof_context);
    CONFIG(sizeof_build_settings);
    RECORD(tbvh_build_settings);
#define SETTING(name) FIELD(tbvh_build_settings, name)
    SETTING(struct_size);
    SETTING(flags);
    SETTING(min_spatial_overlap);
    SETTING(presplit_factor);
    SETTING(bonsai_grid_prims);
    SETTING(bonsai_prune_factor);
    SETTING(bonsai_top_tree);
    SETTING(optimize_iterations);
    SETTING(c_int);
    SETTING(c_trav);
    SETTING(hq_bins);
    SETTING(hq_leaf_prims);
    RECORD(tbvh_info);
#define INFO(name) FIELD(tbvh_info, name)
    INFO(layout);
    INFO(flags);
    INFO(prim_count);
    INFO(index_count);
    INFO(node_count);
    INFO(aabb_min);
    INFO(aabb_max);

    RECORD(tbvh_layout);
    VALUE(LAYOUT_BVH); VALUE(LAYOUT_BVH_GPU); VALUE(LAYOUT_BVH4_CPU);
    VALUE(LAYOUT_BVH4_GPU); VALUE(LAYOUT_BVH8_CPU); VALUE(LAYOUT_BVH8_CWBVH);
    VALUE(LAYOUT_BVH4_AMD_HW); VALUE(LAYOUT_CWBVH8_AMD_HW); VALUE(LAYOUT_BVH_DOBB);
    VALUE(LAYOUT_BVH_DOUBLE); VALUE(LAYOUT_BVH4_CPU_DOUBLE);
    RECORD(tbvh_result);
    VALUE(SUCCESS); VALUE(ERROR_INVALID_ARGUMENT); VALUE(ERROR_INVALID_HANDLE);
    VALUE(ERROR_UNSUPPORTED); VALUE(ERROR_WRONG_PRECISION); VALUE(ERROR_NOT_BUILT);
    VALUE(ERROR_NOT_REFITTABLE); VALUE(ERROR_OUT_OF_MEMORY); VALUE(ERROR_IO);
    VALUE(ERROR_FATAL); VALUE(ERROR_INTERNAL);
    RECORD(tbvh_quality);
    VALUE(QUALITY_DEFAULT); VALUE(QUALITY_HIGH); VALUE(QUALITY_QUICK);
    RECORD(tbvh_buffer);
    VALUE(BUFFER_NODES); VALUE(BUFFER_TRIANGLES); VALUE(BUFFER_PRIM_INDICES);
    RECORD(tbvh_bonsai_top);
    VALUE(BONSAI_TOP_BINNED); VALUE(BONSAI_TOP_FULLSWEEP);
    VALUE(BONSAI_TOP_HPLOC); VALUE(BONSAI_TOP_CHEAPEST);
    VALUE(BUILD_PRESPLIT); VALUE(BUILD_SPATIAL_SPLITS); VALUE(BUILD_SPATIAL_SKIP_SMALLEST);
    VALUE(BUILD_PRESPLIT_POST_PASS); VALUE(BUILD_FULL_SWEEP); VALUE(BUILD_BINNED);
    VALUE(BUILD_HPLOC); VALUE(BUILD_KEEP_SPLITTING); VALUE(BUILD_POST_OPTIMIZE);
    VALUE(BUILD_USE_SIMD); VALUE(BUILD_THREADED); VALUE(BUILD_DISCARD_INTERMEDIATES);
    VALUE(BUILD_MINIMIZE_MEM_USE); VALUE(BUILD_HQ_ODD_EVEN);
    VALUE(INFO_BUILT); VALUE(INFO_REFITTABLE); VALUE(INFO_TLAS);
    VALUE(INFO_INDEXED); VALUE(INFO_CUSTOM); VALUE(INFO_DOUBLE);
    VALUE(SIMD_SSE); VALUE(SIMD_AVX); VALUE(SIMD_AVX2); VALUE(SIMD_NEON);
    VALUE(FEATURE_DOUBLE); VALUE(FEATURE_THREADED_BUILDS); VALUE(FEATURE_BUILTIN_POOL);
    VALUE(FEATURE_INDEXED); VALUE(FEATURE_CUSTOM_GEOMETRY); VALUE(FEATURE_RECOVERABLE_ERRORS);

    base.api_version = TBVH_C_API_VERSION;
    base.sizeof_ray = sizeof(tbvh_ray);
    base.sizeof_rayd = sizeof(tbvh_rayd);
    base.sizeof_instance = sizeof(tbvh_instance);
    base.sizeof_instanced = sizeof(tbvh_instanced);
    base.sizeof_context = sizeof(tbvh_context);
    base.sizeof_build_settings = sizeof(tbvh_build_settings);
    delta = UINT32_MAX;
    for (changed = 0; changed < (1u << 18); changed++)
        putchar(tbvh_abi_ok() ? '1' : '0');
    for (unsigned field = 0; field < 18; ++field) {
        changed = 1u << field;
        for (unsigned bit = 0; bit < 32; ++bit) {
            delta = UINT32_C(1) << bit;
            putchar(tbvh_abi_ok() ? '1' : '0');
        }
    }
    return ferror(stdout) != 0;
}
