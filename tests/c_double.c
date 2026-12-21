// Reuse the upstream plain-C fixture, capturing individual fields before its
// comparison rounds double-precision distances to float.
#include "tiny_bvh_c.h"
#include <stdio.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static FILE* output;
#define EMIT(x) do { if (fwrite(&(x), sizeof(x), 1, output) != 1) abort(); } while (0)

// Serialize initialized fields individually, excluding alignment padding.
#define EMIT_RESULT(ray, shadow, cost) do { \
    EMIT(shadow); EMIT(cost); \
    EMIT((ray)->hit.t); EMIT((ray)->hit.u); EMIT((ray)->hit.v); \
    EMIT((ray)->hit.prim); EMIT((ray)->hit.inst); \
    if ((ray)->instIdx != 0) abort(); \
} while (0)

static int32_t record(const tbvh_bvh* tree, tbvh_rayd* ray)
{
    EMIT(ray->O);
    EMIT(ray->D);
    const int32_t shadow = tbvh_is_occludedd(tree, ray);
    const int32_t cost = tbvh_intersectd(tree, ray);
    EMIT_RESULT(ray, shadow, cost);
    return cost;
}

static int32_t record_single(const tbvh_bvh* tree, tbvh_ray* ray)
{
    const int32_t shadow = tbvh_is_occluded(tree, ray);
    const int32_t cost = tbvh_intersect(tree, ray);
    if (cost < 0) return cost; // unsupported AMD traversal is checked in test_layouts
    EMIT(ray->O);
    EMIT(ray->D);
    EMIT_RESULT(ray, shadow, cost);
    return cost;
}

static void emit_packet(const tbvh_ray* rays)
{
    for (int i = 0; i < 64; ++i) {
        EMIT(rays[i].O);
        EMIT(rays[i].D);
    }
}

static int32_t record_bundle(const tbvh_bvh* tree, tbvh_ray* rays)
{
    const int32_t cost = tbvh_intersect_bundle(tree, rays);
    if (cost < 0) return cost; // upstream also tests the unsupported BVH8 call
    emit_packet(rays);
    EMIT(cost);
    for (int i = 0; i < 64; ++i) {
        EMIT(rays[i].hit.t);
        EMIT(rays[i].hit.u);
        EMIT(rays[i].hit.v);
        EMIT(rays[i].hit.prim);
        EMIT(rays[i].hit.inst);
    }
    return cost;
}

static int32_t record_shadows(const tbvh_bvh* tree, tbvh_ray* rays, uint8_t* flags)
{
    emit_packet(rays);
    const int32_t cost = tbvh_is_occluded_bundle(tree, rays, flags);
    EMIT(cost);
    for (int i = 0; i < 64; ++i) EMIT(flags[i]);
    return cost;
}

static tbvh_result record_build(tbvh_bvh* tree, const tbvh_geometry* g, tbvh_quality quality)
{
    static int captured = 0;
    if (g && g->vertex_count == 120000 * 3 && !captured) {
        captured = 1;
        EMIT(g->vertex_count);
        for (uint32_t i = 0; i < g->vertex_count; ++i)
            for (int k = 0; k < 3; ++k) EMIT(g->vertices[4*i+k]);
    }
    return tbvh_build(tree, g, quality);
}

// Copy each successful upstream save before the next layout replaces it.
// The driver runs in a fresh, private working directory.
static tbvh_result record_save(const tbvh_bvh* tree, const char* name)
{
    // Keep the missing-directory test local. Never create a regular file
    // at /dev/full on systems without the Linux full device.
    struct stat device;
    if (!strcmp(name, "/nonexistent-dir/test.bvh")) name++;
    if (!strcmp(name, "/dev/full") &&
        (stat(name, &device) || !S_ISCHR(device.st_mode))) name = "missing/full";
    tbvh_result result = tbvh_save(tree, name);
    if (result != TBVH_SUCCESS) return result;
    FILE* src = fopen(name, "rb");
    if (!src || fseek(src, 0, SEEK_END)) abort();
    long size = ftell(src);
    if (size <= 0 || size > UINT32_MAX) abort();
    uint32_t len = (uint32_t)size;
    EMIT(len);
    rewind(src);
    unsigned char buf[8192];
    while (len) {
        size_t n = len < sizeof(buf) ? len : sizeof(buf);
        if (fread(buf, 1, n, src) != n || fwrite(buf, 1, n, output) != n) abort();
        len -= (uint32_t)n;
    }
    if (fclose(src)) abort();
    return result;
}
#define tbvh_save record_save
static tbvh_result fixture_create(tbvh_layout, const tbvh_context*, tbvh_bvh**);
#define tbvh_create fixture_create
#define tbvh_build record_build
static tbvh_result record_spheres(tbvh_bvh*, tbvh_aabb_fn, uint32_t);
#define tbvh_build_custom record_spheres
#define tbvh_intersect_bundle record_bundle
#define tbvh_is_occluded_bundle record_shadows
#define tbvh_intersect record_single
#define tbvh_intersectd record
#define main upstream_main
#include "tests/test_tiny_bvh_c.c"
#undef main
#undef tbvh_save
#undef tbvh_create
#undef tbvh_build
#undef tbvh_build_custom
#undef tbvh_intersect_bundle
#undef tbvh_is_occluded_bundle
#undef tbvh_intersectd
#undef tbvh_intersect

// The fixture counts allocations in plain long counters. Serialize only
// those hooks, since multiple builder workers can call them simultaneously.
static pthread_mutex_t counter_lock = PTHREAD_MUTEX_INITIALIZER;
static void* locked_alloc(size_t bytes, void* user)
{
    pthread_mutex_lock(&counter_lock);
    void* p = count_alloc(bytes, user);
    pthread_mutex_unlock(&counter_lock);
    return p;
}
static void locked_free(void* p, void* user)
{
    pthread_mutex_lock(&counter_lock);
    count_free(p, user);
    pthread_mutex_unlock(&counter_lock);
}
static tbvh_result fixture_create(tbvh_layout layout, const tbvh_context* ctx, tbvh_bvh** out)
{
    if (!ctx || ctx->alloc != count_alloc) return tbvh_create(layout, ctx, out);
    tbvh_context copy = *ctx;
    copy.alloc = locked_alloc;
    copy.release = locked_free;
    return tbvh_create(layout, &copy, out);
}

static tbvh_result record_spheres(tbvh_bvh* tree, tbvh_aabb_fn callback, uint32_t n)
{
    if (n != 64) abort();
    for (uint32_t i = 0; i < n; ++i) {
        EMIT(spheres[i].c);
        EMIT(spheres[i].r);
    }
    return tbvh_build_custom(tree, callback, n);
}

int main(int argc, char** argv)
{
    if (argc < 2 || !(output = fopen(argv[1], "wb"))) return 1;
    make_soup();
    make_indexed();
    make_rays();
    for (int i = 0; i < TRIS * 3; ++i)
        for (int j = 0; j < 3; ++j) EMIT(soup[4 * i + j]);
    test_double();
    test_refit();
    tbvh_config config;
    tbvh_get_config(&config);
    if (config.bundle_rays != 64) abort();
    test_tlas();
    test_bundle_bvh4();
    test_custom();
    // Preserve the upstream permutation of the indexed vertex array.
    for (int i = 0; i < TRIS * 3; ++i) {
        EMIT(iidx[i]);
        for (int j = 0; j < 3; ++j) EMIT(ivert[4 * i + j]);
    }
    test_layouts();
    test_context();
    test_save_load();
    if (argc == 3) test_threaded();
    tbvh_shutdown_thread_pool();
    return fclose(output) || failures;
}
