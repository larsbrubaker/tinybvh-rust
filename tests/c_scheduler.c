#include "tiny_bvh_c.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { N = 50000, V = N * 3 };
static _Alignas(16) float points[V][8];
static double pointsd[V][8];
static uint32_t faces[V];
static uint64_t facesd[V];

static void check(tbvh_result rc) {
    if (rc != TBVH_SUCCESS) {
        fprintf(stderr, "%s\n", tbvh_get_last_error());
        abort();
    }
}
static void emit(const void* p, size_t bytes) {
    if (fwrite(p, 1, bytes, stdout) != bytes) abort();
}
static void event(uint32_t n) { emit(&n, sizeof n); }
static void spawn(void (*job)(void*), const void* data, uint32_t size, void* user) {
    (void)size;
    (void)user;
    event(101);
    job((void*)data);
}
static void barrier(void* user) { (void)user; event(102); }
static void reverse(uint32_t n, void (*body)(uint32_t, void*), void* data, void* user) {
    (void)user;
    event(n);
    while (n) {
        event(--n);
        body(n, data);
    }
}
static void snapshot(tbvh_bvh* h, size_t word) {
    const void* data;
    size_t bytes;
    check(tbvh_get_buffer(h, TBVH_BUFFER_NODES, &data, &bytes));
    const size_t stride = 8 * word;
    if (bytes < 2 * stride || bytes % stride) abort();
    event(103);
    event((uint32_t)(bytes / stride));
    // Binary node words are min.xyz, leftFirst, max.xyz, triCount. Skip reserved node 1.
    emit(data, stride);
    emit((const unsigned char*)data + 2 * stride, bytes - 2 * stride);
    check(tbvh_get_buffer(h, TBVH_BUFFER_PRIM_INDICES, &data, &bytes));
    if (bytes != N * word) abort();
    emit(data, bytes);
}
#include "support/c_scheduled_alloc.h"
static void cases(int wide, int defer) {
    scheduled_pool pool = {0};
    tbvh_bvh *h = scheduled_handle(wide,&pool,-1,defer);
    tbvh_build_settings settings;
    tbvh_build_settings_default(&settings);
    for (int mode = 0; mode < 5; ++mode) {
        const int indexed = mode == 1 || mode == 4;
        settings.flags = mode == 2 ? 0 : TBVH_BUILD_THREADED;
        if (mode == 1 || mode == 2 || mode == 3) settings.flags |= TBVH_BUILD_FULL_SWEEP;
        check(tbvh_set_build_settings(h, &settings));
        const tbvh_quality quality = mode == 3 ? TBVH_QUALITY_QUICK : TBVH_QUALITY_DEFAULT;
        if (wide) {
            tbvh_geometryd g = {pointsd[0], V, sizeof pointsd[0], indexed ? facesd : NULL, N};
            check(tbvh_buildd(h, &g, quality));
        } else {
            tbvh_geometry g = {points[0], V, sizeof points[0], indexed ? faces : NULL, N};
            check(tbvh_build(h, &g, quality));
        }
        for (int j=0;j<2;++j) {
            const void *data;
            size_t bytes;
            check(tbvh_get_buffer(h,(tbvh_buffer)(2*j),&data,&bytes));
            if (data != pool.live[2+j]) abort();
        }
        snapshot(h, wide ? 8 : 4);
    }
    tbvh_destroy(h);
    if (pool.next != 26) abort();
    for (int i=0;i<pool.next;++i) if (pool.live[i]) abort();
    if (front || back) abort();
    if (defer) scheduled_failures(wide);
}
static void blocks(tbvh_bvh *h, tbvh_buffer which) {
    const void *data;
    size_t bytes;
    check(tbvh_get_buffer(h, which, &data, &bytes));
    event((uint32_t)bytes);
    emit(data, bytes);
}

static void conversion(tbvh_layout layout, const char *path) {
    tbvh_context ctx;
    tbvh_context_default(&ctx);
    ctx.parallel_for = reverse;
    tbvh_bvh *h;
    check(tbvh_create(layout, &ctx, &h));
    if (layout == TBVH_LAYOUT_BVH4_CPU_DOUBLE) check(tbvh_loadd(h, path, NULL));
    else check(tbvh_load(h, path, NULL));
    event(UINT32_MAX);
    blocks(h, TBVH_BUFFER_NODES);
    if (layout == TBVH_LAYOUT_BVH8_CWBVH) blocks(h, TBVH_BUFFER_TRIANGLES);
    tbvh_destroy(h);
}

// A worker can throw on the first subtree. Record the submitted loop size
// without depending on how many other jobs a pool might already have started.
static void failing_loop(uint32_t n, void (*body)(uint32_t, void*), void* data, void* user) {
    (void)user;
    event(n);
    while (n) body(--n, data);
}

static void rejected(tbvh_result code) {
    if (!code) abort();
    event(code);
    const char *msg = tbvh_get_last_error();
    emit(msg, strlen(msg) + 1);
}

static void deep(tbvh_layout layout, const char *path) {
    tbvh_context ctx;
    tbvh_context_default(&ctx);
    ctx.parallel_for = failing_loop;
    tbvh_bvh *h;
    check(tbvh_create(layout, &ctx, &h));
    tbvh_result result = tbvh_load(h, path, NULL);
    event(UINT32_MAX);
    rejected(result);
    event(tbvh_get_layout(h));
    tbvh_info info;
    rejected(tbvh_get_info(h, &info));
    rejected(tbvh_load(h, path, NULL));
    tbvh_destroy(h);
}

#include "support/c_presplit_alloc.h"
extern void wide_loads(const char *, const char *);
int main(int argc, char **argv) {
    if (argc != 6) abort();

    for (uint32_t j = 0; j < V; ++j) {
        const uint32_t i = j / 3, k = j % 3;
        pointsd[j][0] = points[j][0] = (i % 23) * 2 + (k == 1);
        pointsd[j][1] = points[j][1] = (i % 11) * 2 + (k == 2);
        pointsd[j][2] = points[j][2] = (i % 3) * 0.125f;
        facesd[j] = faces[j] = 3 * (N - 1 - i) + k;
    }
    for (int wide=0;wide<2;++wide) for (int defer=0;defer<2;++defer) cases(wide,defer);
    for (int wide=0;wide<2;++wide) presplit_cases(wide);
    for (int wide=0;wide<2;++wide) spatial_cases(wide);
    const tbvh_layout layouts[] = { TBVH_LAYOUT_BVH4_CPU, TBVH_LAYOUT_BVH8_CPU,
        TBVH_LAYOUT_BVH4_GPU, TBVH_LAYOUT_BVH8_CWBVH, TBVH_LAYOUT_BVH4_AMD_HW,
        TBVH_LAYOUT_CWBVH8_AMD_HW };
    for (int i = 1; i <= 4; i += 2) {
        for (size_t j = 0; j < sizeof layouts / sizeof layouts[0]; ++j)
            conversion(layouts[j], argv[i]);
        conversion(TBVH_LAYOUT_BVH4_CPU_DOUBLE, argv[i + 1]);
        wide_loads(argv[i], argv[i+1]);
    }
    deep(TBVH_LAYOUT_BVH4_CPU, argv[5]);
    deep(TBVH_LAYOUT_BVH4_GPU, argv[5]);
}
