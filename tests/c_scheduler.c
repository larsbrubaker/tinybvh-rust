#include "tiny_bvh_c.h"
#include <stdio.h>
#include <stdlib.h>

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
static void cases(int wide) {
    tbvh_bvh* h;
    tbvh_context ctx;
    tbvh_context_default(&ctx);
    ctx.spawn = spawn;
    ctx.barrier = barrier;
    ctx.parallel_for = reverse;
    check(tbvh_create(wide ? TBVH_LAYOUT_BVH_DOUBLE : TBVH_LAYOUT_BVH, &ctx, &h));
    // A handle owns a copy. Mutating the original hooks must have no effect.
    ctx.spawn = NULL;
    ctx.barrier = NULL;
    ctx.parallel_for = NULL;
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
        snapshot(h, wide ? 8 : 4);
    }
    tbvh_destroy(h);
}
int main(void) {
    for (uint32_t j = 0; j < V; ++j) {
        const uint32_t i = j / 3, k = j % 3;
        pointsd[j][0] = points[j][0] = (i % 23) * 2 + (k == 1);
        pointsd[j][1] = points[j][1] = (i % 11) * 2 + (k == 2);
        pointsd[j][2] = points[j][2] = (i % 3) * 0.125f;
        facesd[j] = faces[j] = 3 * (N - 1 - i) + k;
    }
    cases(0);
    cases(1);
}
