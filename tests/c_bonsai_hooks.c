#include "tiny_bvh_c.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Use the same record format as the C protocol suite without its global callback.
static tbvh_error_fn protocol_callback = NULL;
#include "support/c_inspect.h"

enum { N = 50013 };
static _Alignas(16) float mesh[3*N][8];
static uint32_t ids[3*N];

static void spawn(void (*fn)(void*), const void* payload, uint32_t size, void* user) {
    (void)user;
    printf(" S");
    void* copy = malloc(size);
    if (!copy) abort();
    memcpy(copy, payload, size);
    fn(copy);
    free(copy);
}
static void wait_jobs(void* user) { (void)user; printf(" B"); }
static void reverse(uint32_t n, void (*fn)(uint32_t,void*), void* payload, void* user) {
    (void)user;
    printf(" P%u", n);
    while (n) fn(--n, payload);
}
static void check(tbvh_result code) {
    if (code != TBVH_SUCCESS) {
        fprintf(stderr, "%s\n", tbvh_get_last_error());
        exit(1);
    }
}

static void build(tbvh_layout layout, uint32_t n, uint32_t extra_flags, int loops, uint32_t grid, tbvh_bonsai_top top) {
    for (uint32_t i = 0; i < n; ++i) for (uint32_t k = 0; k < 3; ++k) {
        const uint32_t j = 3*i + k;
        // Long triangles receive a nonzero presplit budget.
        const uint32_t width = i % 101 == 0 ? 64 : 1 + i % 5;
        mesh[j][0] = (i % 251) * 4 + (k == 1 ? width : 0);
        mesh[j][1] = (i / 251) * 4 + (k == 2 ? 2 : 0);
        mesh[j][2] = (i % 17) * 0.125 + (k == 2 ? 0.25 : 0);
        ids[j] = 3*n-1-j;
    }
    tbvh_context ctx;
    tbvh_context_default(&ctx);
    ctx.spawn = spawn;
    ctx.barrier = wait_jobs;
    ctx.parallel_for = loops ? reverse : NULL;
    tbvh_bvh* h = NULL;
    check(tbvh_create(layout, &ctx, &h));
    tbvh_build_settings s;
    tbvh_build_settings_default(&s);
    s.flags = TBVH_BUILD_USE_SIMD | TBVH_BUILD_THREADED | extra_flags;
    s.bonsai_grid_prims = grid;
    s.bonsai_top_tree = top;
    s.presplit_factor = 0.25f;
    check(tbvh_set_build_settings(h, &s));
    tbvh_geometry g = {mesh[0], 3*n, sizeof(mesh[0]), ids, n};
    printf("trace %d %u %u", layout, n, extra_flags);
    check(tbvh_build(h, &g, TBVH_QUALITY_DEFAULT));
    puts("");
    double cost;
    check(tbvh_get_sah_cost(h, &cost));
    fwrite(&cost, sizeof cost, 1, stdout);
    check_inspect(stdout, h);
    tbvh_destroy(h);
}

int main(void) {
    build(TBVH_LAYOUT_BVH, 49999, 0, 1, 256, TBVH_BONSAI_TOP_BINNED);
    build(TBVH_LAYOUT_BVH, 50000, 0, 1, 256, TBVH_BONSAI_TOP_BINNED);
    build(TBVH_LAYOUT_BVH, N, TBVH_BUILD_PRESPLIT, 1, 20000, TBVH_BONSAI_TOP_FULLSWEEP);
    build(TBVH_LAYOUT_BVH, N, 0, 0, 20000, TBVH_BONSAI_TOP_BINNED);
    build(TBVH_LAYOUT_BVH4_CPU, N, 0, 1, 512, TBVH_BONSAI_TOP_HPLOC);
    build(TBVH_LAYOUT_BVH8_CPU, N, TBVH_BUILD_PRESPLIT, 1, 512, TBVH_BONSAI_TOP_CHEAPEST);
    build(TBVH_LAYOUT_BVH, N, TBVH_BUILD_SPATIAL_SPLITS, 1, 256, TBVH_BONSAI_TOP_BINNED);
    build(TBVH_LAYOUT_BVH, 50000, TBVH_BUILD_SPATIAL_SPLITS, 0, 256, TBVH_BONSAI_TOP_FULLSWEEP);
    build(TBVH_LAYOUT_BVH4_CPU, N, TBVH_BUILD_SPATIAL_SPLITS, 0, 256, TBVH_BONSAI_TOP_HPLOC);
    build(TBVH_LAYOUT_BVH8_CPU, N, TBVH_BUILD_SPATIAL_SPLITS, 1, 256, TBVH_BONSAI_TOP_CHEAPEST);
}
