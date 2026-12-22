#include "tiny_bvh_c.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Use the same record format as the C protocol suite without its global callback.
static tbvh_error_fn protocol_callback = NULL;
#include "support/c_inspect.h"

enum { N = 50000 };
static _Alignas(16) float mesh[3*N][8];
static double mesh64[3*N][4];
static uint32_t ids[3*N];
static uint64_t ids64[3*N];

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

// Each group of four shares bounds. This reaches the spawning threshold
// without paying for 50,000 separate leaves in every protocol variant.
int main(void) {
    const tbvh_layout layouts[] = {TBVH_LAYOUT_BVH, TBVH_LAYOUT_BVH4_CPU,
        TBVH_LAYOUT_BVH8_CPU, TBVH_LAYOUT_BVH_DOUBLE, TBVH_LAYOUT_BVH4_CPU_DOUBLE};
    for (int i = 0; i < N; ++i) for (int k = 0; k < 3; ++k) {
        const int j = 3*i + k, group = i / 4;
        mesh[j][0] = mesh64[j][0] = (group % 125) * 4 + (k == 1);
        mesh[j][1] = mesh64[j][1] = (group / 125) * 4 + (k == 2);
        mesh[j][2] = mesh64[j][2] = (group % 7) * 0.125;
        ids[j] = ids64[j] = 3*N-1-j;
    }
    for (unsigned l = 0; l < 5; ++l) {
        tbvh_context ctx;
        tbvh_context_default(&ctx);
        ctx.spawn = spawn;
        ctx.barrier = wait_jobs;
        ctx.parallel_for = reverse;
        tbvh_bvh* h = NULL;
        check(tbvh_create(layouts[l], &ctx, &h));
        tbvh_build_settings s;
        tbvh_build_settings_default(&s);
        const int spatial = l == 1 || l == 4;
        s.flags = TBVH_BUILD_THREADED | (spatial ? TBVH_BUILD_SPATIAL_SPLITS : 0);
        check(tbvh_set_build_settings(h, &s));
        const tbvh_quality quality = spatial ? TBVH_QUALITY_DEFAULT : TBVH_QUALITY_HIGH;
        tbvh_geometry g = {mesh[0], 3*N, sizeof(mesh[0]), spatial ? NULL : ids, N};
        tbvh_geometryd d = {mesh64[0], 3*N, sizeof(mesh64[0]), spatial ? NULL : ids64, N};
        printf("trace %d", layouts[l]);
        if (l < 3) check(tbvh_build(h, &g, quality));
        else check(tbvh_buildd(h, &d, quality));
        puts("");
        double cost;
        check(tbvh_get_sah_cost(h, &cost));
        fwrite(&cost, sizeof cost, 1, stdout);
        check_inspect(stdout, h);
        tbvh_destroy(h);
    }
}
