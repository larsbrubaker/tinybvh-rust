#include "tiny_bvh_c.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// Use the same record format as the C protocol suite without its global callback.
static tbvh_error_fn protocol_callback = NULL;
#include "support/c_inspect.h"

enum { N = 50000 };
static _Alignas(16) float mesh[3*N][4];
static double mesh64[3*N][3];

static void spawn(void (*fn)(void*), const void* payload, uint32_t size, void* user) {
    printf(" S");
    void* copy = malloc(size);
    if (!copy) abort();
    memcpy(copy, payload, size);
    fn(copy);
    free(copy);
}
static void wait_jobs(void* user) { printf(" B"); }
static void reverse(uint32_t n, void (*fn)(uint32_t,void*), void* payload, void* user) {
    printf(" P%u", n);
    while (n) fn(--n, payload);
}
static void check(tbvh_result code) {
    if (code != TBVH_SUCCESS) {
        fprintf(stderr, "%s\n", tbvh_get_last_error());
        exit(1);
    }
}
static void status(tbvh_result code) {
    const char* diagnostic = tbvh_get_last_error();
    printf("%d ", code);
    fwrite(diagnostic, 1, strlen(diagnostic) + 1, stdout);
}

// Equal-cost full sweep cuts peel off one primitive per level inside each
// 500-primitive group. The binary build succeeds, then wide conversion fails.
extern void capture_pool_failure(void);
static void deep_conversion(tbvh_geometry* g, int builtin) {
    for (int i = 0; i < N; ++i) for (int k = 0; k < 3; ++k) {
        mesh[3*i+k][0] = (i % 100)*4 + (k == 1);
        mesh[3*i+k][1] = k == 2;
    }
    tbvh_context ctx;
    tbvh_context_default(&ctx);
    ctx.spawn = spawn;
    ctx.barrier = wait_jobs;
    ctx.parallel_for = reverse;
    tbvh_bvh* h = NULL;
    if (builtin) capture_pool_failure();
    check(tbvh_create(TBVH_LAYOUT_BVH4_CPU, builtin ? NULL : &ctx, &h));
    tbvh_build_settings s;
    tbvh_build_settings_default(&s);
    s.flags = TBVH_BUILD_THREADED | TBVH_BUILD_FULL_SWEEP;
    check(tbvh_set_build_settings(h, &s));
    printf("deep");
    tbvh_result result = tbvh_build(h, g, TBVH_QUALITY_DEFAULT);
    puts("");
    status(result);
    printf("%d ", tbvh_get_layout(h));
    tbvh_info info;
    status(tbvh_get_info(h, &info));
    status(tbvh_build(h, g, TBVH_QUALITY_DEFAULT));
    tbvh_destroy(h);
}
#include "support/c_gpu_alloc.h"
int main(int argc, char** argv) {
    for (int i = 0; i < N; ++i) for (int k = 0; k < 3; ++k) {
        const int j = 3*i + k;
        mesh[j][0] = mesh64[j][0] = (i % 500) * 4 + (k == 1);
        mesh[j][1] = mesh64[j][1] = (i / 500) * 4 + (k == 2);
    }
    tbvh_geometry g = {&mesh[0][0], 3*N, 0, NULL, N};
    if (argc == 2) { deep_conversion(&g, 1); return 1; }
    tbvh_geometryd d = {&mesh64[0][0], 3*N, 0, NULL, N};
    tbvh_layout layouts[] = {
        TBVH_LAYOUT_BVH_GPU, TBVH_LAYOUT_BVH4_CPU, TBVH_LAYOUT_BVH4_GPU,
        TBVH_LAYOUT_BVH8_CPU, TBVH_LAYOUT_BVH8_CWBVH, TBVH_LAYOUT_BVH4_AMD_HW,
        TBVH_LAYOUT_CWBVH8_AMD_HW, TBVH_LAYOUT_BVH_DOBB, TBVH_LAYOUT_BVH4_CPU_DOUBLE
    };
    for (size_t i = 0; i < sizeof(layouts)/sizeof(*layouts); ++i) {
        tbvh_layout layout = layouts[i];
        if (!tbvh_layout_supported(layout)) abort();
        for (int sweep = 0; sweep <= 1; ++sweep) {
            tbvh_context ctx;
            tbvh_context_default(&ctx);
            ctx.spawn = spawn;
            ctx.barrier = wait_jobs;
            ctx.parallel_for = reverse;
            tbvh_bvh* h = NULL;
            check(tbvh_create(layout, &ctx, &h));
            tbvh_build_settings s;
            tbvh_build_settings_default(&s);
            s.flags = TBVH_BUILD_THREADED | (sweep ? TBVH_BUILD_FULL_SWEEP : 0);
            check(tbvh_set_build_settings(h, &s));
            printf("%d %d", layout, sweep);
            if (layout == TBVH_LAYOUT_BVH4_CPU_DOUBLE) check(tbvh_buildd(h, &d, TBVH_QUALITY_DEFAULT));
            else check(tbvh_build(h, &g, TBVH_QUALITY_DEFAULT));
            puts("");
            check_inspect(stdout, h);
            if (!sweep && layout != TBVH_LAYOUT_BVH_DOBB && layout != TBVH_LAYOUT_BVH4_CPU_DOUBLE
                && layout != TBVH_LAYOUT_BVH4_CPU && layout != TBVH_LAYOUT_BVH8_CPU) {
                printf("%d 2", layout);
                check(tbvh_optimize(h, 1));
                puts("");
                check_inspect(stdout, h);
            }
            tbvh_destroy(h);
            if (fflush(stdout) != 0) abort();
        }
    }
    gpu_storage();
    deep_conversion(&g, 0);
}
