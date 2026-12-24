#include "tiny_bvh_c.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static tbvh_error_fn protocol_callback = NULL;
#include "support/c_inspect.h"

// Cross both the 16,384 node and 16,384 leaf thresholds for optimization.
// Stay below the binary build's separate 50k spawning threshold.
enum { N = 16537 };
static _Alignas(16) float mesh[3*N][4];
static double mesh64[3*N][3];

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
static void scene(int moved) {
    for (int i = 0; i < N; ++i) for (int k = 0; k < 3; ++k) {
        const int j = 3*i + k;
        mesh[j][0] = mesh64[j][0] = (i % 173) * 4 + (k == 1) + (moved && i%13==0 ? 32 : 0);
        mesh[j][1] = mesh64[j][1] = (i / 173) * 4 + (k == 2);
        mesh[j][2] = mesh64[j][2] = (i%7) * 0.125 + (moved ? 2 : 0);
    }
}
#include "support/c_optimizer_alloc.h"
int main(void) {
    const tbvh_layout layouts[] = {TBVH_LAYOUT_BVH, TBVH_LAYOUT_BVH4_CPU,
        TBVH_LAYOUT_BVH8_CPU, TBVH_LAYOUT_BVH_DOUBLE, TBVH_LAYOUT_BVH4_CPU_DOUBLE};
    for (unsigned l = 0; l < 5; ++l) {
        tbvh_context ctx;
        tbvh_context_default(&ctx);
        ctx.spawn = NULL;
        ctx.barrier = NULL;
        ctx.parallel_for = reverse;
        tbvh_bvh* h = NULL;
        check(tbvh_create(layouts[l], &ctx, &h));
        tbvh_build_settings s;
        tbvh_build_settings_default(&s);
        s.flags = TBVH_BUILD_THREADED | TBVH_BUILD_KEEP_SPLITTING;
        s.optimize_iterations = 2;
        check(tbvh_set_build_settings(h, &s));
        scene(0);
        tbvh_geometry g = {mesh[0], 3*N, 0, NULL, N};
        tbvh_geometryd d = {mesh64[0], 3*N, 0, NULL, N};
        // Toggle the destination's threading after building each packed tree.
        const int steps = (l == 0 || l == 3) ? 5 : 8;
        for (int step = 0; step < steps; ++step) {
            printf("trace %d %d", layouts[l], step);
            if (step == 4) {
                s.flags |= TBVH_BUILD_POST_OPTIMIZE;
                check(tbvh_set_build_settings(h, &s));
            }
            if (step == 5 || step == 7) {
                s.flags ^= TBVH_BUILD_THREADED;
                s.flags &= ~TBVH_BUILD_POST_OPTIMIZE;
                check(tbvh_set_build_settings(h, &s));
            }
            if (step == 0 || step == 4 || step == 6) {
                if (l < 3) check(tbvh_build(h, &g, TBVH_QUALITY_DEFAULT));
                else check(tbvh_buildd(h, &d, TBVH_QUALITY_DEFAULT));
            } else if (step == 2) {
                check(tbvh_optimize(h, 0));
            } else {
                scene(step == 1 || step == 5);
                check(tbvh_refit(h));
            }
            puts("");
            double cost;
            check(tbvh_get_sah_cost(h, &cost));
            fwrite(&cost, sizeof cost, 1, stdout);
            check_inspect(stdout, h);
        }
        tbvh_destroy(h);
    }
    optimizer_storage();
}
