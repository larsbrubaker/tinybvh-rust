#include "tiny_bvh_c.h"
#include <stdio.h>
#include <stdlib.h>

#define CHECK(expr)                                                                                \
    do {                                                                                           \
        if (!(expr))                                                                               \
            abort();                                                                               \
    } while (0)
#define EMIT(value) CHECK(fwrite(&(value), sizeof(value), 1, stdout) == 1)

static void run(int dbl, int sweep) {
    enum { N = 19, V = 3 * N, F = 3 * N };
    _Alignas(16) float v[V][4] = {0};
    double d[V][3] = {0};
    uint32_t f[3 * F];
    uint64_t fd[3 * F];
    for (int i = 0; i < V; i++) {
        d[i][0] = v[i][0] = 2 * (i / 3) + (i % 3 == 1 ? 1.5f : 0);
        d[i][1] = v[i][1] = i % 3 == 2;
    }
    // Save reads one face per fragment. All spare records are real, valid faces.
    for (int i = 0; i < F; i++)
        for (int j = 0; j < 3; j++)
            fd[3 * i + j] = f[3 * i + j] = 3 * (i < N ? i : N - 1 - i % N) + j;
    tbvh_geometry g = {v[0], V, 0, f, N};
    tbvh_geometryd gd = {d[0], V, 0, fd, N};
    tbvh_bvh *tree;
    CHECK(!tbvh_create(dbl ? TBVH_LAYOUT_BVH_DOUBLE : TBVH_LAYOUT_BVH, NULL, &tree));
    tbvh_build_settings s;
    tbvh_build_settings_default(&s);
    s.flags = TBVH_BUILD_PRESPLIT | (sweep ? TBVH_BUILD_FULL_SWEEP : 0);
    s.presplit_factor = 1.5f;
    CHECK(!tbvh_set_build_settings(tree, &s));
    CHECK(!(dbl ? tbvh_buildd(tree, &gd, TBVH_QUALITY_DEFAULT)
                : tbvh_build(tree, &g, TBVH_QUALITY_DEFAULT)));
    for (int loaded = 0; loaded < 5; loaded++) {
        // Changing settings for the next build must not invalidate a saved tree.
        if (loaded == 2) {
            s.flags &= ~TBVH_BUILD_PRESPLIT;
            CHECK(!tbvh_set_build_settings(tree, &s));
        }
        if (loaded & 1)
            CHECK(!(dbl ? tbvh_loadd(tree, "image", NULL) : tbvh_load(tree, "image", NULL)));
        if (loaded == 4) {
            int32_t status = tbvh_refit(tree);
            CHECK(status == (sweep ? TBVH_SUCCESS : TBVH_ERROR_NOT_REFITTABLE));
            EMIT(status);
        }
        tbvh_info info;
        CHECK(!tbvh_get_info(tree, &info));
        CHECK(info.prim_count <= F && info.index_count <= F);
        EMIT(info);
        CHECK(!tbvh_save(tree, "image"));
        unsigned char image[32768];
        FILE *in = fopen("image", "rb");
        CHECK(in);
        uint32_t n = (uint32_t)fread(image, 1, sizeof(image), in);
        CHECK(feof(in) && !fclose(in));
        EMIT(n);
        CHECK(fwrite(image, 1, n, stdout) == n);
        for (int i = 0; i < N; ++i) {
            if (dbl) {
                tbvh_rayd ray;
                tbvh_rayd_init(&ray, 2 * i + .25, .25, -1, 0, 0, 1, 10);
                int32_t cost = tbvh_intersectd(tree, &ray);
                EMIT(cost);
                EMIT(ray.hit.t);
                EMIT(ray.hit.u);
                EMIT(ray.hit.v);
                EMIT(ray.hit.prim);
            } else {
                tbvh_ray ray;
                tbvh_ray_init(&ray, 2 * i + .25, .25, -1, 0, 0, 1, 10);
                int32_t cost = tbvh_intersect(tree, &ray);
                EMIT(cost);
                EMIT(ray.hit.t);
                EMIT(ray.hit.u);
                EMIT(ray.hit.v);
                EMIT(ray.hit.prim);
            }
        }
    }
    tbvh_destroy(tree);
}

int main(void) {
    for (int dbl = 0; dbl < 2; ++dbl)
        for (int sweep = 0; sweep < 2; ++sweep)
            run(dbl, sweep);
}
