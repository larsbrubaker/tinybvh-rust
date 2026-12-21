// Reuse the upstream plain-C fixture, capturing individual fields before its
// comparison rounds double-precision distances to float.
#include "tiny_bvh_c.h"
#include <stdio.h>
#include <stdlib.h>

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

static int32_t record_refit(const tbvh_bvh* tree, tbvh_ray* ray)
{
    EMIT(ray->O);
    EMIT(ray->D);
    const int32_t shadow = tbvh_is_occluded(tree, ray);
    const int32_t cost = tbvh_intersect(tree, ray);
    EMIT_RESULT(ray, shadow, cost);
    return cost;
}

#define tbvh_intersect record_refit
#define tbvh_intersectd record
#define main upstream_main
#include "tests/test_tiny_bvh_c.c"
#undef main
#undef tbvh_intersectd
#undef tbvh_intersect

int main(int argc, char** argv)
{
    if (argc != 2 || !(output = fopen(argv[1], "wb"))) return 1;
    make_soup();
    make_indexed();
    make_rays();
    for (int i = 0; i < TRIS * 3; ++i)
        for (int j = 0; j < 3; ++j) EMIT(soup[4 * i + j]);
    test_double();
    test_refit();
    tbvh_shutdown_thread_pool();
    return fclose(output) || failures;
}
