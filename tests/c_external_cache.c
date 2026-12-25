#include "tiny_bvh_c.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "%s:%d %s %s\n", __FILE__, __LINE__, #expr, tbvh_get_last_error()); \
    abort(); \
} } while (0)
#define EMIT(value) CHECK(fwrite(&(value), sizeof(value), 1, stdout) == 1)

#include "support/c_cache_alloc.h"

// Reproduce the native settings words of a file from a MAXHQBINS=257
// build. The default reader may use the tree even though the setter
// rejects the same parameters. Never ask a fixed-size C++ SBVH to use them.
static void extended_settings(int dbl, const char *path, unsigned char *bytes,
    uint32_t n, tbvh_geometry *g, tbvh_geometryd *gd) {
    const int w = dbl ? 8 : 4;
    unsigned char *hq = bytes + 4 + w + 120 + 5*w + 4;
    unsigned char backup[12];
    memcpy(backup,hq,12);
    for(uint32_t base=129;base<=256;base+=127) {
        memcpy(hq,&base,4);
        hq[4]=(base==256);
        FILE *out=fopen(path,"wb");
        CHECK(out && fwrite(bytes,1,n,out)==n && !fclose(out));
        tbvh_bvh *h;
        CHECK(!tbvh_create(dbl?TBVH_LAYOUT_BVH_DOUBLE:TBVH_LAYOUT_BVH,NULL,&h));
        CHECK(!(dbl?tbvh_loadd(h,path,NULL):tbvh_load(h,path,NULL)));
        for (int stage=0;stage<2;stage++) {
            tbvh_build_settings s;
            tbvh_info info;
            CHECK(!tbvh_get_info(h,&info));
            EMIT(info);
            CHECK(!tbvh_get_build_settings(h,&s));
            EMIT(s);
            CHECK(s.hq_bins==base);
            if(dbl) {
                tbvh_rayd r;
                tbvh_rayd_init(&r,.25,.5,-1,0,0,1,10);
                int32_t cost=tbvh_intersectd(h,&r);
                EMIT(cost); EMIT(r.hit.t); EMIT(r.hit.u); EMIT(r.hit.v); EMIT(r.hit.prim);
            } else {
                tbvh_ray r;
                tbvh_ray_init(&r,.25,.5,-1,0,0,1,10);
                int32_t cost=tbvh_intersect(h,&r);
                EMIT(cost); EMIT(r.hit.t); EMIT(r.hit.u); EMIT(r.hit.v); EMIT(r.hit.prim);
            }
            if(!stage) {
                int32_t code=tbvh_set_build_settings(h,&s);
                CHECK(code==TBVH_ERROR_INVALID_ARGUMENT);
                EMIT(code);
                CHECK(!(dbl?tbvh_buildd(h,gd,TBVH_QUALITY_DEFAULT):tbvh_build(h,g,TBVH_QUALITY_DEFAULT)));
            }
        }
        tbvh_destroy(h);
    }
    memcpy(hq,backup,12);
}

static void run(int dbl, int indexed, const char *prefix) {
    _Alignas(16) float v[6][4] = {{0}, {1}, {0, 1}, {2}, {3}, {2, 1}};
    double d[6][3] = {{0}, {1}, {0, 1}, {2}, {3}, {2, 1}};
    uint32_t f[6] = {0, 1, 2, 3, 4, 5};
    uint64_t fd[6] = {0, 1, 2, 3, 4, 5};
    tbvh_geometry g = {v[0], 6, 0, indexed ? f : NULL, 2};
    tbvh_geometryd gd = {d[0], 6, 0, indexed ? fd : NULL, 2};
    tbvh_bvh *tree;
    CHECK(!tbvh_create(dbl ? TBVH_LAYOUT_BVH_DOUBLE : TBVH_LAYOUT_BVH, NULL, &tree));
    tbvh_build_settings s;
    tbvh_build_settings_default(&s);
    s.flags = 0;
    s.c_int = 2.5f;
    CHECK(!tbvh_set_build_settings(tree, &s));
    CHECK(!(dbl ? tbvh_buildd(tree, &gd, TBVH_QUALITY_DEFAULT)
                : tbvh_build(tree, &g, TBVH_QUALITY_DEFAULT)));
    CHECK(!tbvh_save(tree, "source"));
    tbvh_destroy(tree);
    unsigned char image[4096];
    FILE *in = fopen("source", "rb");
    CHECK(in);
    uint32_t n = (uint32_t)fread(image, 1, sizeof(image), in);
    CHECK(feof(in) && !fclose(in));
    EMIT(n);
    CHECK(fwrite(image, 1, n, stdout) == n);
    cache_requests(dbl, indexed, &g, &gd);
    const uint32_t payload = 6 * (dbl ? 24 : 16) + (indexed ? 6 * (dbl ? 8 : 4) : 0);
    CHECK(n > payload + 8);
    // Supply the opposite winding while preserving all primitive bounds.
    for (int i = 0; i < 3; ++i) {
        float temp = v[1][i];
        v[1][i] = v[2][i];
        v[2][i] = temp;
        double tmp = d[1][i];
        d[1][i] = d[2][i];
        d[2][i] = tmp;
    }
    extended_settings(dbl,prefix,image,n,&g,&gd);
    const uint32_t header = dbl ? 4 + 8 + 464 : 4 + 4 + 400;
    const uint32_t end = n - payload - 8;
    const uint32_t lengths[] = {n, n - 1, end + 8, end + 4, end,
                                header, header + 1, end - 1, end - 2 * (dbl ? 8 : 4),
                                end - 2 * (dbl ? 8 : 4) - 1, end + 1, end + 4, end + 7, end + 8};
    for (unsigned cut = 0; cut < sizeof(lengths) / sizeof(*lengths); ++cut) {
        uint32_t len = lengths[cut];
        // A zero vertex count ends a geometry-free load before any
        // index payload is consumed, even if an index count remains.
        const int empty = cut >= 10;
        if (empty) memset(image + end, 0, 4);
        FILE *out = fopen(prefix, "wb");
        CHECK(out && fwrite(image, 1, len, out) == len && !fclose(out));
        for (unsigned mode = 0; mode < 5; ++mode) {
            if (empty && mode != 3) continue;
            // A short node or ID read leaves vertCount zero. Without external
            // geometry the loader clears the tree before any traversal.
            if (len < end && mode == 0)
                continue;
            // Only request embedded records if complete or both counts absent.
            if (!empty && mode == 3 && len != n && len > end)
                continue;
            CHECK(!tbvh_create(dbl ? TBVH_LAYOUT_BVH_DOUBLE : TBVH_LAYOUT_BVH, NULL, &tree));
            s.c_int = 4;
            CHECK(!tbvh_set_build_settings(tree, &s));
            g.prim_count = gd.prim_count = 1;
            g.indices = NULL;
            gd.indices = NULL;
            CHECK(!(dbl ? tbvh_buildd(tree, &gd, TBVH_QUALITY_DEFAULT)
                        : tbvh_build(tree, &g, TBVH_QUALITY_DEFAULT)));
            g.prim_count = gd.prim_count = (mode == 1 || mode == 4) ? 1 : 2;
            g.indices = (indexed ^ (mode == 2 || mode == 4)) ? f : NULL;
            gd.indices = g.indices ? fd : NULL;
            int32_t status = dbl ? tbvh_loadd(tree, prefix, mode == 3 ? NULL : &gd)
                                 : tbvh_load(tree, prefix, mode == 3 ? NULL : &g);
            EMIT(status);
            if (status) {
                const char *err = tbvh_get_last_error();
                CHECK(fwrite(err, strlen(err) + 1, 1, stdout) == 1);
            }
            tbvh_info info;
            CHECK(!tbvh_get_info(tree, &info));
            EMIT(info);
            CHECK(!tbvh_get_build_settings(tree, &s));
            EMIT(s);
            if (info.prim_count) {
                if (dbl) {
                    tbvh_rayd ray;
                    tbvh_rayd_init(&ray, .25, .5, -1, 0, 0, 1, 10);
                    int32_t cost = tbvh_intersectd(tree, &ray);
                    EMIT(cost);
                    EMIT(ray.hit.t);
                    EMIT(ray.hit.u);
                    EMIT(ray.hit.v);
                    EMIT(ray.hit.prim);
                } else {
                    tbvh_ray ray;
                    tbvh_ray_init(&ray, .25, .5, -1, 0, 0, 1, 10);
                    int32_t cost = tbvh_intersect(tree, &ray);
                    EMIT(cost);
                    EMIT(ray.hit.t);
                    EMIT(ray.hit.u);
                    EMIT(ray.hit.v);
                    EMIT(ray.hit.prim);
                }
            }
            tbvh_destroy(tree);
        }
    }
}
static void status(int32_t code) {
    EMIT(code);
    if (code) {
        const char *err = tbvh_get_last_error();
        CHECK(fwrite(err, strlen(err) + 1, 1, stdout) == 1);
    }
}

static void chain(int i, int dbl) {
    char name[32];
    snprintf(name, sizeof(name), "chain-%d-%d", i, dbl);
    tbvh_bvh *tree;
    CHECK(!tbvh_create(dbl ? TBVH_LAYOUT_BVH_DOUBLE : TBVH_LAYOUT_BVH, NULL, &tree));
    CHECK(!(dbl ? tbvh_loadd(tree, name, NULL) : tbvh_load(tree, name, NULL)));
    double cost;
    int32_t result = tbvh_get_sah_cost(tree, &cost);
    status(result);
    if (!result) EMIT(cost);
    CHECK(tbvh_get_layout(tree) != 0);
    status(tbvh_optimize(tree, 0));
    int32_t layout = tbvh_get_layout(tree);
    EMIT(layout);
    tbvh_info info;
    status(tbvh_get_info(tree, &info));
    status(tbvh_get_sah_cost(tree, &cost));
    tbvh_destroy(tree);
}

#include "support/c_packed_alloc.h"
#include "support/c_gpu_convert.h"

#include "support/c_wide_convert.h"

#include "support/c_wide_build.h"
#include "support/c_cache_transition.h"

int main(int argc, char **argv) {
    if(argc==3){ transitions(argv[1]); dobb_allocations(); return 0; }
    CHECK(argc == 2);
    for(int mode=0;mode<25;mode++){
        wide_build(TBVH_LAYOUT_BVH4_GPU,mode);
        wide_build(TBVH_LAYOUT_BVH4_AMD_HW,mode);
        wide_build(TBVH_LAYOUT_CWBVH8_AMD_HW,mode);
        wide_build(TBVH_LAYOUT_BVH8_CWBVH,mode);
        wide_build(TBVH_LAYOUT_BVH4_CPU_DOUBLE,mode);
        wide_build(TBVH_LAYOUT_BVH4_CPU,mode);
        wide_build(TBVH_LAYOUT_BVH8_CPU,mode);
    }
    for (int mode=0;mode<6;mode++) {
        wide_convert(argv[1],TBVH_LAYOUT_BVH8_CWBVH,mode);
        wide_convert(argv[1],TBVH_LAYOUT_CWBVH8_AMD_HW,mode);
        wide_convert(argv[1],TBVH_LAYOUT_BVH4_GPU,mode);
        wide_convert(argv[1],TBVH_LAYOUT_BVH4_AMD_HW,mode);
        wide_convert(argv[1],TBVH_LAYOUT_BVH4_CPU_DOUBLE,mode);
        wide_convert(argv[1],TBVH_LAYOUT_BVH4_CPU,mode);
        wide_convert(argv[1],TBVH_LAYOUT_BVH8_CPU,mode);
    }
    gpu_convert(argv[1],0,1);
    gpu_convert(argv[1],0,0);
    gpu_convert(argv[1],1,0);
    for (int layout=3;layout<=8;layout++) packed_cache(layout,argv[1]);
    packed_cache(TBVH_LAYOUT_BVH4_CPU_DOUBLE,argv[1]);
    for (int dbl = 0; dbl < 2; ++dbl)
        for (int indexed = 0; indexed < 2; ++indexed)
            run(dbl, indexed, argv[1]);
    for (int i = 0; i < 7; ++i)
        for (int dbl = 0; dbl < 2; ++dbl) chain(i, dbl);
}
