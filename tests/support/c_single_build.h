#include "c_single_inspect.h"

static void check_single_bundle(tbvh_bvh *h)
{
    _Alignas(64) tbvh_ray rays[64], shadow[64];
    uint8_t flags[64] = {0};
    for (int i = 0; i < 64; i++)
        tbvh_ray_init(&rays[i], i % 8 + .125f, i / 8 + .125f, 2, -0.f, 0, -1, i % 3 ? 4.f : 1.5f);
    memcpy(shadow, rays, sizeof(rays));
    int32_t shadow_cost = tbvh_is_occluded_bundle(h, shadow, flags);
    int32_t cost = tbvh_intersect_bundle(h, rays);
    if (shadow_cost < 0 || cost < 0) abort();
    EMIT(shadow_cost);
    EMIT(cost);
    EMIT(flags);
    for (int i = 0; i < 64; i++) {
        EMIT(rays[i].hit.t);
        EMIT(rays[i].hit.u);
        EMIT(rays[i].hit.v);
        EMIT(rays[i].hit.prim);
        EMIT(rays[i].hit.inst);
        if (rays[i].instIdx != 0) abort();
    }
}

static void check_single_build(FILE *out)
{
    tbvh_bvh *h;
    _Alignas(16) float vertices[64][3][4] = {0};
    uint32_t indices[64][3];
    for (int i = 0; i < 64; ++i)
        for (int j = 0; j < 3; ++j) {
            vertices[i][j][0] = i % 8 + (j == 1);
            vertices[i][j][1] = i / 8 + (j == 2);
            vertices[i][j][2] = i % 7 * 0.125;
            indices[i][j] = (63 - i) * 3 + j;
        }
    _Alignas(16) float records[194][8] = {0};
    for (int i = 0; i < 192; ++i)
        memcpy(records[i], vertices[i / 3][i % 3], 16);
    for (int layout = TBVH_LAYOUT_BVH; layout <= TBVH_LAYOUT_BVH8_CPU; layout += 2) {
        if (!tbvh_layout_supported((tbvh_layout)layout)) abort();
        protocol_status(out, tbvh_create((tbvh_layout)layout, NULL, &h));
        int32_t actual = tbvh_get_layout(h);
        fwrite(&actual, 4, 1, out);
        check_single_fresh(out, h);
        tbvh_ray r;
        tbvh_ray_init(&r, 0, 0, 2, 0, 0, -1, 4);
        double cost = 0;
        protocol_status(out, tbvh_intersect(h, &r));
        protocol_status(out, tbvh_is_occluded(h, &r));
        protocol_status(out, tbvh_get_sah_cost(h, &cost));
        tbvh_build_settings s;
        tbvh_build_settings_default(&s);
        s.flags &= ~TBVH_BUILD_THREADED;
        s.c_trav = 1.5f;
        s.c_int = 1.25f;
        s.hq_bins = 12;
        protocol_status(out, tbvh_set_build_settings(h, &s));
        s.hq_bins = 1;
        protocol_status(out, tbvh_set_build_settings(h, &s));
        tbvh_geometry g = { &vertices[0][0][0], 192, 0, NULL, 64 };
        for (int mode = 0; mode < 5; ++mode)
            for (int q = 0; q < 3; ++q) {
                if (mode >= 2) {
                    g.vertices = &records[0][0];
                    g.vertex_stride = 32;
                    g.vertex_count = 194;
                    g.prim_count = mode == 2 ? 0 : 57;
                }
                g.indices = (mode & 1) ? &indices[0][0] : NULL;
                protocol_status(out, tbvh_build(h, &g, (tbvh_quality)q));
                check_single_inspect(out, h);
                protocol_status(out, tbvh_get_sah_cost(h, &cost));
                fwrite(&cost, 8, 1, out);
                if (layout == TBVH_LAYOUT_BVH4_CPU) check_single_bundle(h);
                for (int i = 0; i < 256; ++i) {
                    tbvh_ray_init(&r, (i % 16) * .5 + .125, (i / 16) * .5 + .125, 2, -0., 0, -1, i % 5 ? 4 : 1.5);
                    int32_t shadow = tbvh_is_occluded(h, &r);
                    int32_t steps = tbvh_intersect(h, &r);
                    EMIT_RESULT(&r, shadow, steps);
                }
            }
        tbvh_destroy(h);
    }
}
