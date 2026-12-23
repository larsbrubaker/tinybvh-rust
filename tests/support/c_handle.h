#include "c_config.h"
#include "c_settings.h"

static void protocol_message(FILE *out, const char *s)
{
    fwrite(s, 1, strlen(s) + 1, out);
}
static void protocol_callback(tbvh_result status, const char *message, void *ctx)
{
    if (strcmp(message, tbvh_get_last_error())) abort();
    int32_t value = status;
    fwrite(&value, 4, 1, ctx);
    protocol_message(ctx, message);
}
static void protocol_status(FILE *out, int32_t status)
{
    fwrite(&status, 4, 1, out);
    protocol_message(out, tbvh_get_last_error());
}
#include "c_inspect.h"
#include "c_maintenance.h"
#include "c_cache_protocol.h"
#include "c_tlas_protocol.h"
#include "c_discard.h"
#include "c_single_build.h"
#include "c_single_invalid.h"
#include "c_single_maintenance.h"
#include "c_single_custom.h"
#include "c_single_cache.h"
#include "c_single_tlas.h"
#include "c_gpu_layouts.h"
#include "c_gpu_cache.h"
#include "c_invalid_ray.h"
#include "c_invalid_bundle.h"
#include "c_nested.h"
#include "c_inst_idx.h"
#include "c_error_bytes.h"
#include "c_tlas_alloc.h"
#include "c_create_alloc.h"
#include "c_build_alloc.h"

static void check_protocol(FILE *out)
{
    check_config(out);
    for (int i = 0; i <= 11; i++) protocol_message(out, tbvh_result_string((tbvh_result)i));
    tbvh_set_error_callback(protocol_callback, out);
    tbvh_bvh *h;
    protocol_status(out, tbvh_create((tbvh_layout)100, NULL, &h));
    double vertices[64][3][3];
    uint64_t indices[64][3];
    for (int i = 0; i < 64; ++i)
        for (int j = 0; j < 3; ++j) {
            vertices[i][j][0] = i % 8 + (j == 1);
            vertices[i][j][1] = i / 8 + (j == 2);
            vertices[i][j][2] = i % 7 * 0.125;
            indices[i][j] = (63 - i) * 3 + j;
        }
    double records[194][4] = {0};
    for (int i = 0; i < 192; ++i)
        memcpy(records[i], vertices[i / 3][i % 3], 24);
    for (int layout = 101; layout <= 102; ++layout) {
        protocol_status(out, tbvh_create((tbvh_layout)layout, NULL, &h));
        int32_t actual = tbvh_get_layout(h);
        fwrite(&actual, 4, 1, out);
        check_inspect(out,h);
        tbvh_rayd r;
        tbvh_rayd_init(&r, 0, 0, 2, 0, 0, -1, 4);
        double cost = 0;
        protocol_status(out, tbvh_intersectd(h, &r));
        protocol_status(out, tbvh_is_occludedd(h, &r));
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
        tbvh_geometryd g = { &vertices[0][0][0], 0, 0, NULL, 0 };
        protocol_status(out, tbvh_buildd(h, &g, TBVH_QUALITY_DEFAULT));
        g.indices = &indices[0][0];
        protocol_status(out, tbvh_buildd(h, &g, TBVH_QUALITY_DEFAULT));
        g.vertex_count = 192;
        g.prim_count = 64;
        indices[34][2] = UINT64_MAX;
        protocol_status(out, tbvh_buildd(h, &g, TBVH_QUALITY_QUICK));
        indices[34][2] = 89;
        tbvh_geometryd invalid = {0};
        protocol_status(out, tbvh_buildd(h, &invalid, TBVH_QUALITY_DEFAULT));
        invalid.vertices = (const double *)((const char *)records + 1);
        protocol_status(out, tbvh_buildd(h, &invalid, TBVH_QUALITY_DEFAULT));
        invalid.vertices = &records[0][0];
        invalid.vertex_stride = 25;
        protocol_status(out, tbvh_buildd(h, &invalid, TBVH_QUALITY_DEFAULT));
        invalid.vertex_stride = 32;
        invalid.vertex_count = 194;
        invalid.prim_count = 65;
        protocol_status(out, tbvh_buildd(h, &invalid, TBVH_QUALITY_DEFAULT));
        for (int mode = 0; mode < 5; ++mode)
            for (int q = 0; q < 3; ++q) {
                if (mode >= 2) {
                    g.vertices = &records[0][0];
                    g.vertex_stride = 32;
                    g.vertex_count = 194;
                    g.prim_count = mode == 2 ? 0 : 57;
                }
                g.indices = (mode & 1) ? &indices[0][0] : NULL;
                protocol_status(out, tbvh_buildd(h, &g, (tbvh_quality)q));
                check_inspect(out,h);
                protocol_status(out, tbvh_get_sah_cost(h, &cost));
                fwrite(&cost, 8, 1, out);
                for (int i = 0; i < 256; ++i) {
                    tbvh_rayd_init(&r, (i % 16) * .5 + .125, (i / 16) * .5 + .125, 2, -0., 0, -1, i % 5 ? 4 : 1.5);
                    int32_t shadow = tbvh_is_occludedd(h, &r);
                    int32_t steps = tbvh_intersectd(h, &r);
                    EMIT_RESULT(&r, shadow, steps);
                }
            }
        tbvh_destroy(h);
    }
    check_single_build(out);
    tbvh_set_error_callback(NULL, NULL);
    check_error_bytes(out);
    check_tlas_alloc(out);
    check_create_alloc(out);
    check_build_alloc(out);
    check_settings(out);
    check_maintenance(out);
    check_discard(out);
    check_cache_protocol(out);
    check_tlas_protocol(out);
    check_single_invalid(out);
    check_single_maintenance(out);
    check_single_cache(out);
    check_single_tlas(out);
    check_single_custom(out);
    check_gpu_layouts(out);
    check_gpu_cache(out);
    check_invalid_rays(out);
    check_invalid_bundle(out);
    check_nested();
    check_inst_idx();
}
