#include <stdlib.h>
#include <string.h>

static void maintenance_result(FILE *out, tbvh_result result)
{
    uint32_t status = result;
    fwrite(&status, sizeof(status), 1, out);
    if (status) {
        const char *message = tbvh_get_last_error();
        fwrite(message, strlen(message) + 1, 1, out);
    }
}

static void maintenance_snapshot(FILE *out, tbvh_bvh *tree)
{
    check_inspect_quiet(out, tree);
    double cost;
    if (tbvh_get_sah_cost(tree, &cost)) abort();
    fwrite(&cost, sizeof(cost), 1, out);
    for (int i = 0; i < 256; ++i) {
        tbvh_rayd r;
        tbvh_rayd_init(&r, (i % 16) * .5 + .125, (i / 16) * .5 + .125,
            3, -0., 0, -1, i % 5 ? 4 : 2.5);
        int32_t shadow = tbvh_is_occludedd(tree, &r);
        int32_t steps = tbvh_intersectd(tree, &r);
        if (shadow < 0 || steps < 0) abort();
        fwrite(&shadow, 4, 1, out);
        fwrite(&steps, 4, 1, out);
        fwrite(&r.hit.t, 8, 1, out);
        fwrite(&r.hit.u, 8, 1, out);
        fwrite(&r.hit.v, 8, 1, out);
        fwrite(&r.hit.prim, 8, 1, out);
        fwrite(&r.hit.inst, 8, 1, out);
    }
}

// Permute cells to change both tree bounds and SAH. Use binary fractions.
static void maintenance_mesh(double *v, int stride, int phase)
{
    for (int i = 0; i < 64; ++i) {
        int cell = (i * (phase * 12 + 1)) % 64;
        for (int j = 0; j < 3; ++j, v += stride) {
            v[0] = cell % 8 + (j == 1);
            v[1] = cell / 8 + (j == 2);
            v[2] = ((i + phase) % 7) * .125;
        }
    }
}

static void check_maintenance(FILE *out)
{
    double v[192 * 4] = {0};
    uint64_t idx[192];
    for (int i = 0; i < 192; ++i) idx[i] = (63 - i / 3) * 3 + i % 3;
    for (int layout = 101; layout <= 102; ++layout)
        for (int mode = 0; mode < 8; ++mode) {
            tbvh_bvh *tree;
            if (tbvh_create((tbvh_layout)layout, NULL, &tree)) abort();
            tbvh_build_settings s;
            tbvh_build_settings_default(&s);
            s.flags &= ~TBVH_BUILD_THREADED;
            if (mode >= 5) s.flags |= TBVH_BUILD_PRESPLIT;
            if (mode >= 6) s.flags |= TBVH_BUILD_FULL_SWEEP;
            s.c_int = 1.25f;
            s.c_trav = 1.5f;
            s.optimize_iterations = 3;
            if (tbvh_set_build_settings(tree, &s)) abort();
            maintenance_result(out, tbvh_refit(tree));
            maintenance_result(out, tbvh_optimize(tree, 0));
            int stride = mode == 2 || mode == 3 || mode == 7 ? 4 : 3;
            maintenance_mesh(v, stride, 0);
            tbvh_geometryd g = {v, 192, stride * sizeof(double),
                mode == 1 || mode == 3 || mode == 7 ? idx : NULL, 64};
            if (tbvh_buildd(tree, &g, mode == 4 ? TBVH_QUALITY_HIGH : TBVH_QUALITY_DEFAULT)) abort();
            maintenance_snapshot(out, tree);
            if (mode == 0) {
                s.c_int = 2.25f;
                s.c_trav = 1.75f;
                if (tbvh_set_build_settings(tree, &s)) abort();
                maintenance_snapshot(out, tree);
            }
            maintenance_mesh(v, stride, 1);
            tbvh_result result = tbvh_refit(tree);
            maintenance_result(out, result);
            if (!result) {
                maintenance_snapshot(out, tree);
                maintenance_result(out, tbvh_optimize(tree, 2));
                maintenance_snapshot(out, tree);
                maintenance_result(out, tbvh_optimize(tree, 0));
                maintenance_snapshot(out, tree);
                maintenance_mesh(v, stride, 2);
                maintenance_result(out, tbvh_refit(tree));
                maintenance_snapshot(out, tree);
            }
            tbvh_destroy(tree);
        }
}
