static void single_snapshot(FILE *out, tbvh_bvh *tree)
{
    check_inspect_quiet(out, tree);
    double cost;
    if (tbvh_get_sah_cost(tree, &cost)) abort();
    fwrite(&cost, sizeof(cost), 1, out);
    for (int i = 0; i < 256; ++i) {
        tbvh_ray r;
        tbvh_ray_init(&r, (i % 16) * .5 + .125, (i / 16) * .5 + .125,
            3, -0., 0, -1, i % 5 ? 4 : 2.5);
        int32_t shadow = tbvh_is_occluded(tree, &r);
        int32_t steps = tbvh_intersect(tree, &r);
        if (shadow < 0 || steps < 0) abort();
        EMIT_RESULT(&r, shadow, steps);
    }
}

// Permute cells to change both tree bounds and SAH. Use binary fractions.
static void single_mesh(float *v, int stride, int phase)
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

static void check_single_maintenance(FILE *out)
{
    _Alignas(16) float v[192 * 8];
    uint32_t idx[192];
    for (int i = 0; i < 192; ++i) idx[i] = (63 - i / 3) * 3 + i % 3;
    for (int layout = TBVH_LAYOUT_BVH; layout <= TBVH_LAYOUT_BVH8_CPU; layout += 2)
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
            int stride = mode == 2 || mode == 3 || mode == 7 ? 8 : 4;
            memset(v, 0, sizeof(v));
            single_mesh(v, stride, 0);
            tbvh_geometry g = {v, 192, stride * sizeof(float),
                mode == 1 || mode == 3 || mode == 7 ? idx : NULL, 64};
            if (tbvh_build(tree, &g, mode == 4 ? TBVH_QUALITY_HIGH : TBVH_QUALITY_DEFAULT)) abort();
            single_snapshot(out, tree);
            if (mode == 0) {
                s.c_int = 2.25f;
                s.c_trav = 1.75f;
                if (tbvh_set_build_settings(tree, &s)) abort();
                single_snapshot(out, tree);
            }
            single_mesh(v, stride, 1);
            tbvh_result result = tbvh_refit(tree);
            maintenance_result(out, result);
            if (!result) {
                single_snapshot(out, tree);
                maintenance_result(out, tbvh_optimize(tree, 2));
                single_snapshot(out, tree);
                maintenance_result(out, tbvh_optimize(tree, 0));
                single_snapshot(out, tree);
                single_mesh(v, stride, 2);
                maintenance_result(out, tbvh_refit(tree));
                single_snapshot(out, tree);
            }
            tbvh_destroy(tree);
        }
}
