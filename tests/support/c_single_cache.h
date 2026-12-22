static void single_cache_snapshot(FILE *out, tbvh_bvh *h)
{
    check_inspect_quiet(out, h);
    settings_readback(out, h);
    double cost;
    tbvh_result result = tbvh_get_sah_cost(h, &cost);
    maintenance_result(out, result);
    if (!result) fwrite(&cost, sizeof(cost), 1, out);
    for (int i = 0; i < 64; ++i) {
        tbvh_ray r;
        tbvh_ray_init(&r, (i % 8) + .25, (i / 8) + .25, 2, 0., -0., -1, i % 3 ? 3 : 1.5);
        int32_t shadow = tbvh_is_occluded(h, &r);
        int32_t steps = tbvh_intersect(h, &r);
        if (shadow < 0 || steps < 0) abort();
        EMIT_RESULT(&r, shadow, steps);
    }
}

static void check_single_cache(FILE *out)
{
    const char *names[] = {"single-protocol.bvh", "single-protocol.cpu4", "single-protocol.cpu8"};
    // Three native layouts followed by both conversions from embedded BVH2.
    const int src[] = {0, 1, 2, 0, 0};
    const tbvh_layout dst[] = {TBVH_LAYOUT_BVH, TBVH_LAYOUT_BVH4_CPU, TBVH_LAYOUT_BVH8_CPU,
                               TBVH_LAYOUT_BVH4_CPU, TBVH_LAYOUT_BVH8_CPU};
    _Alignas(16) float vertices[192 * 8] = {0};
    single_mesh(vertices, 8, 0);
    for (int i = 0; i < 192; ++i) vertices[i * 8 + 3] = i + .5f;
    uint32_t indices[192];
    for (int i = 0; i < 192; ++i) indices[i] = (63 - i / 3) * 3 + i % 3;
    for (int indexed = 0; indexed < 2; ++indexed) {
        tbvh_geometry g = {vertices, 192, 32, indexed ? indices : NULL, 64};
        for (int i = 0; i < 3; ++i) {
            tbvh_bvh *source;
            if (tbvh_create(dst[i], NULL, &source)) abort();
            tbvh_build_settings s;
            tbvh_build_settings_default(&s);
            s.flags &= ~TBVH_BUILD_THREADED;
            s.optimize_iterations = 5;
            s.presplit_factor = .375f;
            s.min_spatial_overlap = .015625f;
            s.hq_leaf_prims = 3;
            s.hq_bins = 12;
            s.c_int = 1.25f;
            s.c_trav = 1.5f;
            if (tbvh_set_build_settings(source, &s)) abort();
            if (tbvh_build(source, &g, TBVH_QUALITY_DEFAULT)) abort();
            cache_record_file(out, names[i], source);
            tbvh_destroy(source);
        }
        for (int mode = 0; mode < 5; ++mode) {
            const char *name = names[src[mode]];
            tbvh_bvh *h;
            if (tbvh_create(dst[mode], NULL, &h)) abort();
            maintenance_result(out, tbvh_save(h, name));
            if (tbvh_load(h, name, NULL)) abort();
            single_cache_snapshot(out, h);
            tbvh_geometry smaller = g;
            smaller.prim_count = 63;
            maintenance_result(out, tbvh_load(h, name, &smaller));
            single_cache_snapshot(out, h);
            maintenance_result(out, tbvh_load(h, "no-such-tinybvh-cache/file", NULL));
            single_cache_snapshot(out, h);
            if (tbvh_load(h, name, &g)) abort();
            single_cache_snapshot(out, h);
            if (mode == 0) {
                maintenance_result(out, tbvh_load(h, names[1], NULL));
                single_cache_snapshot(out, h);
                tbvh_geometry other = g;
                other.indices = indexed ? NULL : indices;
                maintenance_result(out, tbvh_load(h, name, &other));
                check_inspect_quiet(out, h);
                settings_readback(out, h);
            }
            tbvh_destroy(h);
        }
        for (int mode = 0; mode < 5; ++mode) {
            char rust_path[64];
            snprintf(rust_path, sizeof(rust_path), "rust-single-%d-%d.cache", indexed, src[mode]);
            tbvh_bvh *h;
            if (tbvh_create(dst[mode], NULL, &h)) abort();
            if (tbvh_load(h, rust_path, NULL)) abort();
            single_cache_snapshot(out, h);
            tbvh_destroy(h);
        }
        for (int i = 0; i < 3; ++i) {
            char rust_path[64];
            snprintf(rust_path, sizeof(rust_path), "rust-single-%d-%d.cache", indexed, i);
            if (remove(rust_path) || remove(names[i])) abort();
        }
    }
}
