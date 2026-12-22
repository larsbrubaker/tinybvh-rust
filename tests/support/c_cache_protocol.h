// Caches are created in the C driver's private working directory.
static void cache_record_file(FILE *out, const char *name, tbvh_bvh *tree)
{
    if (tbvh_save(tree, name)) abort();
    FILE *file = fopen(name, "rb");
    if (!file || fseek(file, 0, SEEK_END)) abort();
    long length = ftell(file);
    if (length <= 0) abort();
    rewind(file);
    uint64_t size = (uint64_t)length;
    fwrite(&size, sizeof(size), 1, out);
    unsigned char data[4096];
    while (length > 0) {
        size_t n = length > (long)sizeof(data) ? sizeof(data) : (size_t)length;
        if (fread(data, 1, n, file) != n || fwrite(data, 1, n, out) != n) abort();
        length -= (long)n;
    }
    if (fclose(file)) abort();
}

static void cache_snapshot(FILE *out, tbvh_bvh *h)
{
    check_inspect_quiet(out, h);
    settings_readback(out, h);
    double cost;
    tbvh_result result = tbvh_get_sah_cost(h, &cost);
    maintenance_result(out, result);
    if (!result) fwrite(&cost, sizeof(cost), 1, out);
    for (int i = 0; i < 64; ++i) {
        tbvh_rayd r;
        tbvh_rayd_init(&r, (i % 8) + .25, (i / 8) + .25, 2, 0., -0., -1, i % 3 ? 3 : 1.5);
        int32_t shadow = tbvh_is_occludedd(h, &r);
        int32_t steps = tbvh_intersectd(h, &r);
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

static void check_cache_protocol(FILE *out)
{
    const char *names[2] = {"double-protocol.bvh", "double-protocol.cpu"};
    double vertices[192 * 4] = {0};
    maintenance_mesh(vertices, 4, 0);
    uint64_t indices[192];
    for (int i = 0; i < 192; ++i) indices[i] = (63 - i / 3) * 3 + i % 3;
    for (int indexed = 0; indexed < 2; ++indexed) {
        tbvh_geometryd g = {vertices, 192, 32, indexed ? indices : NULL, 64};
        for (int i = 0; i < 2; ++i) {
            tbvh_bvh *source;
            if (tbvh_create((tbvh_layout)(101 + i), NULL, &source)) abort();
            tbvh_build_settings s;
            tbvh_build_settings_default(&s);
            s.flags &= ~TBVH_BUILD_THREADED;
            s.optimize_iterations = 5;
            s.hq_bins = 12;
            s.c_int = 1.25f;
            s.c_trav = 1.5f;
            if (tbvh_set_build_settings(source, &s)) abort();
            if (tbvh_buildd(source, &g, TBVH_QUALITY_DEFAULT)) abort();
            cache_record_file(out, names[i], source);
            tbvh_destroy(source);
        }
        for (int mode = 0; mode < 3; ++mode) {
            const char *name = names[mode == 1];
            tbvh_bvh *h;
            if (tbvh_create(mode ? TBVH_LAYOUT_BVH4_CPU_DOUBLE : TBVH_LAYOUT_BVH_DOUBLE, NULL, &h)) abort();
            maintenance_result(out, tbvh_save(h, name));
            if (tbvh_loadd(h, name, NULL)) abort();
            cache_snapshot(out, h);
            tbvh_geometryd smaller = g;
            smaller.prim_count = 63;
            maintenance_result(out, tbvh_loadd(h, name, &smaller));
            cache_snapshot(out, h);
            maintenance_result(out, tbvh_loadd(h, "no-such-tinybvh-cache/file", NULL));
            cache_snapshot(out, h);
            if (tbvh_loadd(h, name, &g)) abort();
            cache_snapshot(out, h);
            if (mode == 0) {
                maintenance_result(out, tbvh_loadd(h, names[1], NULL));
                cache_snapshot(out, h);
                tbvh_geometryd other = g;
                other.indices = indexed ? NULL : indices;
                maintenance_result(out, tbvh_loadd(h, name, &other));
                check_inspect_quiet(out, h);
                settings_readback(out, h);
            }
            tbvh_destroy(h);
        }
        for (int mode = 0; mode < 3; ++mode) {
            char rust_path[64];
            snprintf(rust_path, sizeof(rust_path), "rust-double-%d-%d.cache", indexed, mode == 1);
            tbvh_bvh *h;
            if (tbvh_create(mode ? TBVH_LAYOUT_BVH4_CPU_DOUBLE : TBVH_LAYOUT_BVH_DOUBLE, NULL, &h)) abort();
            if (tbvh_loadd(h, rust_path, NULL)) abort();
            cache_snapshot(out, h);
            tbvh_destroy(h);
            if (mode && remove(rust_path)) abort();
        }
        if (remove(names[0]) || remove(names[1])) abort();
    }
}
