static void single_bundle_status(FILE *out, tbvh_bvh *tree, int supported)
{
    _Alignas(64) tbvh_ray rays[64] = {0};
    uint8_t flags[64];
    for (int i = 0; i < 64; ++i) {
        tbvh_ray_init(&rays[i], i % 8 + .125f, i / 8 + .125f, 2, 0, 0, -1, i % 3 ? 4 : 1);
        flags[i] = i % 2;
    }
    int32_t shadow = tbvh_is_occluded_bundle(tree, rays, flags);
    protocol_status(out, shadow);
    int32_t cost = tbvh_intersect_bundle(tree, rays);
    protocol_status(out, cost);
    if ((shadow >= 0) != supported || (cost >= 0) != supported) abort();
    fwrite(flags, 1, 64, out);
    for (int i = 0; i < 64; ++i) {
        fwrite(&rays[i].hit.t, 4, 1, out);
        fwrite(&rays[i].hit.u, 4, 1, out);
        fwrite(&rays[i].hit.v, 4, 1, out);
        fwrite(&rays[i].hit.prim, 4, 1, out);
        fwrite(&rays[i].hit.inst, 4, 1, out);
    }
}

static void check_single_discard(FILE *out)
{
    _Alignas(16) float vertices[64][3][4] = {0};
    for (int i = 0; i < 64; ++i)
        for (int j = 0; j < 3; ++j) {
            vertices[i][j][0] = i % 8 + (j == 1);
            vertices[i][j][1] = i / 8 + (j == 2);
            vertices[i][j][2] = i % 7 * .125f;
        }
    tbvh_geometry g = {&vertices[0][0][0], 192, 16, NULL, 64};
    for (int layout = TBVH_LAYOUT_BVH; layout <= TBVH_LAYOUT_BVH8_CPU; layout += 2) {
        tbvh_bvh *tree;
        tbvh_build_settings s;
        tbvh_build_settings_default(&s);
        s.flags |= TBVH_BUILD_DISCARD_INTERMEDIATES;
        if (tbvh_create((tbvh_layout)layout, NULL, &tree)) abort();
        single_bundle_status(out, tree, 0);
        if (tbvh_set_build_settings(tree, &s)) abort();
        if (tbvh_build(tree, &g, TBVH_QUALITY_DEFAULT)) abort();
        single_bundle_status(out, tree, layout == TBVH_LAYOUT_BVH4_CPU);
        if (layout == TBVH_LAYOUT_BVH) {
            tbvh_destroy(tree);
            continue;
        }
        check_inspect_quiet(out, tree);
        double cost;
        protocol_status(out, tbvh_get_sah_cost(tree, &cost));
        protocol_status(out, tbvh_refit(tree));
        tbvh_ray r = {0};
        tbvh_ray_init(&r, .25, .25, 2, 0, 0, -1, 4);
        protocol_status(out, tbvh_intersect(tree, &r));
        protocol_status(out, tbvh_optimize(tree, 2));
        if (tbvh_get_layout(tree) != 0) abort();
        single_bundle_status(out, tree, 0);
        protocol_status(out, tbvh_optimize(tree, 2));
        protocol_status(out, tbvh_refit(tree));
        protocol_status(out, tbvh_get_sah_cost(tree, &cost));
        protocol_status(out, tbvh_intersect(tree, &r));
        protocol_status(out, tbvh_is_occluded(tree, &r));
        protocol_status(out, tbvh_build(tree, &g, TBVH_QUALITY_DEFAULT));
        protocol_status(out, tbvh_set_build_settings(tree, &s));
        protocol_status(out, tbvh_get_build_settings(tree, &s));
        tbvh_info info;
        protocol_status(out, tbvh_get_info(tree, &info));
        const void *data;
        size_t size;
        protocol_status(out, tbvh_get_buffer(tree, TBVH_BUFFER_NODES, &data, &size));
        tbvh_destroy(tree);
    }
}
