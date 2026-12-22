// Compare CPU visibility of layout buffers and host queries. AMD layouts
// intentionally have no host traversal, so capture errors and unchanged rays.
static void layout_snapshot(FILE *out, tbvh_bvh *tree, int rays)
{
    check_inspect_quiet(out, tree);
    double cost;
    tbvh_result result = tbvh_get_sah_cost(tree, &cost);
    maintenance_result(out, result);
    if (!result) fwrite(&cost, 8, 1, out);
    for (int i = 0; i < rays; ++i) {
        tbvh_ray r;
        tbvh_ray_init(&r, (i % 16) * .5 + .125, (i / 16) * .5 + .125,
            3, -0., 0, -1, i % 5 ? 4 : 2.5);
        int32_t shadow = tbvh_is_occluded(tree, &r);
        if (shadow < 0) protocol_message(out, tbvh_get_last_error());
        int32_t steps = tbvh_intersect(tree, &r);
        if (steps < 0) protocol_message(out, tbvh_get_last_error());
        EMIT_RESULT(&r, shadow, steps);
    }
}

static void check_gpu_layouts(FILE *out)
{
    _Alignas(16) float vertices[192 * 8] = {0};
    uint32_t indices[192];
    for (int i=0; i<192; i++) indices[i] = (63-i/3)*3 + i%3;
    const tbvh_layout layouts[] = {TBVH_LAYOUT_BVH_GPU, TBVH_LAYOUT_BVH4_GPU,
        TBVH_LAYOUT_BVH8_CWBVH, TBVH_LAYOUT_BVH4_AMD_HW, TBVH_LAYOUT_CWBVH8_AMD_HW,
        TBVH_LAYOUT_BVH_DOBB};
    for (int i=0; i<6; ++i) {
        for (int mode=0; mode<4; ++mode) {
            const int stride = mode < 2 ? 4 : 8;
            single_mesh(vertices, stride, 0);
            tbvh_geometry g = {vertices, 192, stride*4, mode%2 ? indices : NULL, 64};
            tbvh_bvh *h;
            if (tbvh_create(layouts[i], NULL, &h)) abort();
            if (!mode) {
                layout_snapshot(out,h,1);
                maintenance_result(out,tbvh_optimize(h,2));
                maintenance_result(out,tbvh_refit(h));
            }
            tbvh_build_settings s;
            tbvh_build_settings_default(&s);
            s.flags &= ~TBVH_BUILD_THREADED;
            s.c_trav = 1.5f;
            s.c_int = 1.25f;
            s.hq_bins = 12;
            if (tbvh_set_build_settings(h,&s)) abort();
            if (tbvh_build(h,&g,TBVH_QUALITY_DEFAULT)) abort();
            layout_snapshot(out,h,256);
            maintenance_result(out,tbvh_build(h,&g,TBVH_QUALITY_QUICK));
            maintenance_result(out,tbvh_refit(h));
            maintenance_result(out,tbvh_optimize(h,2));
            layout_snapshot(out,h,256);
            maintenance_result(out,tbvh_build(h,&g,TBVH_QUALITY_HIGH));
            layout_snapshot(out,h,256);
            if (!mode && (i==0 || i==5)) {
                maintenance_result(out,tbvh_save(h,"no-such-layout-dir/path"));
                maintenance_result(out,tbvh_load(h,"no-such-layout-dir/path",NULL));
            }
            tbvh_destroy(h);
        }
    }
    // A fatal mutating call invalidates the handle, including its layout ID.
    const uint32_t flags[] = {TBVH_BUILD_SPATIAL_SPLITS, TBVH_BUILD_PRESPLIT, 0};
    single_mesh(vertices,4,0);
    for (int i=0;i<3;i++) {
        tbvh_bvh *h;
        if (tbvh_create(TBVH_LAYOUT_BVH_DOBB, NULL, &h)) abort();
        tbvh_build_settings s;
        tbvh_build_settings_default(&s);
        s.flags |= flags[i];
        if (tbvh_set_build_settings(h,&s)) abort();
        tbvh_geometry g = {vertices,192,16,NULL,i==2 ? 1 : 64};
        maintenance_result(out,tbvh_build(h,&g,TBVH_QUALITY_DEFAULT));
        int32_t id = tbvh_get_layout(h);
        fwrite(&id,4,1,out);
        maintenance_result(out,tbvh_refit(h));
        tbvh_destroy(h);
    }
}
