// A failed cost query leaves the handle intact. A fatal Optimize poisons it.
static void check_discard(FILE *out)
{
    tbvh_bvh *tree;
    tbvh_build_settings s;
    tbvh_build_settings_default(&s);
    s.flags |= TBVH_BUILD_DISCARD_INTERMEDIATES;
    if (tbvh_create(TBVH_LAYOUT_BVH4_CPU_DOUBLE, NULL, &tree)) abort();
    if (tbvh_set_build_settings(tree, &s)) abort();
    double vertices[192 * 3];
    maintenance_mesh(vertices, 3, 0);
    tbvh_geometryd g = {vertices, 192, 24, NULL, 64};
    if (tbvh_buildd(tree, &g, TBVH_QUALITY_DEFAULT)) abort();
    check_inspect_quiet(out, tree);
    double cost;
    protocol_status(out, tbvh_get_sah_cost(tree, &cost));
    protocol_status(out, tbvh_refit(tree));
    tbvh_rayd r;
    tbvh_rayd_init(&r, .25, .25, 2, 0, 0, -1, 4);
    protocol_status(out, tbvh_intersectd(tree, &r));
    protocol_status(out, tbvh_optimize(tree, 2));
    if (tbvh_get_layout(tree) != 0) abort();
    protocol_status(out, tbvh_optimize(tree, 2));
    protocol_status(out, tbvh_refit(tree));
    protocol_status(out, tbvh_get_sah_cost(tree, &cost));
    protocol_status(out, tbvh_intersectd(tree, &r));
    protocol_status(out, tbvh_is_occludedd(tree, &r));
    protocol_status(out, tbvh_buildd(tree, &g, TBVH_QUALITY_DEFAULT));
    protocol_status(out, tbvh_set_build_settings(tree, &s));
    protocol_status(out, tbvh_get_build_settings(tree, &s));
    tbvh_info info;
    protocol_status(out, tbvh_get_info(tree, &info));
    const void *data;
    size_t size;
    protocol_status(out, tbvh_get_buffer(tree, TBVH_BUFFER_NODES, &data, &size));
    tbvh_destroy(tree);
}
