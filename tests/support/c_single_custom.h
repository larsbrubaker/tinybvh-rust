// Sixty-four disks facing +Z. Different radii share the same conservative bounds.
static void disk_bounds(uint32_t p, float *lo, float *hi, void *user)
{
    (void)user;
    lo[0] = p % 8; lo[1] = p / 8; lo[2] = (p % 7) * .125f;
    hi[0] = lo[0] + 1; hi[1] = lo[1] + 1; hi[2] = lo[2] + .125f;
}

static int disk_trace(tbvh_ray *r, uint32_t p, void *user)
{
    float radius = *(float *)user;
    float t = r->O[2] - ((p % 7) * .125f + .0625f);
    float u = r->O[0] - (p % 8 + .5f), v = r->O[1] - (p / 8 + .5f);
    if (t <= 0 || t >= r->hit.t || u * u + v * v > radius * radius) return 0;
    r->hit.t = t; r->hit.u = u; r->hit.v = v;
    // Encode both IDs from the incoming ray. SetHitPrim stamps the actual
    // instance even if the callback leaves a stale ID in the result.
    r->hit.prim = p + (r->hit.inst << 8) + (r->instIdx << 16);
    r->hit.inst = 999;
    return 1;
}

static int disk_shadow(const tbvh_ray *r, uint32_t p, void *user)
{
    tbvh_ray copy = *r;
    return disk_trace(&copy, p, user);
}

static void custom_snapshot(FILE *out, tbvh_bvh *h, int shifted)
{
    check_inspect_quiet(out, h);
    double cost;
    if (tbvh_get_sah_cost(h, &cost)) abort();
    fwrite(&cost, sizeof(cost), 1, out);
    for (int i = 0; i < 256; ++i) {
        tbvh_ray r;
        tbvh_ray_init(&r, (i % 16) * .5f + .125f + (shifted && (i & 2) ? 10 : 0),
            (i / 16) * .5f + .125f, 3, -0.f, 0, -1, i % 5 ? 4 : 2.5f);
        if (i & 1) r.hit.inst = 222;
        r.instIdx = (i & 4) ? 17 : 0;
        int32_t shadow = tbvh_is_occluded(h, &r);
        int32_t steps = tbvh_intersect(h, &r);
        if (shadow < 0 || steps < 0) abort();
        EMIT_RESULT_AT(&r, shadow, steps, (uint32_t)((i & 4) ? 17 : 0));
    }
}

static void check_single_custom(FILE *out)
{
    float small = .25f, large = .4375f;
    _Alignas(16) float boxes[64][8] = {0};
    for (int i = 0; i < 64; ++i) disk_bounds(i, boxes[i], boxes[i]+4, NULL);
    tbvh_bvh *h;
    for (int layout = TBVH_LAYOUT_BVH4_CPU; layout <= TBVH_LAYOUT_BVH8_CPU; layout += 2) {
        if (tbvh_create((tbvh_layout)layout, NULL, &h)) abort();
        maintenance_result(out, tbvh_set_custom_geometry(h, disk_trace, disk_shadow, &small));
        maintenance_result(out, tbvh_build_custom(h, disk_bounds, 64));
        maintenance_result(out, tbvh_build_aabbs(h, boxes[0], 64));
        tbvh_destroy(h);
    }
    if (tbvh_create(TBVH_LAYOUT_BVH, NULL, &h)) abort();
    maintenance_result(out, tbvh_build_custom(h, disk_bounds, 0));
    maintenance_result(out, tbvh_build_aabbs(h, boxes[0], 0));
    if (tbvh_set_custom_geometry(h, disk_trace, disk_shadow, &small)) abort();
    check_inspect_quiet(out,h);
    if (tbvh_build_custom(h, disk_bounds, 64)) abort();
    custom_snapshot(out, h, 0);
    maintenance_result(out, tbvh_save(h, "custom-invalid.bvh"));
    maintenance_result(out, tbvh_refit(h));
    maintenance_result(out, tbvh_optimize(h, 2));
    custom_snapshot(out, h, 0);

    if (tbvh_build_aabbs(h, boxes[0], 64)) abort();
    custom_snapshot(out, h, 0);
    if (tbvh_set_custom_geometry(h, NULL, NULL, NULL)) abort();
    check_inspect_quiet(out, h);
    if (tbvh_build_custom(h, disk_bounds, 64)) abort();
    check_inspect_quiet(out, h);
    cache_record_file(out,"bounds-only.bvh",h);
    if (remove("bounds-only.bvh")) abort();
    if (tbvh_set_custom_geometry(h, disk_trace, disk_shadow, &large)) abort();
    custom_snapshot(out, h, 0);
    tbvh_bvh *top;
    tbvh_instance items[2];
    tbvh_instance_init(items, 0);
    tbvh_instance_init(items+1, 0);
    items[1].transform[3] = 10;
    if (tbvh_create(TBVH_LAYOUT_BVH, NULL, &top) ||
        tbvh_build_tlas(top, items, 2, &h, 1)) abort();
    custom_snapshot(out, top, 1);
    tbvh_destroy(top);

    _Alignas(16) float vertices[192 * 4] = {0};
    single_mesh(vertices, 4, 0);
    tbvh_geometry g = {vertices,192,0,NULL,64};
    if (tbvh_build(h, &g, TBVH_QUALITY_DEFAULT)) abort();
    custom_snapshot(out, h, 0);
    // Callbacks override soup triangles, and clearing restores the mesh.
    if (tbvh_set_custom_geometry(h, disk_trace, disk_shadow, &small)) abort();
    custom_snapshot(out, h, 0);
    maintenance_result(out, tbvh_refit(h));
    custom_snapshot(out, h, 0);
    if (tbvh_set_custom_geometry(h, NULL, NULL, NULL)) abort();
    custom_snapshot(out, h, 0);
    // The indexed traversal branch takes precedence over callbacks.
    uint32_t ids[192];
    for (int i=0;i<192;i++) ids[i] = i;
    g.indices = ids;
    if (tbvh_build(h, &g, TBVH_QUALITY_DEFAULT)) abort();
    if (tbvh_set_custom_geometry(h, disk_trace, disk_shadow, &large)) abort();
    custom_snapshot(out, h, 0);
    maintenance_result(out, tbvh_save(h, "custom-invalid.bvh"));
    if (tbvh_set_custom_geometry(h, NULL, NULL, NULL)) abort();
    custom_snapshot(out, h, 0);
    tbvh_destroy(h);
}
