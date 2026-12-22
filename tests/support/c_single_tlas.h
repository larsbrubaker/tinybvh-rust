// 160 initialized bytes followed by 32 bytes of trailing alignment padding.
static void single_instance_fields(FILE *out, const tbvh_instance *item)
{
    fwrite(item->transform, 4, 16, out);
    fwrite(item->invTransform, 4, 16, out);
    fwrite(item->aabbMin, 4, 3, out);
    fwrite(&item->blasIdx, 4, 1, out);
    fwrite(item->aabbMax, 4, 3, out);
    fwrite(&item->mask, 4, 1, out);
}

static void check_single_tlas(FILE *out)
{
    _Alignas(16) float mesh[3][192 * 4] = {0};
    tbvh_bvh *blas[3], *empty, *top, *bad;
    if (tbvh_create(TBVH_LAYOUT_BVH, NULL, &top) ||
        tbvh_create(TBVH_LAYOUT_BVH4_CPU, NULL, &bad) ||
        tbvh_create(TBVH_LAYOUT_BVH, NULL, &empty)) abort();
    for (int i = 0; i < 3; ++i) {
        single_mesh(mesh[i], 4, i);
        tbvh_geometry g = { mesh[i], 192, 0, NULL, 64 };
        if (tbvh_create((tbvh_layout)(1 + i * 2), NULL, &blas[i]) ||
            tbvh_build(blas[i], &g, TBVH_QUALITY_DEFAULT)) abort();
    }
    tbvh_instance items[12];
    for (int i = 0; i < 12; ++i) {
        tbvh_instance_init(items+i, i / 4);
        single_instance_fields(out, items+i);
        float *m = items[i].transform;
        m[0] = i & 1 ? -1 : 1;
        m[1] = .125;
        m[3] = (i & 1) * 18;
        m[5] = .75;
        m[7] = ((i >> 1) & 1) * 7;
        m[10] = 1.5;
        m[11] = (i / 4) * 2;
        items[i].mask = 1u << (i / 4);
    }
    tbvh_bvh *incomplete[3] = {blas[0], blas[1], empty};
    maintenance_result(out, tbvh_build_tlas(bad, items, 12, blas, 3));
    maintenance_result(out, tbvh_build_tlas(top, items, 0, blas, 3));
    maintenance_result(out, tbvh_build_tlas(top, items, 12, blas, 0));
    maintenance_result(out, tbvh_build_tlas(top, items, 12, incomplete, 3));
    items[6].blasIdx = UINT32_MAX;
    maintenance_result(out, tbvh_build_tlas(top, items, 12, blas, 3));
    items[6].blasIdx = 1;
    if (tbvh_build_tlas(top, items, 12, blas, 3)) abort();
    for (int i = 0; i < 12; ++i) single_instance_fields(out, items+i);
    maintenance_result(out, tbvh_refit(top));
    maintenance_result(out, tbvh_optimize(top, 1));
    check_inspect_quiet(out, top);
    double cost;
    if (tbvh_get_sah_cost(top, &cost)) abort();
    fwrite(&cost, 8, 1, out);
    for (int mask = 0; mask < 8; ++mask) {
        _Alignas(64) tbvh_ray rays[64], shadows[64];
        uint8_t flags[64] = {0};
        for (int i = 0; i < 1024; ++i) {
            tbvh_ray r;
            tbvh_ray_init(&r, (i % 32) * .625f + .125f, (i / 32) * .5f + .125f,
                7, -0.f, 0, -1, i % 5 ? 8.f : 2.5f);
            r.mask = mask;
            if (i % 4 == 0 && (i / 32) % 4 == 0)
                rays[(i / 128) * 8 + (i % 32) / 4] = r;
            int32_t shadow = tbvh_is_occluded(top, &r);
            int32_t steps = tbvh_intersect(top, &r);
            if (shadow < 0 || steps < 0) abort();
            EMIT_RESULT(&r, shadow, steps);
        }
        memcpy(shadows, rays, sizeof(rays));
        int32_t shadow_cost = tbvh_is_occluded_bundle(top, shadows, flags);
        int32_t steps = tbvh_intersect_bundle(top, rays);
        if (shadow_cost < 0 || steps < 0) abort();
        EMIT(shadow_cost);
        EMIT(steps);
        EMIT(flags);
        for (int i = 0; i < 64; ++i) {
            EMIT(rays[i].hit.t);
            EMIT(rays[i].hit.u);
            EMIT(rays[i].hit.v);
            EMIT(rays[i].hit.prim);
            EMIT(rays[i].hit.inst);
        }
    }
    tbvh_destroy(top);
    tbvh_destroy(bad);
    tbvh_destroy(empty);
    tbvh_destroy(blas[0]);
    tbvh_destroy(blas[1]);
    tbvh_destroy(blas[2]);
}
