// 316 initialized bytes followed by four bytes of trailing alignment padding.
static void protocol_instance_fields(FILE *out, const tbvh_instanced *item)
{
    fwrite(item->transform, 8, 16, out);
    fwrite(item->invTransform, 8, 16, out);
    fwrite(item->aabbMin, 8, 3, out);
    fwrite(&item->blasIdx, 8, 1, out);
    fwrite(item->aabbMax, 8, 3, out);
    fwrite(&item->mask, 4, 1, out);
}

static void check_tlas_protocol(FILE *out)
{
    double mesh[2][192 * 3];
    tbvh_bvh *blas[2], *empty, *top, *bad;
    if (tbvh_create(TBVH_LAYOUT_BVH_DOUBLE, NULL, &top) ||
        tbvh_create(TBVH_LAYOUT_BVH4_CPU_DOUBLE, NULL, &bad) ||
        tbvh_create(TBVH_LAYOUT_BVH_DOUBLE, NULL, &empty)) abort();
    for (int i = 0; i < 2; ++i) {
        maintenance_mesh(mesh[i], 3, i);
        tbvh_geometryd g = { mesh[i], 192, 0, NULL, 64 };
        if (tbvh_create((tbvh_layout)(101 + i), NULL, &blas[i]) ||
            tbvh_buildd(blas[i], &g, TBVH_QUALITY_DEFAULT)) abort();
    }
    tbvh_instanced items[8];
    for (int i = 0; i < 8; ++i) {
        tbvh_instanced_init(items+i, i / 4);
        protocol_instance_fields(out, items+i);
        double *m = items[i].transform;
        m[0] = i & 1 ? -1 : 1;
        m[1] = .125;
        m[3] = (i & 1) * 18;
        m[5] = .75;
        m[7] = ((i >> 1) & 1) * 7;
        m[10] = 1.5;
        m[11] = (i / 4) * 2;
        items[i].mask = 1u << (i / 4);
    }
    tbvh_bvh *incomplete[2] = {blas[0], empty};
    maintenance_result(out, tbvh_build_tlasd(bad, items, 8, blas, 2));
    maintenance_result(out, tbvh_build_tlasd(top, items, 0, blas, 2));
    maintenance_result(out, tbvh_build_tlasd(top, items, 8, blas, 0));
    maintenance_result(out, tbvh_build_tlasd(top, items, 8, incomplete, 2));
    items[6].blasIdx = UINT64_MAX;
    maintenance_result(out, tbvh_build_tlasd(top, items, 8, blas, 2));
    items[6].blasIdx = 1;
    if (tbvh_build_tlasd(top, items, 8, blas, 2)) abort();
    for (int i = 0; i < 8; ++i) protocol_instance_fields(out, items+i);
    maintenance_result(out, tbvh_refit(top));
    maintenance_result(out, tbvh_optimize(top, 1));
    maintenance_result(out, tbvh_save(top, "invalid-tlas.bin"));
    check_inspect_quiet(out, top);
    double cost;
    if (tbvh_get_sah_cost(top, &cost)) abort();
    fwrite(&cost, 8, 1, out);
    for (int mask = 0; mask < 4; ++mask)
        for (int i = 0; i < 1024; ++i) {
            tbvh_rayd r;
            tbvh_rayd_init(&r, (i % 32) * .625 + .125, (i / 32) * .5 + .125,
                5, -0., 0, -1, i % 5 ? 6 : 2.5);
            r.mask = mask;
            int32_t shadow = tbvh_is_occludedd(top, &r);
            int32_t steps = tbvh_intersectd(top, &r);
            if (shadow < 0 || steps < 0) abort();
            fwrite(&shadow, 4, 1, out);
            fwrite(&steps, 4, 1, out);
            fwrite(&r.hit.t, 8, 1, out);
            fwrite(&r.hit.u, 8, 1, out);
            fwrite(&r.hit.v, 8, 1, out);
            fwrite(&r.hit.prim, 8, 1, out);
            fwrite(&r.hit.inst, 8, 1, out);
            fwrite(&r.instIdx, 8, 1, out);
        }
    tbvh_destroy(top);
    tbvh_destroy(bad);
    tbvh_destroy(empty);
    tbvh_destroy(blas[0]);
    tbvh_destroy(blas[1]);
}
