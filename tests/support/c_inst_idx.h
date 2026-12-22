// Keep instIdx independent of hit.inst. A direct ray carries a different
// active instance in every lane, including high bits in the double path.
static void inst_idx_packets(tbvh_bvh *tree, tbvh_ray *rays)
{
    nested_packets(tree, rays);
    for (int i = 0; i < 64; ++i) EMIT(rays[i].instIdx);
}

#define INSTANCE_RAYS(NAME, REAL, INDEX, MESH, GEOM, BUILD, INSTANCE, INIT, TLAS, RAY, START, SHADOW, TRACE, PACKETS) \
static void NAME(tbvh_layout binary, tbvh_layout packed, tbvh_layout layout) \
{ \
    _Alignas(32) REAL mesh[192 * 4] = {0}; \
    MESH(mesh, 4, 0); \
    GEOM g = {mesh, 192, 4 * sizeof(REAL), NULL, 64}; \
    tbvh_bvh *leaf, *top = NULL; \
    if (tbvh_create(layout, NULL, &leaf) || BUILD(leaf, &g, TBVH_QUALITY_DEFAULT)) abort(); \
    INSTANCE items[2]; \
    if (layout == binary || layout == packed || layout == TBVH_LAYOUT_BVH8_CPU) { \
        INIT(&items[0], 0); INIT(&items[1], 0); \
        items[0].mask = 0; \
        if (tbvh_create(binary, NULL, &top) || TLAS(top, items, 2, &leaf, 1)) abort(); \
    } \
    for (int level = 0; level <= (top != NULL); ++level) { \
        tbvh_bvh *tree = level ? top : leaf; \
        _Alignas(64) RAY rays[64]; \
        for (int i = 0; i < 64; ++i) { \
            START(&rays[i], (i % 8) + .25, (i / 8) + .25, 3, \
                i >= 32 && (i & 1) ? -.03125 : .03125, 0, -1, i % 5 ? 4 : 1); \
            rays[i].instIdx = ~(INDEX)i; \
            rays[i].hit.prim = 111; rays[i].hit.inst = 222 + i; \
            rays[i].hit.u = .125; rays[i].hit.v = .625; \
            RAY r = rays[i]; \
            int32_t shadow = SHADOW(tree, &r); \
            int32_t cost = TRACE(tree, &r); \
            if (shadow < 0 || cost < 0) abort(); \
            EMIT(shadow); EMIT(cost); EMIT(r.hit.t); EMIT(r.hit.u); EMIT(r.hit.v); \
            EMIT(r.hit.prim); EMIT(r.hit.inst); EMIT(r.instIdx); \
        } \
        if (level || layout == packed) PACKETS(tree, rays); \
    } \
    if (top) tbvh_destroy(top); \
    tbvh_destroy(leaf); \
}

#define NO_BUNDLE(tree, rays) ((void)0)
INSTANCE_RAYS(inst_idx_single, float, uint32_t, single_mesh, tbvh_geometry, tbvh_build,
    tbvh_instance, tbvh_instance_init, tbvh_build_tlas, tbvh_ray, tbvh_ray_init,
    tbvh_is_occluded, tbvh_intersect, inst_idx_packets)
INSTANCE_RAYS(inst_idx_double, double, uint64_t, maintenance_mesh, tbvh_geometryd, tbvh_buildd,
    tbvh_instanced, tbvh_instanced_init, tbvh_build_tlasd, tbvh_rayd, tbvh_rayd_init,
    tbvh_is_occludedd, tbvh_intersectd, NO_BUNDLE)
#undef NO_BUNDLE
#undef INSTANCE_RAYS

static void check_inst_idx(void)
{
    const tbvh_layout single[] = { TBVH_LAYOUT_BVH, TBVH_LAYOUT_BVH_GPU, TBVH_LAYOUT_BVH4_CPU,
        TBVH_LAYOUT_BVH4_GPU, TBVH_LAYOUT_BVH8_CPU, TBVH_LAYOUT_BVH8_CWBVH, TBVH_LAYOUT_BVH_DOBB };
    for (int i = 0; i < 7; ++i)
        inst_idx_single(TBVH_LAYOUT_BVH, TBVH_LAYOUT_BVH4_CPU, single[i]);
    for (int i = 101; i <= 102; ++i)
        inst_idx_double(TBVH_LAYOUT_BVH_DOUBLE, TBVH_LAYOUT_BVH4_CPU_DOUBLE, (tbvh_layout)i);
}
