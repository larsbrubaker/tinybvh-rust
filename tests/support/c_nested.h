// Masks 1 and 2 select opposite slots in each level. The hit must name
// the placement nearest the geometry, in both scalar and packet traversal.
static void nested_packets(tbvh_bvh *top, tbvh_ray *rays)
{
    uint8_t flags[64];
    int32_t shadow = tbvh_is_occluded_bundle(top, rays, flags);
    int32_t cost = tbvh_intersect_bundle(top, rays);
    if (shadow < 0 || cost < 0) abort();
    EMIT(shadow);
    EMIT(cost);
    EMIT(flags);
    for (int i = 0; i < 64; ++i) {
        EMIT(rays[i].hit.t); EMIT(rays[i].hit.u); EMIT(rays[i].hit.v);
        EMIT(rays[i].hit.prim); EMIT(rays[i].hit.inst);
    }
}

#define NESTED(NAME, REAL, MESH, GEOM, BUILD, INSTANCE, INIT, TLAS, RAY, START, SHADOW, TRACE, PACKETS) \
static void NAME(tbvh_layout binary, tbvh_layout bottom) \
{ \
    _Alignas(32) REAL mesh[192 * 4] = {0}; \
    MESH(mesh, 4, 0); \
    GEOM g = {mesh, 192, 4 * sizeof(REAL), NULL, 64}; \
    tbvh_bvh *leaf, *mid, *top; \
    INSTANCE inner[2], outer[2]; \
    for (int i = 0; i < 2; ++i) { \
        INIT(&inner[i], 0); INIT(&outer[i], 0); \
        inner[i].mask = 2 - i; outer[i].mask = 1 + i; \
        inner[i].transform[3] = 2; outer[i].transform[7] = -2; \
    } \
    if (tbvh_create(bottom, NULL, &leaf) || BUILD(leaf, &g, TBVH_QUALITY_DEFAULT) || \
        tbvh_create(binary, NULL, &mid) || TLAS(mid, inner, 2, &leaf, 1) || \
        tbvh_create(binary, NULL, &top) || TLAS(top, outer, 2, &mid, 1)) abort(); \
    for (int mask = 0; mask < 4; ++mask) { \
        _Alignas(64) RAY rays[64]; \
        for (int i = 0; i < 64; ++i) { \
            START(&rays[i], (i % 8) + 2.25, (i / 8) - 1.75, 3, \
                (i >= 32 && (i & 1)) ? -.03125 : .03125, 0, -1, i % 5 ? 4 : 1); \
            rays[i].mask = mask; \
            rays[i].hit.prim = 111; rays[i].hit.inst = 222; \
            RAY r = rays[i]; \
            int32_t shadow = SHADOW(top, &r); \
            int32_t cost = TRACE(top, &r); \
            if (shadow < 0 || cost < 0) abort(); \
            EMIT_RESULT(&r, shadow, cost); \
        } \
        PACKETS(top, rays); \
    } \
    tbvh_destroy(top); tbvh_destroy(mid); tbvh_destroy(leaf); \
}

#define NO_PACKETS(top, rays) ((void)0)
NESTED(nested_single, float, single_mesh, tbvh_geometry, tbvh_build, tbvh_instance,
    tbvh_instance_init, tbvh_build_tlas, tbvh_ray, tbvh_ray_init,
    tbvh_is_occluded, tbvh_intersect, nested_packets)
NESTED(nested_double, double, maintenance_mesh, tbvh_geometryd, tbvh_buildd, tbvh_instanced,
    tbvh_instanced_init, tbvh_build_tlasd, tbvh_rayd, tbvh_rayd_init,
    tbvh_is_occludedd, tbvh_intersectd, NO_PACKETS)
#undef NO_PACKETS
#undef NESTED

static void check_nested(void)
{
    nested_double(TBVH_LAYOUT_BVH_DOUBLE, TBVH_LAYOUT_BVH_DOUBLE);
    nested_double(TBVH_LAYOUT_BVH_DOUBLE, TBVH_LAYOUT_BVH4_CPU_DOUBLE);
    nested_single(TBVH_LAYOUT_BVH, TBVH_LAYOUT_BVH);
    nested_single(TBVH_LAYOUT_BVH, TBVH_LAYOUT_BVH4_CPU);
    nested_single(TBVH_LAYOUT_BVH, TBVH_LAYOUT_BVH8_CPU);
}
