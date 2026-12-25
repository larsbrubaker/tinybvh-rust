// Neither ray_init nor traversal owns the hit's application fields.
// Compare the address to the original locally, never write it to the stream.
#include <stddef.h>
static unsigned char aux_tags[64];

#define RAY_RECORD_LAYOUT(R,H) do { \
    uint32_t fields[] = {sizeof(R), _Alignof(R), offsetof(R,O), offsetof(R,mask), \
        offsetof(R,D), offsetof(R,instIdx), offsetof(R,rD), offsetof(R,hit), \
        sizeof(H), _Alignof(H), offsetof(H,inst), offsetof(H,t), offsetof(H,u), \
        offsetof(H,v), offsetof(H,prim), offsetof(H,auxData), offsetof(H,user)}; \
    EMIT(fields); \
} while (0)

#define SNAPSHOT_RAY(r, lane) do { \
    if ((r).hit.auxData != &aux_tags[lane]) abort(); \
    EMIT((r).O); EMIT((r).mask); EMIT((r).D); EMIT((r).instIdx); EMIT((r).rD); \
    EMIT((r).hit.inst); EMIT((r).hit.t); EMIT((r).hit.u); EMIT((r).hit.v); \
    EMIT((r).hit.prim); EMIT((r).hit.user.u8); \
} while (0)

static void ray_record_bundle(tbvh_bvh *h, tbvh_ray *rays) {
    uint8_t flags[64] = {0};
    int32_t occlusion = tbvh_is_occluded_bundle(h, rays, flags);
    int32_t closest = tbvh_intersect_bundle(h, rays);
    if (occlusion < 0 || closest < 0) abort();
    EMIT(occlusion); EMIT(flags); EMIT(closest);
    for (int i=0; i<64; ++i) SNAPSHOT_RAY(rays[i], i);
}
static void no_double_bundle(tbvh_bvh *h, tbvh_rayd *rays) { (void)h; (void)rays; }

#define CHECK_RECORDS(NAME, F, R, H, G, LAYOUT, INIT, SET, BUILD, TRACE, SHADOW, BUNDLE) \
static void NAME(void) { \
    RAY_RECORD_LAYOUT(R,H); \
    R rays[64] = {0}; \
    _Alignas(16) F vertices[64][3][4] = {0}; \
    for (int i=0; i<64; ++i) { \
        for (int j=0; j<3; ++j) { \
            vertices[i][j][0] = i%8 + (j == 1); \
            vertices[i][j][1] = i/8 + (j == 2); \
            vertices[i][j][2] = (i%7)*0.125; \
        } \
        R *r = rays+i; \
        r->hit.auxData = &aux_tags[i]; \
        for (int k=0; k<56; ++k) r->hit.user.u8[k] = (uint8_t)(197*i + 31*k); \
        r->hit.prim = 123; r->hit.inst = 456; r->hit.u = 2; r->hit.v = 3; \
        r->mask = 0; r->instIdx = 17; \
        INIT(r, i%8 + 0.125, i/8 + 0.125, 2, 1, -0., 0, i%3 ? 4 : 1); \
        SNAPSHOT_RAY(*r,i); \
        r->mask = 0xfe000000u + i; r->instIdx = 17+i; \
        r->hit.prim = 900+i; r->hit.inst = 700+i; r->hit.u = -0.; r->hit.v = -1; \
        SET(r, i%2 ? -0. : 0., 0., -1.); \
        SNAPSHOT_RAY(*r,i); \
    } \
    tbvh_bvh *h = NULL; \
    if (tbvh_create(LAYOUT,NULL,&h)) abort(); \
    if (TRACE(h,rays) != -TBVH_ERROR_NOT_BUILT) abort(); \
    SNAPSHOT_RAY(rays[0],0); \
    G g = {&vertices[0][0][0],192,4*sizeof(F),NULL,64}; \
    if (BUILD(h,&g,TBVH_QUALITY_DEFAULT)) abort(); \
    for (int i=0; i<64; ++i) { \
        R r = rays[i]; \
        int32_t shadow = SHADOW(h,&r); \
        int32_t cost = TRACE(h,&r); \
        if (shadow < 0 || cost < 0) abort(); \
        EMIT(shadow); EMIT(cost); SNAPSHOT_RAY(r,i); \
    } \
    BUNDLE(h,rays); \
    tbvh_destroy(h); \
}

CHECK_RECORDS(single_records, float, tbvh_ray, tbvh_hit, tbvh_geometry, TBVH_LAYOUT_BVH4_CPU,
    tbvh_ray_init, tbvh_ray_set_dir, tbvh_build, tbvh_intersect, tbvh_is_occluded, ray_record_bundle)
CHECK_RECORDS(double_records, double, tbvh_rayd, tbvh_hitd, tbvh_geometryd, TBVH_LAYOUT_BVH4_CPU_DOUBLE,
    tbvh_rayd_init, tbvh_rayd_set_dir, tbvh_buildd, tbvh_intersectd, tbvh_is_occludedd, no_double_bundle)
#undef RAY_RECORD_LAYOUT
#undef SNAPSHOT_RAY
#undef CHECK_RECORDS

// Sweep both signs and every exponent, including the reciprocal clamp
// thresholds and quiet NaNs. Do not construct signaling NaNs.
static void ray_reciprocals(void) {
    const uint32_t frac32[] = {0,1,0x400000,0x7fffff};
    const uint64_t frac64[] = {0,1,UINT64_C(1)<<51,(UINT64_C(1)<<52)-1};
    for (uint32_t e=0; e<512; ++e) for (int j=0; j<4; ++j) {
        if (j==1 && (e&255)==255) continue;
        const uint32_t bits = (e << 23) | frac32[j];
        float x;
        memcpy(&x,&bits,sizeof x);
        const float r = tbvh_safe_rcp(x);
        EMIT(r);
    }
    for (uint64_t e=0; e<4096; ++e) for (int j=0; j<4; ++j) {
        if (j==1 && (e&2047)==2047) continue;
        const uint64_t bits = (e << 52) | frac64[j];
        double x;
        memcpy(&x,&bits,sizeof x);
        const double r = tbvh_safe_rcpd(x);
        EMIT(r);
    }
}
