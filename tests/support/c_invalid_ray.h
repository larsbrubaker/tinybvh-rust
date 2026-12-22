// VALIDATE_RAY evaluates the left-to-right sum of D, hit.t and O.
// Serialize only named fields. Fresh and built layouts have different error
// precedence and a fatal read must not poison the handle.
#include <float.h>
#include <math.h>

static void invalid_ray_status(FILE *out, int32_t value)
{
    fwrite(&value, 4, 1, out);
    if (value < 0) protocol_message(out, tbvh_get_last_error());
}

#define INVALID_PROBE(NAME, REAL, MAXIMUM, RAY, INIT, SHADOW, TRACE) \
static void NAME(FILE *out, tbvh_bvh *h, int kind) \
{ \
    for (int i=0; i<(kind==1 ? 1 : kind==2 ? 14 : 12); ++i) { \
        REAL origin[3]={.25,.25,3}, direction[3]={-0.,0,-1}, limit=4; \
        if (i<3) direction[i]=NAN; \
        else if (i<6) origin[i-3]=NAN; \
        else if (i==6) limit=NAN; \
        else if (i==7) limit=INFINITY, origin[0]=-INFINITY; \
        else if (i==8) direction[0]=direction[1]=MAXIMUM, limit=-INFINITY; \
        else if (i==9) origin[0]=100; \
        else if (i==10) limit=INFINITY; \
        /* CWBVH omits VALIDATE_RAY. Exercise an invalid limit on a clear miss. */ \
        if (kind==0 && tbvh_get_layout(h)==TBVH_LAYOUT_BVH8_CWBVH && i<9) { \
            if (i!=6) continue; \
            origin[0]=100; \
        } \
        if (i>=12) origin[0]=INFINITY; \
        RAY r={0}; \
        INIT(&r,origin[0],origin[1],origin[2],direction[0],direction[1],direction[2],limit); \
        if (i==13) r.mask=0; \
        r.hit.u=i==9 ? NAN : .875; r.hit.v=i==9 ? -NAN : .125; \
        r.hit.prim=111; r.hit.inst=222; r.instIdx=17; \
        EMIT(r.O); EMIT(r.D); EMIT(r.hit.t); EMIT(r.hit.u); EMIT(r.hit.v); \
        int32_t shadow=SHADOW(h,&r); \
        invalid_ray_status(out,shadow); \
        int32_t steps=TRACE(h,&r); \
        invalid_ray_status(out,steps); \
        EMIT(r.O); EMIT(r.D); EMIT(r.mask); EMIT(r.hit.t); EMIT(r.hit.u); EMIT(r.hit.v); \
        EMIT(r.hit.prim); EMIT(r.hit.inst); \
        EMIT(r.instIdx); if (!tbvh_get_layout(h)) abort(); \
    } \
}

INVALID_PROBE(invalid_single, float, FLT_MAX, tbvh_ray, tbvh_ray_init, tbvh_is_occluded, tbvh_intersect)
INVALID_PROBE(invalid_double, double, DBL_MAX, tbvh_rayd, tbvh_rayd_init, tbvh_is_occludedd, tbvh_intersectd)
#undef INVALID_PROBE

static void check_invalid_rays(FILE *out)
{
    _Alignas(16) float fv[192*4]={0};
    _Alignas(32) double dv[192*4]={0};
    single_mesh(fv,4,0);
    maintenance_mesh(dv,4,0);
    const tbvh_geometry f={fv,192,0,NULL,64};
    const tbvh_geometryd d={dv,192,4*sizeof(double),NULL,64};
    for (int i=1;i<=11;++i) {
        tbvh_layout layout=(tbvh_layout)(i<=9 ? i : i+91);
        const int dbl=i>9;
        void (*probe)(FILE*,tbvh_bvh*,int)=dbl ? invalid_double : invalid_single;
        tbvh_bvh *h;
        if (tbvh_create(layout,NULL,&h)) abort();
        probe(out,h,1);
        if (dbl ? tbvh_buildd(h,&d,TBVH_QUALITY_DEFAULT) : tbvh_build(h,&f,TBVH_QUALITY_DEFAULT)) abort();
        probe(out,h,0);
        if (i==1 || i==3 || dbl) {
            tbvh_bvh *top;
            tbvh_instance item;
            tbvh_instanced itemd;
            tbvh_instance_init(&item,0);
            tbvh_instanced_init(&itemd,0);
            if (tbvh_create(dbl ? TBVH_LAYOUT_BVH_DOUBLE : TBVH_LAYOUT_BVH,NULL,&top)) abort();
            if (dbl ? tbvh_build_tlasd(top,&itemd,1,&h,1) : tbvh_build_tlas(top,&item,1,&h,1)) abort();
            probe(out,top,2);
            tbvh_destroy(top);
        }
        tbvh_destroy(h);
    }
}
