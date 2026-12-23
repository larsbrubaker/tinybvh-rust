// ReserveNodes makes three requests. Keep an arena so a broken C handle
// can skip its destructor without leaking the partial allocation here.
typedef struct {
    tbvh_context base;
    void *live[8];
    int next, deny, width;
} build_arena;

static void *build_request(size_t bytes, void *user)
{
    build_arena *a = user;
    int i = a->next++;
    if (i >= 8) abort();
    if (i >= 2) {
        const int n = i < 5 ? 2 : 5;
        const int units[] = {16,1,8};
        if (bytes != (size_t)n * a->width * units[(i-2)%3]) abort();
        if (i >= 5 && (a->live[2] || a->live[3] || a->live[4])) abort();
    }
    if (i == a->deny) return NULL;
    return a->live[i] = a->base.alloc(bytes, a->base.userdata);
}

static void build_release(void *ptr, void *user)
{
    build_arena *a = user;
    for (int i=0; i<a->next; ++i) if (ptr && ptr == a->live[i]) {
        a->live[i] = NULL;
        a->base.release(ptr, a->base.userdata);
        return;
    }
    abort();
}

static void check_build_alloc(FILE *out)
{
    for (int dbl=0; dbl<=1; ++dbl) for (int mode=0; mode<2; ++mode) for (int deny=2; deny<=8; ++deny) {
        build_arena a = {0};
        a.width = dbl ? 8 : 4;
        a.deny = deny;
        tbvh_context_default(&a.base);
        tbvh_context ctx = {build_request, build_release, NULL, NULL, NULL, &a};
        tbvh_bvh *h;
        if (tbvh_create(dbl ? TBVH_LAYOUT_BVH_DOUBLE : TBVH_LAYOUT_BVH, &ctx, &h)) abort();
        tbvh_build_settings settings;
        tbvh_build_settings_default(&settings);
        settings.flags = 0;
        if (tbvh_set_build_settings(h,&settings)) abort();
        _Alignas(16) float f[15][4] = {{0}};
        double d[15][4] = {{0}};
        for (int step=0; step<3; ++step) {
            int n = step == 0 ? 2 : step == 1 ? 1 : 5;
            for (int i=0; i<3*n; ++i) {
                d[i][0] = f[i][0] = 2*(i/3) + (i%3==1);
                d[i][1] = f[i][1] = i%3==2;
                d[i][2] = f[i][2] = step;
            }
            tbvh_geometry g = {f[0], 3*n, sizeof f[0], NULL, n};
            tbvh_geometryd gd = {d[0], 3*n, sizeof d[0], NULL, n};
            tbvh_quality q = step%2 == mode ? TBVH_QUALITY_QUICK : TBVH_QUALITY_DEFAULT;
            tbvh_result r = dbl ? tbvh_buildd(h,&gd,q) : tbvh_build(h,&g,q);
            fputc(a.next,out);
            fputc(tbvh_get_layout(h),out);
            if (r) {
                if (r != TBVH_ERROR_OUT_OF_MEMORY) abort();
                protocol_status(out,r);
                tbvh_info info;
                protocol_status(out,tbvh_get_info(h,&info));
                break;
            }
            for (int j=0; j<2; ++j) {
                const void *ptr;
                size_t bytes;
                if (tbvh_get_buffer(h,(tbvh_buffer)(2*j),&ptr,&bytes)) abort();
                if (ptr != a.live[a.next-3+j]) abort();
            }
            tbvh_ray ray;
            tbvh_rayd rayd;
            tbvh_ray_init(&ray, 2*n-1.75, .25, 7, 0, 0, -1, 10);
            tbvh_rayd_init(&rayd, 2*n-1.75, .25, 7, 0, 0, -1, 10);
            if (dbl ? tbvh_intersectd(h,&rayd)<0 : tbvh_intersect(h,&ray)<0) abort();
            if ((dbl ? rayd.hit.t : ray.hit.t) != 7-step) abort();
            fputc(dbl ? rayd.hit.prim : ray.hit.prim,out);
        }
        tbvh_destroy(h);
        for (int i=0; i<8; ++i) if (a.live[i]) {
            if (i < 2 || deny == 8) abort();
            build_release(a.live[i],&a);
        }
    }
}
