// Reject just the next BLAS list allocation, before Build writes any fields.
typedef struct {
    tbvh_context base;
    int reject;
} tlas_alloc_state;

static void *tlas_alloc(size_t size, void *user)
{
    tlas_alloc_state *state = user;
    if (state->reject) {
        if (size != sizeof(void *)) abort();
        state->reject = 0;
        return NULL;
    }
    return state->base.alloc(size, state->base.userdata);
}

static void tlas_release(void *ptr, void *user)
{
    tlas_alloc_state *state = user;
    state->base.release(ptr, state->base.userdata);
}

static void check_tlas_alloc(FILE *out)
{
    _Alignas(16) float f[3][4] = {{0}, {1,0,0,0}, {0,1,0,0}};
    double d[3][4] = {{0}, {1,0,0,0}, {0,1,0,0}};
    tbvh_geometry g = {f[0], 3, sizeof f[0], NULL, 1};
    tbvh_geometryd gd = {d[0], 3, sizeof d[0], NULL, 1};
    for (int dbl = 0; dbl < 2; ++dbl) {
        tlas_alloc_state state = {0};
        tbvh_context_default(&state.base);
        tbvh_context ctx = {tlas_alloc, tlas_release, NULL, NULL, NULL, &state};
        tbvh_bvh *top, *blas;
        tbvh_layout layout = dbl ? TBVH_LAYOUT_BVH_DOUBLE : TBVH_LAYOUT_BVH;
        if (tbvh_create(layout, NULL, &blas) || tbvh_create(layout, &ctx, &top)) abort();
        if (dbl ? tbvh_buildd(blas, &gd, TBVH_QUALITY_DEFAULT)
                : tbvh_build(blas, &g, TBVH_QUALITY_DEFAULT)) abort();

        // The active instance remains borrowed while we try to replace it.
        tbvh_instance old, next;
        tbvh_instanced oldd, nextd;
        tbvh_instance_init(&old, 0);
        tbvh_instanced_init(&oldd, 0);
        if (dbl ? tbvh_build_tlasd(top, &oldd, 1, &blas, 1)
                : tbvh_build_tlas(top, &old, 1, &blas, 1)) abort();
        tbvh_instance_init(&next, 0);
        tbvh_instanced_init(&nextd, 0);
        next.transform[11] = nextd.transform[11] = 1;
        state.reject = 1;
        for (int step = 0; step < 3; ++step) {
            next.blasIdx = nextd.blasIdx = step == 0;
            tbvh_result status = dbl ? tbvh_build_tlasd(top, &nextd, 1, &blas, 1)
                                     : tbvh_build_tlas(top, &next, 1, &blas, 1);
            if (state.reject != (step == 0)) abort();
            maintenance_result(out, status);
            if (dbl) {
                protocol_instance_fields(out, &nextd);
                tbvh_rayd ray;
                tbvh_rayd_init(&ray, .25, .25, 2, 0, 0, -1, 4);
                int32_t cost = tbvh_intersectd(top, &ray);
                fwrite(&cost, 4, 1, out);
                fwrite(&ray.hit.t, 8, 1, out);
            } else {
                single_instance_fields(out, &next);
                tbvh_ray ray;
                tbvh_ray_init(&ray, .25, .25, 2, 0, 0, -1, 4);
                int32_t cost = tbvh_intersect(top, &ray);
                fwrite(&cost, 4, 1, out);
                fwrite(&ray.hit.t, 4, 1, out);
            }
        }
        tbvh_destroy(top);
        tbvh_destroy(blas);
    }
}
