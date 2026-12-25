// Record requests, actual releases and errors in the order seen by the caller.
// Storage sizes are language dependent. Check the identity of every freed block.
typedef struct {
    tbvh_context base;
    FILE *out;
    int next, deny;
    void *live[7];
    int list, pool_index;
} create_pool;

static void *create_request(size_t size, void *user)
{
    create_pool *p = user;
    int i = p->next++;
    if (!size) abort();
    if (i >= 2) {
        // Only the first allocation after validating the TLAS is its list.
        if (!p->list) {
            if (!p->pool_index) return p->base.alloc(size, p->base.userdata);
            i = p->pool_index++;
            if (i >= 7) abort(); // same-size rebuild must reuse all three pools
        } else {
            if (size != 2 * sizeof(void *)) abort();
            i = p->list;
            p->list = 0;
        }
    }
    fputc('A' + i, p->out);
    if (i == p->deny) return NULL;
    return p->live[i] = p->base.alloc(size, p->base.userdata);
}

static void create_release(void *ptr, void *user)
{
    create_pool *p = user;
    if (!ptr) abort();
    for (int i = 0; i < 7; ++i) if (ptr == p->live[i]) {
        fputc('a' + i, p->out);
        p->live[i] = NULL;
        break;
    }
    p->base.release(ptr, p->base.userdata);
}

static void scene_storage(create_pool *p, tbvh_bvh *h, int dbl)
{
    _Alignas(16) float f[3][4] = {{0}, {1,0,0,0}, {0,1,0,0}};
    double d[3][4] = {{0}, {1,0,0,0}, {0,1,0,0}};
    tbvh_geometry g = {f[0], 3, sizeof f[0], NULL, 1};
    tbvh_geometryd gd = {d[0], 3, sizeof d[0], NULL, 1};
    tbvh_bvh *leaf;
    if (tbvh_create(tbvh_get_layout(h), NULL, &leaf)) abort();
    if (dbl ? tbvh_buildd(leaf, &gd, TBVH_QUALITY_DEFAULT)
            : tbvh_build(leaf, &g, TBVH_QUALITY_DEFAULT)) abort();
    tbvh_bvh *blases[2] = {leaf,leaf};
    p->pool_index = 4;
    tbvh_instance placements[4];
    tbvh_instanced placementsd[4];
    for (int i = 0; i < 4; ++i) {
        // Initial build, invalid index, allocation failure, replacement.
        const int id = i == 1 ? 2 : 1;
        tbvh_instance_init(placements+i, id);
        tbvh_instanced_init(placementsd+i, id);
        placements[i].transform[11] = placementsd[i].transform[11] = i;
        p->list = i == 0 ? 2 : 3;
        p->deny = i == 2 ? 3 : -1;
        tbvh_result code = dbl ? tbvh_build_tlasd(h, placementsd+i, 1, blases, 2)
                               : tbvh_build_tlas(h, placements+i, 1, blases, 2);
        if (!!p->list != (i == 1)) abort();
        p->list = 0;
        protocol_status(p->out, code);
        if (dbl) {
            tbvh_rayd ray;
            tbvh_rayd_init(&ray, .25, .25, 5, 0, 0, -1, 10);
            if (tbvh_intersectd(h,&ray) < 0) abort();
            fwrite(&ray.hit.t, 8, 1, p->out);
        } else {
            tbvh_ray ray;
            tbvh_ray_init(&ray, .25, .25, 5, 0, 0, -1, 10);
            if (tbvh_intersect(h,&ray) < 0) abort();
            fwrite(&ray.hit.t, 4, 1, p->out);
        }
    }
    tbvh_destroy(h);
    tbvh_destroy(leaf);
}

static void broken_storage(create_pool *p, tbvh_bvh *h)
{
    _Alignas(16) float f[3][4] = {{0}, {1,0,0,0}, {0,1,0,0}};
    tbvh_geometry g = {f[0], 3, sizeof f[0], NULL, 1};
    tbvh_build_settings s;
    tbvh_build_settings_default(&s);
    s.flags = TBVH_BUILD_SPATIAL_SPLITS;
    if (tbvh_set_build_settings(h, &s)) abort();
    protocol_status(p->out, tbvh_build(h, &g, TBVH_QUALITY_DEFAULT));
    fputc(tbvh_get_layout(h), p->out);
    tbvh_destroy(h);
}

static void check_create_alloc(FILE *out)
{
    tbvh_set_error_callback(protocol_callback, out);
    const int layouts[] = {0,1,2,3,4,5,6,7,8,9,101,102};
    for (size_t j=0; j<sizeof layouts/sizeof *layouts; ++j)
        for (int deny=0; deny<3; ++deny) {
            create_pool p = {0};
            p.deny = deny;
            p.out = out;
            tbvh_context_default(&p.base);
            tbvh_context ctx = {create_request, create_release, NULL, NULL, NULL, &p};
            tbvh_bvh *h = NULL;
            tbvh_result result = tbvh_create((tbvh_layout)layouts[j], &ctx, &h);
            if ((result == TBVH_SUCCESS) != (h != NULL)) abort();
            protocol_status(out, result);
            fputc(tbvh_get_layout(h), out);
            if (h && (layouts[j] == 1 || layouts[j] == 101)) scene_storage(&p,h,layouts[j] == 101);
            else if (h && layouts[j] == 9) broken_storage(&p,h);
            else tbvh_destroy(h);
            for (int i = 0; i < 7; ++i) if (p.live[i]) abort();
        }
    tbvh_set_error_callback(NULL, NULL);
}
