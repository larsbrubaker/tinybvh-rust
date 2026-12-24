// Defer physical release until after destruction so a failed C++ load
// cannot recycle a partially initialized pointer into the next request.
typedef struct {
    tbvh_context base;
    void *ptr[256];
    const void *serialized[2];
    int stale, parallel_calls;
    int live[256], next, deny;
} cache_pool;
static void *cache_alloc(size_t bytes, void *user) {
    cache_pool *p = user;
    int i = p->next++;
    CHECK(i < 256);
    if (i >= 2) printf(" A%zu", bytes);
    if (p->deny && p->deny == i) return NULL;
    p->live[i] = 1;
    return p->ptr[i] = p->base.alloc(bytes, p->base.userdata);
}
static void cache_free(void *ptr, void *user) {
    cache_pool *p = user;
    if (!ptr) return;
    // On a failed packed read, C++ can pass the original saved pointer
    // to the callback. It still belongs to the live source object.
    if (p->deny && (ptr==p->serialized[0] || ptr==p->serialized[1])) { p->stale++; return; }
    for (int i = 0; i < p->next; i++) if (p->ptr[i] == ptr) {
        if (!p->deny) {
            CHECK(p->live[i]);
            printf(" F%d", i);
        }
        p->live[i] = 0;
        return;
    }
    abort();
}
static void status(int32_t code);
static void cache_requests(int dbl, int indexed, tbvh_geometry *g, tbvh_geometryd *gd) {
    for (int external = 0; external < 2; external++) {
        int count = external ? 2 : 3 + indexed;
        for (int trial = 0; trial <= count; trial++) {
            cache_pool p = {0};
            tbvh_context_default(&p.base);
            p.deny = trial ? trial + 1 : 0;
            tbvh_context ctx = {cache_alloc, cache_free, NULL, NULL, NULL, &p};
            tbvh_bvh *h;
            CHECK(!tbvh_create(dbl ? TBVH_LAYOUT_BVH_DOUBLE : TBVH_LAYOUT_BVH, &ctx, &h));
            for (int repeat = 0; repeat < (trial ? 1 : 2); repeat++) {
                int r = dbl ? tbvh_loadd(h, "source", external ? gd : NULL)
                            : tbvh_load(h, "source", external ? g : NULL);
                CHECK(r == (trial ? TBVH_ERROR_OUT_OF_MEMORY : 0));
                puts("");
                status(r);
                tbvh_info info;
                status(tbvh_get_info(h, &info));
            }
            tbvh_destroy(h);
            puts("");
            CHECK(p.next == (trial ? 2 + trial : 2 + 2 * count));
            for (int i = 0; i < p.next; i++) if (p.ptr[i]) {
                if (!trial) CHECK(!p.live[i]);
                p.base.release(p.ptr[i], p.base.userdata);
            }
        }
    }
}
