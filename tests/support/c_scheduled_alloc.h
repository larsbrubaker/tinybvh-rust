// Compare allocator and scheduling events on a common timeline. The C
// destructor skips broken objects, so the fixture reclaims partial builds.
typedef struct {
    tbvh_context base;
    void *live[26];
    int next, deny, width, serial;
    int slots[26];
} scheduled_pool;

static void *reserve_storage(size_t bytes, void *user) {
    scheduled_pool *pool = user;
    int i = pool->next++;
    if (i >= 26) abort();
    if (i >= 2) {
        int slot = i;
        if (pool->deny >= 0) {
            if (pool->serial && i>=5) slot++;
        } else if (i==6 || i==25) slot = 5;
        else if (i>=7) slot = 6 + (i-7)%9;
        pool->slots[i] = slot;
        const int words[] = {0,0,16,1,8,1,0,1,1,1,1,6,6,6,6};
        size_t stride = slot == 6 ? 1 : pool->width * words[slot];
        if (bytes != (slot == 5 ? 1 : N) * stride) abort();
        event(200+slot);
    }
    if (i == pool->deny) return NULL;
    return pool->live[i] = pool->base.alloc(bytes,pool->base.userdata);
}

static void release_storage(void *ptr, void *user) {
    scheduled_pool *pool = user;
    for (int i=0; i<pool->next; ++i) if (ptr && pool->live[i] == ptr) {
        pool->live[i] = NULL;
        if (pool->deny < 0 && i >= 5) event(300+pool->slots[i]);
        pool->base.release(ptr,pool->base.userdata);
        return;
    }
    abort();
}

// Reproduce the context contract for payloads whose stack frame has
// returned by the time the barrier runs. Descendants append to the queue.
typedef struct queued_job {
    void (*run)(void *);
    void *payload;
    struct queued_job *next;
} queued_job;
static queued_job *front, *back;
static void enqueue(void (*job)(void*), const void* data, uint32_t size, void* user) {
    (void)user;
    event(101);
    queued_job *item = malloc(sizeof *item);
    if (!item || !(item->payload = malloc(size))) abort();
    memcpy(item->payload, data, size);
    item->run = job;
    item->next = NULL;
    if (back) back->next = item;
    else front = item;
    back = item;
}
static void drain(void *user) {
    barrier(user);
    while (front) {
        queued_job *item = front;
        front = item->next;
        if (!front) back = NULL;
        item->run(item->payload);
        free(item->payload);
        free(item);
    }
}

static tbvh_bvh *scheduled_handle(int wide, scheduled_pool *pool, int deny, int defer) {
    pool->width = wide ? 8 : 4;
    pool->deny = deny;
    tbvh_context_default(&pool->base);
    tbvh_context ctx = {reserve_storage,release_storage,spawn,barrier,reverse,pool};
    if (defer) ctx.spawn = enqueue, ctx.barrier = drain;
    tbvh_bvh *h;
    check(tbvh_create(wide ? TBVH_LAYOUT_BVH_DOUBLE : TBVH_LAYOUT_BVH, &ctx, &h));
    ctx.spawn = NULL;
    ctx.barrier = NULL;
    ctx.parallel_for = NULL;
    return h;
}

static void rejected(tbvh_result);

static void scheduled_failures(int wide) {
    for (int mode=0;mode<3;++mode) for (int deny=2;deny<(mode == 0 ? 6 : mode == 1 ? 15 : 14);++deny) {
        scheduled_pool pool = {0};
        tbvh_bvh *h = scheduled_handle(wide,&pool,deny,0);
        pool.serial = mode == 2;
        tbvh_build_settings s;
        tbvh_build_settings_default(&s);
        s.flags = (mode == 2 ? 0 : TBVH_BUILD_THREADED) | (mode ? TBVH_BUILD_FULL_SWEEP : 0);
        check(tbvh_set_build_settings(h,&s));
        tbvh_geometry g = {points[0],V,sizeof points[0],NULL,N};
        tbvh_geometryd gd = {pointsd[0],V,sizeof pointsd[0],NULL,N};
        tbvh_result r = wide ? tbvh_buildd(h,&gd,TBVH_QUALITY_DEFAULT)
                             : tbvh_build(h,&g,TBVH_QUALITY_DEFAULT);
        if (r != TBVH_ERROR_OUT_OF_MEMORY || pool.next != deny+1) abort();
        event(103);
        rejected(r);
        event(tbvh_get_layout(h));
        tbvh_info info;
        rejected(tbvh_get_info(h,&info));
        tbvh_destroy(h);
        if (pool.live[0] || pool.live[1]) abort();
        for (int i=2;i<deny;++i) if (pool.live[i]) release_storage(pool.live[i],&pool);
    }
}
