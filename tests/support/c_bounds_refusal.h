// Refuse each allocation on a fresh builder and after a smaller build.
// A broken handle skips its C++ destructor. Track the arena independently
// so the fixture can free any remaining blocks without touching the handle.
#include <string.h>
typedef struct {
    void *live[12];
    int total, phase, deny, width;
} bounds_arena;

static void *reserve_bounds(size_t bytes, void *user) {
    bounds_arena *a = user;
    if (a->phase >= 0) {
        int step = a->phase++;
        size_t sizes[] = { sizeof(void *), 16ull*N*a->width, (size_t)N*a->width,
                           8ull*N*a->width, (size_t)a->width };
        if (step > 4 || bytes != sizes[step]) abort();
        if (step == a->deny) return NULL;
    }
    if (a->total == 12) abort();
    return a->live[a->total++] = base.alloc(bytes, base.userdata);
}

static void release_bounds(void *ptr, void *user) {
    bounds_arena *a = user;
    for (int i=0; i<a->total; ++i) if (ptr && ptr == a->live[i]) {
        a->live[i] = NULL;
        base.release(ptr, base.userdata);
        return;
    }
    abort();
}

static void error_record(tbvh_result result) {
    putchar(result);
    const char *message = tbvh_get_last_error();
    fwrite(message, 1, strlen(message)+1, stdout);
}

// Four distinct placement patterns repeat throughout the array. Check
// every record, including the final one, without serializing any padding.
#define CHECK_RECORDS(T, array) do { \
    const size_t len = offsetof(T, mask) + sizeof(uint32_t); \
    for (int i=0; i<4; ++i) fwrite(array+i, 1, len, stdout); \
    for (int i=4; i<N; ++i) if (memcmp(array+i, array+(i%4), len)) abort(); \
} while (0)

static void refuse_bounds(int dbl, tbvh_bvh *blas, const tbvh_build_settings *settings) {
    for (int mode=dbl ? 2 : 0; mode<=2; ++mode)
    for (int grow=0; grow<=1; ++grow)
    for (int deny=(mode == 2 ? 0 : 1); deny<=4; ++deny) {
        bounds_arena arena = {0};
        arena.width = dbl ? 8 : 4;
        arena.deny = deny;
        arena.phase = -1;
        tbvh_context ctx = {reserve_bounds, release_bounds, spawn, barrier, NULL, &arena};
        tbvh_bvh *h;
        if (tbvh_create(dbl ? TBVH_LAYOUT_BVH_DOUBLE : TBVH_LAYOUT_BVH, &ctx, &h)) abort();
        if (tbvh_set_build_settings(h, settings)) abort();
        tbvh_instance initial;
        tbvh_instanced initial_d;
        tbvh_instance_init(&initial,0);
        tbvh_instanced_init(&initial_d,0);
        if (grow && (dbl ? tbvh_build_tlasd(h,&initial_d,1,&blas,1)
                         : tbvh_build_tlas(h,&initial,1,&blas,1))) abort();
        if (mode == 2) for (int i=0; i<N; ++i) {
            int k = i%4;
            if (dbl) {
                tbvh_instanced_init(items_d+i,0);
                items_d[i].transform[0] = k%2 ? -2 : 1;
                items_d[i].transform[3] = k-3;
                items_d[i].transform[11] = 2*k+1;
                items_d[i].mask = 0x80000001u << k;
            } else {
                tbvh_instance_init(items+i,0);
                items[i].transform[0] = k%2 ? -2 : 1;
                items[i].transform[3] = k-3;
                items[i].transform[11] = 2*k+1;
                items[i].mask = 0x80000001u << k;
            }
        }
        next = 0;
        arena.phase = mode == 2 ? 0 : 1;
        tbvh_result status;
        if (mode == 0) status = tbvh_build_custom(h,bounds,N);
        else if (mode == 1) status = tbvh_build_aabbs(h,boxes[0],N);
        else status = dbl ? tbvh_build_tlasd(h,items_d,N,&blas,1)
                          : tbvh_build_tlas(h,items,N,&blas,1);
        if (arena.phase != deny+1 || status != TBVH_ERROR_OUT_OF_MEMORY) abort();
        error_record(status);
        putchar(tbvh_get_layout(h));
        tbvh_info info;
        error_record(tbvh_get_info(h,&info));
        fwrite(&next,sizeof next,1,stdout);
        if (mode == 2) {
            if (dbl) CHECK_RECORDS(tbvh_instanced,items_d);
            else CHECK_RECORDS(tbvh_instance,items);
        }
        tbvh_destroy(h);
        for (int i=0; i<arena.total; ++i) if (arena.live[i]) {
            if (i<2 || deny==0) abort();
            base.release(arena.live[i],base.userdata);
        }
    }
}
#undef CHECK_RECORDS
