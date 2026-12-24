// ParallelFor is synchronous. Split even and odd indices between the
// caller and another thread, joining before the payload expires.
#include <pthread.h>
typedef struct {
    uint32_t n;
    void (*fn)(uint32_t,void *);
    void *payload;
} wide_loop;

static void *wide_odd(void *raw) {
    const wide_loop *job = raw;
    for(uint32_t i=1;i<job->n;i+=2) job->fn(i,job->payload);
    return NULL;
}

static void wide_parallel(uint32_t n, void (*fn)(uint32_t,void*), void *payload, void *user) {
    cache_pool *pool=user;
    CHECK(n>1);
    printf(" P%u",n);
    wide_loop job={n,fn,payload};
    pthread_t worker;
    CHECK(!pthread_create(&worker,NULL,wide_odd,&job));
    for(uint32_t i=0;i<n;i+=2) fn(i,payload);
    CHECK(!pthread_join(worker,NULL));
    pool->parallel_calls++;
}

// Run submitted jobs immediately to keep their allocation order deterministic.
// Indexed loops still split work across two threads.
static void wide_submit(void (*fn)(void*), const void *payload, uint32_t size, void *user) {
    (void)user;
    _Alignas(64) unsigned char copy[1024];
    CHECK(size<=sizeof(copy));
    memcpy(copy,payload,size);
    printf(" S");
    fn(copy);
}
static void wide_barrier(void *user) {
    (void)user;
    printf(" B");
}
