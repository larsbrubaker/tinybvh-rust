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

// Each callback owns a copy until its thread exits. Only the root waits.
// Keep handles in fixed slots so that descendant submissions cannot move a
// live payload. The mutex protects publication, never execution or joining.
typedef struct {
    pthread_t thread;
    unsigned parent;
    void (*fn)(void *);
    _Alignas(64) unsigned char payload[1024];
} wide_job;
static wide_job wide_jobs[128];
static pthread_mutex_t wide_lock=PTHREAD_MUTEX_INITIALIZER;
static unsigned wide_started, wide_joined, wide_nested;
static _Thread_local unsigned wide_worker;
static pthread_cond_t wide_gate=PTHREAD_COND_INITIALIZER;
static int wide_hold, wide_deferred, wide_log_nested;

// Preserve sibling submission order, independent of interleavings between
// unrelated workers. Each pair of parentheses denotes one submitted job.
static void wide_children(unsigned parent) {
    for(unsigned i=0;i<wide_started;i++) if(wide_jobs[i].parent==parent) {
        putchar('(');
        wide_children(i+1);
        putchar(')');
    }
}

static void *wide_run(void *raw) {
    wide_job *job=raw;
    wide_worker=(unsigned)(job-wide_jobs)+1;
    if(wide_deferred) {
        CHECK(!pthread_mutex_lock(&wide_lock));
        while(wide_hold) CHECK(!pthread_cond_wait(&wide_gate,&wide_lock));
        CHECK(!pthread_mutex_unlock(&wide_lock));
    }
    job->fn(job->payload);
    return NULL;
}

static void wide_async(void (*fn)(void*), const void *payload, uint32_t size, void *user) {
    (void)user;
    CHECK(!pthread_mutex_lock(&wide_lock));
    CHECK(wide_started<128);
    wide_job *job=&wide_jobs[wide_started++];
    CHECK(size<=sizeof(job->payload));
    memcpy(job->payload,payload,size);
    job->fn=fn;
    job->parent=wide_worker;
    wide_nested+=wide_worker!=0;
    // In the gated case all worker submissions follow root scratch release.
    if(!wide_worker || wide_log_nested) printf(" S");
    CHECK(!pthread_create(&job->thread,NULL,wide_run,job));
    CHECK(!pthread_mutex_unlock(&wide_lock));
}

static void wide_wait(void *user) {
    (void)user;
    CHECK(!wide_worker);
    if(wide_deferred) {
        CHECK(!pthread_mutex_lock(&wide_lock));
        wide_hold=0;
        CHECK(!pthread_cond_broadcast(&wide_gate));
        CHECK(!pthread_mutex_unlock(&wide_lock));
    }
    for(;;) {
        CHECK(!pthread_mutex_lock(&wide_lock));
        if(wide_joined==wide_started) {
            CHECK(!pthread_mutex_unlock(&wide_lock));
            break;
        }
        pthread_t thread=wide_jobs[wide_joined++].thread;
        CHECK(!pthread_mutex_unlock(&wide_lock));
        CHECK(!pthread_join(thread,NULL));
    }
    printf(" B%u/%u",wide_joined,wide_nested);
    wide_children(0);
}
