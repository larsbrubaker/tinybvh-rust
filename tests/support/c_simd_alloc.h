// The ordinary binned SIMD path reserves the node counter before preparing
// fragments. AVX also reserves partition scratch even at exactly 50,000.
typedef struct {
    tbvh_context base;
    void *live[96];
    int next, deny;
} simd_arena;
static void *simd_request(size_t size, void *user) {
    simd_arena *a=user;
    int i=a->next++;
    if (i>=96) abort();
    if (i>=2) printf(" A%zu",size);
    if (i==a->deny) return NULL;
    return a->live[i]=a->base.alloc(size,a->base.userdata);
}
static void simd_free(void *ptr, void *user) {
    simd_arena *a=user;
    for (int i=0;i<a->next;++i) if (ptr && a->live[i]==ptr) {
        if (a->deny<0) printf(" F%d",i);
        a->base.release(ptr,a->base.userdata);
        a->live[i]=NULL;
        return;
    }
    abort();
}
static void simd_error(tbvh_result r) {
    int32_t code=r;
    const char *msg=tbvh_get_last_error();
    fwrite(&code,sizeof code,1,stdout);
    fwrite(msg,1,strlen(msg)+1,stdout);
}
static void simd_storage(int avx) {
    const int end=8+avx;
    for (int deny=2;deny<=end;++deny) {
        simd_arena a={0};
        a.deny=deny==end ? -1 : deny;
        tbvh_context_default(&a.base);
        tbvh_context ctx={simd_request,simd_free,spawn,wait_jobs,reverse,&a};
        tbvh_bvh *h;
        check(tbvh_create(TBVH_LAYOUT_BVH,&ctx,&h));
        const uint32_t counts[]={50000,49999,N,7,1};
        for (int step=0;step<5;++step) {
            uint32_t n=counts[step];
            tbvh_build_settings s;
            tbvh_build_settings_default(&s);
            s.flags=TBVH_BUILD_BINNED|TBVH_BUILD_THREADED|TBVH_BUILD_USE_SIMD;
            if (step<3) s.flags|=TBVH_BUILD_PRESPLIT;
            if (step==2) s.flags|=TBVH_BUILD_PRESPLIT_POST_PASS;
            s.presplit_factor=0.25f;
            check(tbvh_set_build_settings(h,&s));
            tbvh_geometry g={mesh[0],3*n,sizeof(mesh[0]),NULL,n};
            tbvh_result r=tbvh_build(h,&g,TBVH_QUALITY_DEFAULT);
            puts("");
            if (a.deny>=0) {
                if (r!=TBVH_ERROR_OUT_OF_MEMORY || a.next!=deny+1) abort();
                simd_error(r);
                tbvh_info info;
                simd_error(tbvh_get_info(h,&info));
                break;
            }
            check(r);
            for (int j=0;j<2;++j) {
                const void *data;
                size_t bytes;
                check(tbvh_get_buffer(h,(tbvh_buffer)(2*j),&data,&bytes));
                int slot=0;
                while (slot<a.next && data!=a.live[slot]) ++slot;
                if (slot==a.next) abort();
                putchar(slot);
            }
            check_inspect(stdout,h);
        }
        tbvh_destroy(h);
        for (int i=0;i<a.next;++i) if (a.live[i]) {
            if (a.deny<0 || i<2) abort();
            simd_free(a.live[i],&a);
        }
        puts("");
    }
}
