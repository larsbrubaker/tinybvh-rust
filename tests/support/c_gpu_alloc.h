// Keep the actual allocations until after destruction. The upstream fatal
// path can leave old pointers in a partially replaced object.
typedef struct {
    tbvh_context base;
    void *ptr[128];
    int live[128], next, deny;
} gpu_arena;
static void *gpu_request(size_t size,void *user) {
    gpu_arena *a=user;
    int i=a->next++;
    if (i>=128) abort();
    if (i>=2) printf(" A%zu",size);
    if (i==a->deny) return NULL;
    a->live[i]=1;
    return a->ptr[i]=a->base.alloc(size,a->base.userdata);
}
static void gpu_free(void *ptr,void *user) {
    gpu_arena *a=user;
    if (!ptr) return;
    for(int i=0;i<a->next;i++) if(a->ptr[i]==ptr) {
        if(a->deny<0) {
            if(!a->live[i]) abort();
            printf(" F%d",i);
        }
        a->live[i]=0;
        return;
    }
    abort();
}
static int gpu_owner(gpu_arena *a,tbvh_bvh *h,tbvh_buffer which) {
    const void *ptr=NULL;
    size_t bytes=0;
    if (tbvh_get_buffer(h,which,&ptr,&bytes)!=TBVH_SUCCESS) return 0;
    for(int i=2;i<a->next;i++) if(a->live[i] && ptr==a->ptr[i]) return i;
    abort();
}
static void gpu_storage(void) {
    // Zero requests an explicit optimizer pass on the current tree.
    const int sizes[]={1,7,3,1,13,9,0,2,0};
    int limit=3;
    for(int deny=1;deny<limit;deny++){
        gpu_arena a={0};
        a.deny=deny==1 ? -1:deny;
        tbvh_context_default(&a.base);
        tbvh_context ctx={gpu_request,gpu_free,NULL,NULL,NULL,&a};
        tbvh_bvh *h;
        check(tbvh_create(TBVH_LAYOUT_BVH_GPU,&ctx,&h));
        tbvh_build_settings s;
        tbvh_build_settings_default(&s);
        s.flags=TBVH_BUILD_BINNED;
        check(tbvh_set_build_settings(h,&s));
        for(size_t j=0;j<sizeof sizes/sizeof sizes[0];j++){
            uint32_t n=sizes[j];
            tbvh_geometry g={mesh[0],3*n,0,NULL,n};
            tbvh_result r=n ? tbvh_build(h,&g,n==9 ? TBVH_QUALITY_HIGH:TBVH_QUALITY_DEFAULT) : tbvh_optimize(h,2);
            puts("");
            if (r!=TBVH_SUCCESS) {
                if(r!=TBVH_ERROR_OUT_OF_MEMORY || a.next!=deny+1) abort();
                status(r);
                tbvh_info info;
                status(tbvh_get_info(h,&info));
                break;
            }
            for(int k=0;k<3;k++) putchar(gpu_owner(&a,h,(tbvh_buffer)k));
            check_inspect(stdout,h);
        }
        if(deny==1) {limit=a.next;putchar(limit);}
        else if(a.next!=deny+1) abort();
        tbvh_destroy(h);
        puts("");
        for(int i=0;i<a.next;++i) if(a.ptr[i]){
            if(a.live[i] && (i<2 || a.deny<0)) abort();
            a.base.release(a.ptr[i],a.base.userdata);
        }
    }
}
