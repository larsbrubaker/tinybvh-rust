// First run records the exact request count. Each later run refuses one
// optimizer request. Defer physical frees until after the fatal C++ path.
typedef struct {
    tbvh_context base;
    void *ptr[64];
    int live[64], next, deny;
} opt_arena;
static void *opt_request(size_t bytes,void *user) {
    opt_arena *a=user;
    int i=a->next++;
    if (i>=64) abort();
    if (i>=5) printf(" A%zu",bytes);
    if (i==a->deny) return NULL;
    a->live[i]=1;
    return a->ptr[i]=a->base.alloc(bytes,a->base.userdata);
}
static void opt_free(void *ptr,void *user) {
    opt_arena *a=user;
    if (!ptr) return;
    for(int i=0;i<a->next;i++) if(a->ptr[i]==ptr) {
        if (a->deny<0) {
            if(!a->live[i]) abort();
            printf(" F%d",i);
        }
        a->live[i]=0;
        return;
    }
    abort();
}
static void opt_error(tbvh_result result) {
    const char *msg=tbvh_get_last_error();
    printf("%d ",result);
    fwrite(msg,1,strlen(msg)+1,stdout);
}
static void optimizer_storage(void) {
    scene(0);
    const uint32_t sizes[]={1,2,67,N,67};
    for(int wide=0;wide<2;wide++) for(int mode=0;mode<5;mode++) {
        int limit=5;
        for(int deny=4;deny<limit;deny++) {
            opt_arena a={0};
            tbvh_context_default(&a.base);
            a.deny=deny==4 ? -1 : deny;
            tbvh_context ctx={opt_request,opt_free,NULL,NULL,reverse,&a};
            tbvh_bvh *h;
            check(tbvh_create(wide?TBVH_LAYOUT_BVH_DOUBLE:TBVH_LAYOUT_BVH,&ctx,&h));
            tbvh_build_settings s;
            tbvh_build_settings_default(&s);
            s.flags=TBVH_BUILD_KEEP_SPLITTING | (mode==3?TBVH_BUILD_THREADED:0)
                | (mode==4?TBVH_BUILD_POST_OPTIMIZE:0);
            s.optimize_iterations=2;
            check(tbvh_set_build_settings(h,&s));
            uint32_t n=sizes[mode];
            tbvh_geometry g={mesh[0],3*n,0,NULL,n};
            tbvh_geometryd d={mesh64[0],3*n,0,NULL,n};
            tbvh_result r=wide ? tbvh_buildd(h,&d,TBVH_QUALITY_DEFAULT):tbvh_build(h,&g,TBVH_QUALITY_DEFAULT);
            if(mode!=4) {check(r);r=tbvh_optimize(h,0);}
            puts("");
            if(a.deny<0) {
                check(r);
                limit=a.next;
                putchar(limit);
                check_inspect(stdout,h);
            } else {
                if(r!=TBVH_ERROR_OUT_OF_MEMORY || a.next!=deny+1) abort();
                opt_error(r);
                tbvh_info info;
                opt_error(tbvh_get_info(h,&info));
            }
            tbvh_destroy(h);
            puts("");
            for(int i=0;i<a.next;i++) if(a.ptr[i]){
                if(a.live[i] && (i<2 || a.deny<0)) abort();
                a.base.release(a.ptr[i],a.base.userdata);
            }
        }
    }
}
