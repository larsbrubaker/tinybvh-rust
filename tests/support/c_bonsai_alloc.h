// A successful first build determines how many allocations to refuse.
// The grid, pruning and top-tree choices all affect that sequence.
static void bonsai_storage(int avx) {
    for (int mode=0;mode<13;++mode) {
        if (mode==12) for (int i=1;i<N;++i) memcpy(mesh+3*i,mesh,3*sizeof(mesh[0]));
        const uint32_t first=mode==9 ? 4097 : mode<4 || mode==8 ? 997 : N;
        // Multi-cell HQ replaces primIdx with idxTmp after packing.
        const int idx=mode==9 ? 5 : mode==10 || mode==11 ? 6+avx : 3;
        int limit=2;
        for (int deny=1;deny<limit;++deny) {
            simd_arena a={0};
            a.deny=deny==1 ? -1 : deny;
            tbvh_context_default(&a.base);
            tbvh_context ctx={simd_request,simd_free,spawn,wait_jobs,reverse,&a};
            tbvh_bvh *h;
            check(tbvh_create(TBVH_LAYOUT_BVH,&ctx,&h));
            for (int step=0;step<3;++step) {
                uint32_t n=step==1 ? 5 : step==2 ? 1 : first;
                tbvh_build_settings s;
                tbvh_build_settings_default(&s);
                s.flags=TBVH_BUILD_USE_SIMD|TBVH_BUILD_THREADED;
                if (!step && mode>=8) s.flags|=TBVH_BUILD_SPATIAL_SPLITS;
                if (step==1) s.flags|=TBVH_BUILD_BINNED;
                if (step==0 && mode%4==3) s.flags|=TBVH_BUILD_PRESPLIT|TBVH_BUILD_PRESPLIT_POST_PASS;
                s.bonsai_grid_prims=mode>=4 ? 256 : 32;
                s.bonsai_top_tree=mode%4;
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
                if (!step) {limit=a.next;putchar(limit);}
                for (int j=0;j<2;++j) {
                    const void *data;
                    size_t bytes;
                    check(tbvh_get_buffer(h,(tbvh_buffer)(2*j),&data,&bytes));
                    if (data!=a.live[j ? idx : 2]) abort();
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
}
