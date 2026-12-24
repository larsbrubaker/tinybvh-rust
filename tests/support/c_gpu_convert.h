// BVH_GPU has no native file. Static Load converts an embedded BVH2,
// releases its source and retains the output buffers across a rebuild.
static void gpu_view(tbvh_bvh *h, int leaf) {
    for (int k=0;k<3;k++) {
        const void *data;
        size_t size;
        int result=tbvh_get_buffer(h,k,&data,&size);
        status(result);
        if (!result) {
            uint32_t bytes=(uint32_t)size;
            EMIT(bytes);
            CHECK(fwrite(data,1,bytes,stdout)==bytes);
        }
    }
    if (!leaf) {
        tbvh_ray r;
        tbvh_ray_init(&r,.25f,.25f,-1,0,0,1,10);
        int32_t cost=tbvh_intersect(h,&r);
        EMIT(cost);
        EMIT(r.hit.t);
        EMIT(r.hit.u);
        EMIT(r.hit.v);
        EMIT(r.hit.prim);
    }
}
static void gpu_convert(const char *path,int indexed,int leaf) {
    _Alignas(16) float v[3*32][4]={0};
    uint32_t idx[3*32];
    for (int i=0;i<96;i++) {
        v[i][0]=2*(i/3)+(i%3==1);
        v[i][1]=(i%3==2);
        v[i][3]=0.125f*i;
        idx[i]=3*(31-i/3)+i%3;
    }
    int n=leaf?1:32;
    tbvh_geometry g={v[0],3*n,0,indexed ? idx : NULL,n};
    tbvh_bvh *src;
    CHECK(!tbvh_create(TBVH_LAYOUT_BVH,NULL,&src));
    tbvh_build_settings s;
    tbvh_build_settings_default(&s);
    s.flags=0;
    s.c_trav=2.5f;
    s.c_int=3.25f;
    CHECK(!tbvh_set_build_settings(src,&s));
    CHECK(!tbvh_build(src,&g,TBVH_QUALITY_DEFAULT));
    CHECK(!tbvh_save(src,path));
    tbvh_destroy(src);
    unsigned char image[16384];
    FILE *in=fopen(path,"rb");
    CHECK(in);
    uint32_t len=(uint32_t)fread(image,1,sizeof(image),in);
    CHECK(feof(in) && !fclose(in));
    EMIT(len);
    CHECK(fwrite(image,1,len,stdout)==len);
    int count=5+indexed-leaf;
    for (int fail=0;fail<=count;fail++) {
        cache_pool p={0};
        tbvh_context_default(&p.base);
        p.deny=fail?fail+1:0;
        tbvh_context ctx={cache_alloc,cache_free,NULL,NULL,NULL,&p};
        tbvh_bvh *h;
        CHECK(!tbvh_create(TBVH_LAYOUT_BVH_GPU,&ctx,&h));
        int r=tbvh_load(h,path,NULL);
        CHECK(r==(fail?TBVH_ERROR_OUT_OF_MEMORY:0));
        CHECK(p.next==(fail?fail:count)+2);
        puts("");
        status(r);
        tbvh_info info;
        status(tbvh_get_info(h,&info));
        if (!fail) {
            gpu_view(h,leaf);
            g.prim_count=n+1;
            for (int mismatch=1;mismatch>=0;mismatch--) {
                r=tbvh_load(h,path,mismatch?&g:NULL);
                CHECK(r==(mismatch?TBVH_ERROR_IO:0));
                puts("");
                status(r);
                gpu_view(h,leaf);
            }
            // Move the replacement triangles off the original plane.
            for (int i=0;i<12;i++) v[i][2]=3;
            g.indices=NULL;
            CHECK(!tbvh_set_build_settings(h,&s));
            for (int m=1;m<=4;m*=4) {
                g.vertex_count=m*3;
                g.prim_count=m;
                CHECK(!tbvh_build(h,&g,TBVH_QUALITY_DEFAULT));
                puts("");
                gpu_view(h,m==1);
            }
        }
        tbvh_destroy(h);
        puts("");
        for (int i=0;i<p.next;i++) if (p.ptr[i]) {
            if (!fail) CHECK(!p.live[i]);
            p.base.release(p.ptr[i],p.base.userdata);
        }
    }
}
