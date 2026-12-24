// Static Load reads a temporary before replacing the old packed object.
// Save a second time from a static load to omit all source hierarchy pointers.
static void packed_cache(int layout, const char *path) {
    _Alignas(16) float v[3*64][4] = {0};
    double d[3*64][3] = {0};
    for (int i=0; i<192; i++) {
        v[i][0] = d[i][0] = i/3*2 + (i%3 == 1);
        v[i][1] = d[i][1] = (i%3 == 2);
    }
    int dbl = layout == TBVH_LAYOUT_BVH4_CPU_DOUBLE;
    int cw = layout == TBVH_LAYOUT_BVH8_CWBVH;
    tbvh_geometry g = {v[0],192,0,NULL,64};
    tbvh_geometryd gd = {d[0],192,0,NULL,64};
    tbvh_bvh *source;
    CHECK(!tbvh_create(layout,NULL,&source));
    CHECK(!(dbl ? tbvh_buildd(source,&gd,TBVH_QUALITY_DEFAULT)
                : tbvh_build(source,&g,TBVH_QUALITY_DEFAULT)));
    CHECK(!tbvh_save(source,"built"));
    CHECK(!(dbl ? tbvh_loadd(source,"built",NULL) : tbvh_load(source,"built",NULL)));
    CHECK(!tbvh_save(source,path));
    const void *original[2] = {0};
    size_t sizes[2] = {0};
    for (int k=0;k<=cw;k++)
        CHECK(!tbvh_get_buffer(source,k,&original[k],&sizes[k]));
    unsigned char image[65536];
    FILE *in = fopen(path,"rb");
    CHECK(in);
    uint32_t n = (uint32_t)fread(image,1,sizeof(image),in);
    CHECK(feof(in) && !fclose(in));
    EMIT(n);
    CHECK(fwrite(image,1,n,stdout)==n);
    g.prim_count=gd.prim_count=63;
    for (int fail=0;fail<=1+cw;fail++) {
        cache_pool p = {0};
        tbvh_context_default(&p.base);
        p.deny = fail ? 2+cw+fail : 0;
        p.serialized[0] = original[0];
        p.serialized[1] = original[1];
        tbvh_context ctx = {cache_alloc,cache_free,NULL,NULL,NULL,&p};
        tbvh_bvh *h;
        CHECK(!tbvh_create(layout,&ctx,&h));
        for (int step=0;step<(fail ? 2 : 3);step++) {
            int mismatch = !fail && step==1;
            int r = dbl ? tbvh_loadd(h,path,mismatch ? &gd : NULL)
                        : tbvh_load(h,path,mismatch ? &g : NULL);
            CHECK(r==(mismatch ? TBVH_ERROR_IO : (step && fail ? TBVH_ERROR_OUT_OF_MEMORY : 0)));
            puts("");
            status(r);
            tbvh_info info;
            status(tbvh_get_info(h,&info));
            if (!fail || !step) for (int k=0;k<=cw;k++) {
                size_t size;
                const void *ptr;
                CHECK(!tbvh_get_buffer(h,k,&ptr,&size));
                CHECK(size==sizes[k] && !memcmp(ptr,original[k],size));
            }
        }
        tbvh_destroy(h);
        CHECK(p.stale==(fail ? 2+cw-fail : 0));
        puts("");
        for (int i=0;i<p.next;i++) if (p.ptr[i]) {
            if (!fail) CHECK(!p.live[i]);
            p.base.release(p.ptr[i],p.base.userdata);
        }
    }
    tbvh_destroy(source);
}
