// BVHTri4Leaf has 32 bytes of unwritten padding in f32. Supply
// zero-filled memory on both sides so recycled heap contents never leak.
static void *wide_zeroed(size_t bytes, void *user) {
    void *data=cache_alloc(bytes,user);
    if(data) memset(data,0,bytes);
    return data;
}
static void wide_reverse(uint32_t n, void (*fn)(uint32_t,void*), void *payload, void *user) {
    (void)user;
    printf(" P%u",n);
    while(n) fn(--n,payload);
}

// Save BVH2 with the requested memory settings. Refuse each allocation
// individually on the static Load path, including temporary work arrays.
static void wide_convert(const char *path,int layout,int mode) {
    int dbl=layout==TBVH_LAYOUT_BVH4_CPU_DOUBLE;
    _Alignas(16) static float v[3*32768][4];
    static double d[3*32768][3];
    int n=mode==5?(dbl?8192:32768):(mode?64:1);
    for (int i=0;i<3*n;i++) {
        v[i][0]=d[i][0]=(mode==3?0:2*(i/3))+(i%3==1);
        v[i][1]=d[i][1]=(i%3==2);
    }
    tbvh_geometry g={v[0],3*n,0,NULL,n};
    tbvh_geometryd gd={d[0],3*n,0,NULL,n};
    tbvh_bvh *src;
    CHECK(!tbvh_create(dbl?TBVH_LAYOUT_BVH_DOUBLE:TBVH_LAYOUT_BVH,NULL,&src));
    tbvh_build_settings s;
    tbvh_build_settings_default(&s);
    s.flags=mode==2 ? TBVH_BUILD_MINIMIZE_MEM_USE : 0;
    if(mode==4) s.flags=TBVH_BUILD_DISCARD_INTERMEDIATES | TBVH_BUILD_MINIMIZE_MEM_USE;
    if(mode==5) s.flags=TBVH_BUILD_THREADED | TBVH_BUILD_MINIMIZE_MEM_USE;
    CHECK(!tbvh_set_build_settings(src,&s));
    CHECK(!(dbl ? tbvh_buildd(src,&gd,TBVH_QUALITY_DEFAULT) : tbvh_build(src,&g,TBVH_QUALITY_DEFAULT)));
    CHECK(!tbvh_save(src,path));
    tbvh_destroy(src);
    static unsigned char image[8*1024*1024];
    FILE *in=fopen(path,"rb");
    CHECK(in);
    uint32_t len=(uint32_t)fread(image,1,sizeof(image),in);
    CHECK(feof(in) && !fclose(in));
    if (mode==5 && layout!=TBVH_LAYOUT_BVH8_CPU) {
        // Clear the orderedNodes hint to force Compact in both loaders.
        // A valid depth-first tree is also valid without the hint.
        image[4+(dbl?8:4)+3]=0;
        FILE *out=fopen(path,"wb");
        CHECK(out && fwrite(image,1,len,out)==len && !fclose(out));
    }
    EMIT(len);
    CHECK(fwrite(image,1,len,stdout)==len);
    int count=0;
    for (int fail=0;fail<=count;fail++) {
        cache_pool p={0};
        tbvh_context_default(&p.base);
        p.deny=fail?fail+1:0;
        tbvh_context ctx={wide_zeroed,cache_free,NULL,NULL,mode==5?wide_reverse:NULL,&p};
        tbvh_bvh *h;
        CHECK(!tbvh_create(layout,&ctx,&h));
        int r=dbl?tbvh_loadd(h,path,NULL):tbvh_load(h,path,NULL);
        CHECK(r==(fail?TBVH_ERROR_OUT_OF_MEMORY:0));
        if (fail) CHECK(p.next==fail+2);
        puts("");
        status(r);
        tbvh_info info;
        status(tbvh_get_info(h,&info));
        if (!fail) {
            count=p.next-2;
            putchar(count);
            size_t size;
            const void *data;
            CHECK(!tbvh_get_buffer(h,TBVH_BUFFER_NODES,&data,&size));
            uint32_t bytes=(uint32_t)size;
            EMIT(bytes);
            CHECK(fwrite(data,1,size,stdout)==size);
            if(layout==TBVH_LAYOUT_BVH8_CWBVH) {
                CHECK(!tbvh_get_buffer(h,TBVH_BUFFER_TRIANGLES,&data,&size));
                bytes=(uint32_t)size;
                EMIT(bytes);
                CHECK(fwrite(data,1,size,stdout)==size);
            }
        }
        tbvh_destroy(h);
        puts("");
        for(int i=0;i<p.next;i++) if(p.ptr[i]){
            if (!fail) CHECK(!p.live[i]);
            p.base.release(p.ptr[i],p.base.userdata);
        }
    }
}
