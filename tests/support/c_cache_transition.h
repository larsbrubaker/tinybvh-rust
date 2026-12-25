// Every serializable source is loaded into a live handle of every
// layout, including DOBB which rejects all loads. The original and incoming trees have different counts and costs.
static void transition_state(tbvh_bvh *tree) {
    tbvh_info info;
    tbvh_build_settings settings;
    CHECK(!tbvh_get_info(tree,&info));
    CHECK(!tbvh_get_build_settings(tree,&settings));
    EMIT(info);
    EMIT(settings);
    for(int k=0;k<3;k++) {
        const void *data;
        size_t n;
        int r=tbvh_get_buffer(tree,k,&data,&n);
        status(r);
        if(r) continue;
        uint32_t bytes=(uint32_t)n;
        EMIT(bytes);
        unsigned char *copy=malloc(n);
        CHECK(copy);
        memcpy(copy,data,n);
        if(k==TBVH_BUFFER_NODES) {
            if(info.layout==TBVH_LAYOUT_BVH || info.layout==TBVH_LAYOUT_BVH_DOUBLE) {
                size_t width=info.layout==TBVH_LAYOUT_BVH?32:64;
                CHECK(n>=2*width);
                memset(copy+width,0,width); // reserved sibling of the root
            }
        }
        CHECK(fwrite(copy,1,n,stdout)==n);
        free(copy);
    }
}
static void transitions(const char *dir) {
    enum { N=31 };
    _Alignas(16) float v[3*N][4]={0};
    double d[3*N][3]={0};
    uint32_t f[3*N];
    uint64_t fd[3*N];
    for(int i=0;i<3*N;i++) {
        v[i][0]=d[i][0]=2*(i/3)+(i%3==1);
        v[i][1]=d[i][1]=i%3==2;
        f[i]=fd[i]=3*(N-1-i/3)+i%3;
    }
    const int layouts[]={TBVH_LAYOUT_BVH_DOUBLE, TBVH_LAYOUT_BVH4_CPU_DOUBLE,
        TBVH_LAYOUT_BVH, TBVH_LAYOUT_BVH_GPU, TBVH_LAYOUT_BVH4_CPU, TBVH_LAYOUT_BVH8_CPU,
        TBVH_LAYOUT_BVH4_GPU, TBVH_LAYOUT_BVH8_CWBVH,
        TBVH_LAYOUT_BVH4_AMD_HW, TBVH_LAYOUT_CWBVH8_AMD_HW, TBVH_LAYOUT_BVH_DOBB};
    for(int indexed=0;indexed<=1;indexed++) for(int i=0;i<10;i++) {
        int source=layouts[i];
        if(source==TBVH_LAYOUT_BVH_GPU) continue;
        char path[4096];
        CHECK(snprintf(path,sizeof(path),"%s/%d-%d",dir,source,indexed)<(int)sizeof(path));
        tbvh_geometry g={v[0],3*N,0,indexed?f:NULL,N};
        tbvh_geometryd gd={d[0],3*N,0,indexed?fd:NULL,N};
        tbvh_build_settings s;
        tbvh_build_settings_default(&s);
        s.flags=TBVH_BUILD_BINNED;
        s.c_int=2.25f;
        s.c_trav=3.5f;
        tbvh_bvh *src;
        CHECK(!tbvh_create(source,NULL,&src));
        CHECK(!tbvh_set_build_settings(src,&s));
        CHECK(!(i<2?tbvh_buildd(src,&gd,TBVH_QUALITY_DEFAULT):tbvh_build(src,&g,TBVH_QUALITY_DEFAULT)));
        CHECK(!tbvh_save(src,path));
        tbvh_destroy(src);
        s.c_int=4.5f;
        s.c_trav=1.25f;
        for(int j=0;j<11;j++) for(int mode=0;mode<4;mode++) {
            cache_pool pool={0};
            tbvh_context_default(&pool.base);
            tbvh_context ctx={wide_zeroed,cache_free,NULL,NULL,NULL,&pool};
            tbvh_bvh *tree;
            CHECK(!tbvh_create(layouts[j],&ctx,&tree));
            CHECK(!tbvh_set_build_settings(tree,&s));
            tbvh_geometry old={v[0],21,0,NULL,7};
            tbvh_geometryd oldd={d[0],21,0,NULL,7};
            CHECK(!(j<2?tbvh_buildd(tree,&oldd,TBVH_QUALITY_DEFAULT):tbvh_build(tree,&old,TBVH_QUALITY_DEFAULT)));
            puts("");
            tbvh_geometry supplied=g;
            tbvh_geometryd suppliedd=gd;
            if(mode==3){
                supplied.indices=indexed?NULL:f;
                suppliedd.indices=indexed?NULL:fd;
            }
            int r=j<2?tbvh_loadd(tree,path,mode==0?NULL:mode==1?&oldd:&suppliedd)
                     :tbvh_load(tree,path,mode==0?NULL:mode==1?&old:&supplied);
            puts("");
            status(r);
            transition_state(tree);
            r=j<2?tbvh_buildd(tree,&oldd,TBVH_QUALITY_DEFAULT):tbvh_build(tree,&old,TBVH_QUALITY_DEFAULT);
            puts("");
            status(r);
            CHECK(!r);
            transition_state(tree);
            tbvh_destroy(tree);
            puts("");
            for(int a=0;a<pool.next;a++) {
                CHECK(!pool.live[a]);
                pool.base.release(pool.ptr[a],pool.base.userdata);
            }
        }
    }
}

// Reuse, grow and shrink the same oriented handle. Interleave cost edits
// with queries to check that they take effect without a rebuild.
static void dobb_allocations(void) {
    _Alignas(16) float v[3*131][4]={0};
    uint32_t faces[3*131];
    for(int i=0;i<3*131;i++) {
        int j=i/3;
        v[i][0]=2*(j%17)+(i%3==1);
        v[i][1]=2*(j/17)+(i%3==2);
        faces[i]=3*(130-j)+i%3;
    }
    const int sizes[]={7,7,131,19};
    for(int mode=0;mode<5;mode++) {
        int count=0;
        for(int fail=0;fail<=count;fail++) {
            cache_pool p={0};
            tbvh_context_default(&p.base);
            p.deny=fail?fail+1:0;
            tbvh_context ctx={wide_zeroed,cache_free,NULL,NULL,NULL,&p};
            tbvh_bvh *tree;
            CHECK(!tbvh_create(TBVH_LAYOUT_BVH_DOBB,&ctx,&tree));
            tbvh_build_settings s;
            tbvh_build_settings_default(&s);
            s.flags=TBVH_BUILD_BINNED;
            if(mode==1) s.flags|=TBVH_BUILD_FULL_SWEEP;
            if(mode==2) s.flags|=TBVH_BUILD_HPLOC;
            if(mode==3) s.flags|=TBVH_BUILD_USE_SIMD;
            if(mode==4) s.flags=TBVH_BUILD_USE_SIMD|TBVH_BUILD_MINIMIZE_MEM_USE;
            s.bonsai_grid_prims=16;
            s.c_int=1.25f;
            s.c_trav=3.5f;
            CHECK(!tbvh_set_build_settings(tree,&s));
            for(int step=0;step<4;step++) {
                int n=sizes[step], indexed=step==2;
                tbvh_geometry g={v[0],3*n,0,indexed?faces:NULL,n};
                int r=tbvh_build(tree,&g,TBVH_QUALITY_DEFAULT);
                puts("");
                status(r);
                tbvh_info info;
                status(tbvh_get_info(tree,&info));
                if(r){ CHECK(fail && r==TBVH_ERROR_OUT_OF_MEMORY); break; }
                if(!fail) transition_state(tree);
                for(int edit=0;edit<2;edit++){
                    if(edit) {
                        s.c_trav=step%2?3.5f:0.75f;
                        CHECK(!tbvh_set_build_settings(tree,&s));
                    }
                    if(fail) continue;
                    tbvh_ray ray;
                    tbvh_ray_init(&ray,.25f,.25f,-1,0,0,1,10);
                    int32_t cost=tbvh_intersect(tree,&ray);
                    EMIT(cost);
                    EMIT(ray.hit.t); EMIT(ray.hit.u); EMIT(ray.hit.v); EMIT(ray.hit.prim);
                }
            }
            if(!fail){ count=p.next-2; putchar(count); }
            else CHECK(p.next==fail+2);
            tbvh_destroy(tree);
            puts("");
            for(int k=0;k<p.next;k++) if(p.ptr[k]) {
                if(!fail) CHECK(!p.live[k]);
                p.base.release(p.ptr[k],p.base.userdata);
            }
        }
    }
}
