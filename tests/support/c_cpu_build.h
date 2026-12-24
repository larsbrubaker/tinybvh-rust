// Keep the same handle across edits, including rebuild with reusable storage.
static void cpu_build(int layout, int mode) {
    int dbl=layout==TBVH_LAYOUT_BVH4_CPU_DOUBLE;
    _Alignas(16) float v[192][4]={{0}};
    double d[192][3]={{0}};
    int n=mode ? 64 : 2;
    for (int i=0;i<3*n;i++) {
        v[i][0]=d[i][0]=2*(i/3)+(i%3==1);
        v[i][1]=d[i][1]=(i%3==2);
    }
    tbvh_geometry g={v[0],3*n,0,NULL,n};
    tbvh_geometryd gd={d[0],3*n,0,NULL,n};
    tbvh_build_settings s;
    tbvh_build_settings_default(&s);
    s.flags=TBVH_BUILD_BINNED;
    if(mode>=2) s.flags|=TBVH_BUILD_MINIMIZE_MEM_USE;
    if(mode==3) s.flags|=TBVH_BUILD_DISCARD_INTERMEDIATES;
    if(mode==6){ s.c_int=2.25f; s.c_trav=3.5f; }
    int count=0;
    for(int fail=0;fail<=count;fail++){
        cache_pool p={0};
        tbvh_context_default(&p.base);
        p.deny=fail?fail+1:0;
        tbvh_context ctx={wide_zeroed,cache_free,NULL,NULL,NULL,&p};
        tbvh_bvh *h;
        CHECK(!tbvh_create(layout,&ctx,&h));
        CHECK(!tbvh_set_build_settings(h,&s));
        for(int step=0;step<4;step++){
            for(int i=0;i<3*n;i++) v[i][2]=d[i][2]=step>=2?(i/3)%3:0;
            g.prim_count=gd.prim_count=mode==5 && !step?2:n;
            if(mode==4 && step==2){
                tbvh_build_settings edit=s;
                edit.flags|=TBVH_BUILD_DISCARD_INTERMEDIATES;
                CHECK(!tbvh_set_build_settings(h,&edit));
            }
            int r;
            if(step<2) r=dbl?tbvh_buildd(h,&gd,TBVH_QUALITY_DEFAULT):tbvh_build(h,&g,TBVH_QUALITY_DEFAULT);
            else if(step==2) r=tbvh_refit(h);
            else r=tbvh_optimize(h,1);
            puts("");
            status(r);
            tbvh_info info;
            status(tbvh_get_info(h,&info));
            if(r){ CHECK(fail && r==TBVH_ERROR_OUT_OF_MEMORY); break; }
            if(fail){ CHECK(step<3); continue; }
            EMIT(info);
            size_t size;
            const void *data;
            CHECK(!tbvh_get_buffer(h,TBVH_BUFFER_NODES,&data,&size));
            uint32_t bytes=(uint32_t)size;
            EMIT(bytes);
            CHECK(fwrite(data,1,size,stdout)==size);
            if(mode==3 || (mode==4 && step==2)) break;
        }
        if(!fail){ count=p.next-2; putchar(count); }
        else CHECK(p.next==fail+2);
        tbvh_destroy(h);
        puts("");
        for(int i=0;i<p.next;i++) if(p.ptr[i]){
            if(!fail) CHECK(!p.live[i]);
            p.base.release(p.ptr[i],p.base.userdata);
        }
    }
}
