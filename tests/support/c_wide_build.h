#include "c_wide_workers.h"

// As in dynamic_snapshot.h, f32 BVHTri4Leaf writes 160 of its 192 bytes.
// A repack may put a leaf where an interior node used to be. Normalize
// just those trailing bytes on a copy, following the C++ child addresses.
static void leaf_padding(unsigned char *data, size_t bytes, size_t base, int lanes) {
    CHECK(base+32*lanes<=bytes);
    for(int i=0;i<lanes;i++){
        uint32_t child;
        memcpy(&child,data+base+24*lanes+4*i,sizeof(child));
        if(child&0x80000000u) continue;
        size_t offset=(size_t)(child&0x1fffffffu)*64;
        CHECK(offset>base);
        if(child&0x40000000u){
            CHECK(offset+192<=bytes);
            memset(data+offset+160,0,32);
        } else leaf_padding(data,bytes,offset,lanes);
    }
}

// Keep the same handle across edits, including rebuild with reusable storage.
static void wide_build(int layout, int mode) {
    int dbl=layout==TBVH_LAYOUT_BVH4_CPU_DOUBLE;
    _Alignas(16) static float v[3*50003][4];
    static double d[3*50003][3];
    int n=64;
    switch(mode) {
        case 0: n=2; break;
        case 11: n=32768; break;
        case 13: n=300; break;
        case 15: n=8192; break;
        case 16: case 17: case 18: n=997; break;
        case 19: n=50000; break;
        case 20: case 21: case 22: case 23: case 24: n=50003; break;
    }
    int steps=(mode==3 || mode>=19)?1:mode==4?3:4;
    for (int i=0;i<3*n;i++) {
        int j=mode>=20 ? ((i/3)*7919)%n : i/3;
        v[i][0]=d[i][0]=2*j+(i%3==1?(mode==13?1.5f:1.0f):0);
        v[i][1]=d[i][1]=(i%3==2)+(mode>=20 ? (j%7)*0.125f : 0);
    }
    tbvh_geometry g={v[0],3*n,0,NULL,n};
    tbvh_geometryd gd={d[0],3*n,0,NULL,n};
    uint32_t f[192]; uint64_t fd[192];
    if(mode==14){
        for(int i=0;i<192;i++) f[i]=fd[i]=3*(63-i/3)+i%3;
        g.indices=f;
        gd.indices=fd;
    }
    tbvh_build_settings s;
    tbvh_build_settings_default(&s);
    s.flags=TBVH_BUILD_BINNED;
    if(mode>=2) s.flags|=TBVH_BUILD_MINIMIZE_MEM_USE;
    if(mode==3) s.flags|=TBVH_BUILD_DISCARD_INTERMEDIATES;
    if(mode==6){ s.c_int=2.25f; s.c_trav=3.5f; }
    if(mode==7) s.flags|=TBVH_BUILD_FULL_SWEEP;
    if(mode==8) s.flags|=TBVH_BUILD_HPLOC;
    if(mode==9) s.flags|=TBVH_BUILD_SPATIAL_SPLITS;
    if(mode==10){ s.flags|=TBVH_BUILD_PRESPLIT; s.presplit_factor=1.25f; }
    if(mode==11) s.flags|=TBVH_BUILD_THREADED;
    if(mode==13){ s.flags|=TBVH_BUILD_PRESPLIT; s.presplit_factor=1.5f; }
    if(mode>=15) s.flags|=TBVH_BUILD_THREADED|TBVH_BUILD_USE_SIMD;
    if(mode==17 || mode==18){ s.flags&=~TBVH_BUILD_BINNED; s.bonsai_grid_prims=32; }
    if(mode==18) s.flags|=TBVH_BUILD_SPATIAL_SPLITS;
    if(mode>=20 && mode!=22) s.flags&=~TBVH_BUILD_USE_SIMD;
    if(mode==21) s.flags|=TBVH_BUILD_FULL_SWEEP;
    if(mode>=23) s.flags|=TBVH_BUILD_SPATIAL_SPLITS;
    int count=0;
    for(int fail=0;fail<=count;){
        cache_pool p={0};
        tbvh_context_default(&p.base);
        p.deny=fail?fail+1:0;
        tbvh_context ctx={wide_zeroed,cache_free,NULL,NULL,mode==11?wide_reverse:mode>=15?wide_parallel:NULL,&p};
        if(mode==19){ ctx.spawn=wide_submit; ctx.barrier=wide_barrier; }
        if(mode>=20){
            wide_started=wide_joined=wide_nested=0;
            wide_deferred=wide_hold=mode==24;
            wide_log_nested=mode!=23;
            ctx.spawn=wide_async;
            ctx.barrier=wide_wait;
        }
        tbvh_bvh *h;
        CHECK(!tbvh_create(layout,&ctx,&h));
        CHECK(!tbvh_set_build_settings(h,&s));
        for(int step=0;step<steps;step++){
            if(mode==12 && step==1){
                CHECK(!tbvh_save(h,"roundtrip"));
                int load=dbl?tbvh_loadd(h,"roundtrip",NULL):tbvh_load(h,"roundtrip",NULL);
                puts("");
                status(load);
                if(load){ CHECK(fail && load==TBVH_ERROR_OUT_OF_MEMORY); break; }
            }
            if(step<=2) for(int i=0;i<3*n;i++) v[i][2]=d[i][2]=step==2?(i/3)%3:0;
            g.prim_count=gd.prim_count=mode==5 && !step?2:n;
            if(step==2 && !dbl && layout!=TBVH_LAYOUT_BVH4_CPU && layout!=TBVH_LAYOUT_BVH8_CPU){
                for(int i=0;i<3*n;i++) v[i][2]=0;
                continue;
            }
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
            if(r==TBVH_ERROR_NOT_REFITTABLE && step==2){
                // Rust keeps the original borrowed slice on rejection. The C
                // pointer still addresses the array we mutated for the refit.
                for(int i=0;i<3*n;i++) v[i][2]=d[i][2]=0;
                continue;
            }
            if(r){ CHECK(fail && r==TBVH_ERROR_OUT_OF_MEMORY); break; }
            if(fail){ CHECK(step+1<steps); continue; }
            EMIT(info);
            if(mode!=3 && mode!=4){
                double cost=0;
                int rc=tbvh_get_sah_cost(h,&cost);
                status(rc);
                if(!rc) EMIT(cost);
            }
            size_t size;
            const void *data;
            CHECK(!tbvh_get_buffer(h,TBVH_BUFFER_NODES,&data,&size));
            uint32_t bytes=(uint32_t)size;
            EMIT(bytes);
            if(layout==TBVH_LAYOUT_BVH4_CPU || layout==TBVH_LAYOUT_BVH8_CPU){
                unsigned char *copy=malloc(size);
                CHECK(copy);
                memcpy(copy,data,size);
                leaf_padding(copy,size,0,layout==TBVH_LAYOUT_BVH4_CPU?4:8);
                CHECK(fwrite(copy,1,size,stdout)==size);
                free(copy);
            } else CHECK(fwrite(data,1,size,stdout)==size);
            if(layout==TBVH_LAYOUT_BVH8_CWBVH){
                CHECK(!tbvh_get_buffer(h,TBVH_BUFFER_TRIANGLES,&data,&size));
                bytes=(uint32_t)size;
                EMIT(bytes);
                CHECK(fwrite(data,1,size,stdout)==size);
            }
        }
        if(!fail && (mode==15 || mode==19)) CHECK(p.parallel_calls>0);
        if(mode>=20){
            CHECK(wide_started==wide_joined);
            if(!fail || fail==count) CHECK(wide_nested>0);
        }
        if(!fail){ count=p.next-2; putchar(count); }
        else CHECK(p.next==fail+2);
        tbvh_destroy(h);
        puts("");
        for(int i=0;i<p.next;i++) if(p.ptr[i]){
            if(!fail) CHECK(!p.live[i]);
            p.base.release(p.ptr[i],p.base.userdata);
        }
        // Release refuses every allocation. For asynchronous debug builds
        // also check the final allocation, after all descendants have joined.
#ifdef WIDE_DEBUG
        if(mode>=20 && !fail){ CHECK(count>0); fail=count; continue; }
#endif
        fail++;
    }
}
